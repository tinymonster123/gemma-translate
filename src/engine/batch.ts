import {
  BaseStreamer,
  LogitsProcessorList,
  NoRepeatNGramLogitsProcessor,
  RepetitionPenaltyLogitsProcessor,
  StoppingCriteria,
  Tensor,
  TextStreamer,
} from '@huggingface/transformers';
import { ReusableCache } from './cache';

export interface PrefixCpuTensor {
  data: Uint16Array;
  dims: number[];
}

async function readTensorRawData(tensor: any, releaseData = false): Promise<ArrayBufferView> {
  if (typeof tensor?.getData === 'function') {
    return await tensor.getData(releaseData);
  }
  if (typeof tensor?.ort_tensor?.getData === 'function') {
    return await tensor.ort_tensor.getData(releaseData);
  }
  return tensor.data;
}

/**
 * 读取 float16 张量（WebGPU 或 CPU）的原始 16-bit 位模式为独立 Uint16Array 副本。
 * 兼容 Float16Array 与 Uint16Array 两种运行环境，不做浮点转换。
 */
export async function readFloat16AsUint16(tensor: any, releaseData = false): Promise<Uint16Array> {
  const raw = await readTensorRawData(tensor, releaseData);
  if (raw instanceof Uint16Array) {
    return raw.slice();
  }
  return new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2).slice();
}

/**
 * 将 batch=1 的 system prompt KV 前缀 CPU 快照 `[1, ...]` 平铺复制为 `[batchSize, ...]`，
 * 装入新的 ReusableCache 供批量推理的 prefill 阶段直接复用。
 */
export function tilePrefixCache(
  prefixCpuTensors: Record<string, PrefixCpuTensor>,
  batchSize: number,
): ReusableCache {
  if (!Number.isInteger(batchSize) || batchSize < 1) {
    throw new RangeError(`batchSize must be a positive integer, got ${batchSize}`);
  }
  const cache = new ReusableCache();
  const entries: Record<string, Tensor> = {};
  for (const [name, { data, dims }] of Object.entries(prefixCpuTensors)) {
    if (!dims.length || dims[0] !== 1) {
      throw new Error(`Expected prefix tensor "${name}" batch dim 1, got [${dims.join(', ')}]`);
    }
    const rowLen = data.length;
    const tiled = new Uint16Array(rowLen * batchSize);
    for (let b = 0; b < batchSize; b++) {
      tiled.set(data, b * rowLen);
    }
    entries[name] = new Tensor('float16', tiled, [batchSize, ...dims.slice(1)]);
  }
  cache.update(entries);
  return cache;
}

/**
 * 从 `[B, ...]` 布局的 float16 Uint16Array 中切出指定存活行，生成 `[keepRowIndices.length, ...]` 张量。
 */
export function sliceBatchRowsFloat16(
  data: Uint16Array,
  dims: readonly number[],
  keepRowIndices: readonly number[],
): Tensor {
  const batchDim = dims[0] ?? 0;
  const rowStride = dims.slice(1).reduce((a, b) => a * b, 1);
  if (data.length !== batchDim * rowStride) {
    throw new Error(
      `Data length (${data.length}) does not match dims [${dims.join(', ')}] (${batchDim * rowStride})`,
    );
  }
  const out = new Uint16Array(keepRowIndices.length * rowStride);
  for (let i = 0; i < keepRowIndices.length; i++) {
    const srcRow = keepRowIndices[i]!;
    if (srcRow < 0 || srcRow >= batchDim) {
      throw new RangeError(`Row index ${srcRow} out of bounds for batch size ${batchDim}`);
    }
    const srcOffset = srcRow * rowStride;
    out.set(data.subarray(srcOffset, srcOffset + rowStride), i * rowStride);
  }
  return new Tensor('float16', out, [keepRowIndices.length, ...dims.slice(1)]);
}

/**
 * 判断活跃槽位数量是否跨过了 ORT WebGPU 的耗时悬崖，值得回读并压缩 KV cache：
 * - `currentBatch >= 4` 跌至 `activeCount <= 3`：逃离 105ms 的 MatMulNBitsWideTile 平台期，跌回 26–52ms/step；
 * - `currentBatch >= 2` 跌至 `activeCount === 1`：从 38–52ms/step 跌回 26ms/step。
 */
export function shouldCompactBatch(currentBatch: number, activeCount: number): boolean {
  if (activeCount <= 0 || activeCount >= currentBatch) return false;
  if (currentBatch >= 4 && activeCount <= 3) return true;
  if (currentBatch >= 2 && activeCount === 1) return true;
  return false;
}

/**
 * 原地压缩 ReusableCache 中的所有 KV 张量到存活行，并立即释放所有旧 GPU buffer。
 */
export async function compactKvCache(
  cache: ReusableCache,
  keepRowIndices: readonly number[],
): Promise<void> {
  const keys = Object.keys(cache).filter((key) => key.startsWith('past_'));
  const compacted: Record<string, Tensor> = {};
  for (const key of keys) {
    const oldTensor = cache[key];
    if (!oldTensor) continue;
    const raw = await readFloat16AsUint16(oldTensor, true);
    const dims = oldTensor.dims as number[];
    compacted[key] = sliceBatchRowsFloat16(raw, dims, keepRowIndices);
    delete cache[key];
    oldTensor.dispose?.();
  }
  cache.update(compacted);
}

function extractPresentEntries(outputs: Record<string, any>): Record<string, any> {
  const entries: Record<string, any> = {};
  for (const name of Object.keys(outputs)) {
    if (!name.startsWith('present')) continue;
    const key = name
      .replace('present_ssm', 'past_ssm')
      .replace('present_conv', 'past_conv')
      .replace('present_recurrent', 'past_recurrent')
      .replace('present_compressor', 'past_compressor')
      .replace('present_indexer', 'past_indexer')
      .replace('present', 'past_key_values');
    entries[key] = outputs[name];
  }
  return entries;
}

function disposeNonPresentOutputs(outputs: Record<string, any>): void {
  for (const [name, value] of Object.entries(outputs)) {
    if (!name.startsWith('present') && value?.location === 'gpu-buffer') {
      value.dispose?.();
    }
  }
}

function extendAttentionMask(mask: Tensor, keepRowIndices?: readonly number[]): Tensor {
  const [oldBatch, oldLen] = mask.dims as [number, number];
  const oldData = mask.data as BigInt64Array;
  const nextBatch = keepRowIndices ? keepRowIndices.length : oldBatch;
  const nextLen = oldLen + 1;
  const nextData = new BigInt64Array(nextBatch * nextLen);
  for (let i = 0; i < nextBatch; i++) {
    const srcRow = keepRowIndices ? keepRowIndices[i]! : i;
    const srcOffset = srcRow * oldLen;
    const dstOffset = i * nextLen;
    nextData.set(oldData.subarray(srcOffset, srcOffset + oldLen), dstOffset);
    nextData[dstOffset + oldLen] = 1n;
  }
  return new Tensor('int64', nextData, [nextBatch, nextLen]);
}

function argmaxRow(data: Float32Array, offset: number, vocabSize: number): number {
  let bestIdx = 0;
  let bestVal = data[offset]!;
  for (let v = 1; v < vocabSize; v++) {
    const val = data[offset + v]!;
    if (val > bestVal) {
      bestVal = val;
      bestIdx = v;
    }
  }
  return bestIdx;
}

export interface BatchCompactionEvent {
  fromBatch: number;
  toBatch: number;
  step: number;
  seqLen: number;
}

export interface BatchedGenerateOptions {
  model: any;
  input_ids: Tensor;
  attention_mask: Tensor;
  past_key_values?: ReusableCache;
  eosTokenIds: number[];
  slotMaxNewTokens: number[];
  repetitionPenalty?: number;
  noRepeatNgramSize?: number;
  streamer?: BatchTextStreamer;
  signal?: AbortSignal;
  onCompact?: (event: BatchCompactionEvent) => void;
}

export interface BatchedGenerateResult {
  sequencesBySlot: bigint[][];
  compactions: BatchCompactionEvent[];
}

/**
 * 支持「跨悬崖尾段压缩」与 batch prefixCache 复用的贪婪批量解码循环。
 *
 * 与 transformers.js `model.generate` 对齐：逐 step 调用 `prepare_inputs_for_generation`
 * 与 `model.forward`，应用 RepetitionPenalty + NoRepeatNGram + 贪婪 argmax，
 * 并在活跃槽位跌破 WebGPU 耗时悬崖（>=4→<=3 或 >=2→1）时回读并裁剪 KV cache，
 * 同时通过 ReusableCache 实时释放每步被覆盖的 GPU buffer，确保零显存泄漏。
 */
export async function generateBatchedWithCompaction({
  model,
  input_ids,
  attention_mask,
  past_key_values,
  eosTokenIds,
  slotMaxNewTokens,
  repetitionPenalty = 1.15,
  noRepeatNgramSize = 6,
  streamer,
  signal,
  onCompact,
}: BatchedGenerateOptions): Promise<BatchedGenerateResult> {
  const originalBatchSize = input_ids.dims[0] ?? 0;
  const batchMaxNewTokens = slotMaxNewTokens.length ? Math.max(...slotMaxNewTokens) : 0;

  let activeSlots = Array.from({ length: originalBatchSize }, (_, i) => i);
  let allInputIds: bigint[][] = (input_ids.tolist() as Array<Array<bigint | number>>).map((row) =>
    row.map((x) => BigInt(x)),
  );
  const sequencesBySlot: bigint[][] = [...allInputIds];
  let rowFinished = new Array<boolean>(originalBatchSize).fill(false);
  const eosSet = new Set(eosTokenIds.map((id) => BigInt(id)));
  const compactions: BatchCompactionEvent[] = [];

  const logitsProcessor = new LogitsProcessorList();
  if (repetitionPenalty && repetitionPenalty !== 1.0) {
    logitsProcessor.push(new RepetitionPenaltyLogitsProcessor(repetitionPenalty));
  }
  if (noRepeatNgramSize && noRepeatNgramSize > 0) {
    logitsProcessor.push(new NoRepeatNGramLogitsProcessor(noRepeatNgramSize));
  }

  streamer?.put(allInputIds);

  const cache = past_key_values ?? new ReusableCache();
  let hasCache = Object.keys(cache).length > 0;
  let currentInputIds = input_ids;
  let currentAttentionMask = attention_mask;

  try {
    for (let step = 0; step < batchMaxNewTokens; step++) {
      if (signal?.aborted) break;

      let modelInputs: Record<string, any> = {
        input_ids: currentInputIds,
        attention_mask: currentAttentionMask,
        position_ids: null,
        ...(hasCache ? { past_key_values: cache } : {}),
      };
      if (typeof model.prepare_inputs_for_generation === 'function') {
        modelInputs = model.prepare_inputs_for_generation(allInputIds, modelInputs, {});
      } else if (hasCache) {
        const pastLen = cache.get_seq_length();
        const maskLen = currentAttentionMask.dims[1] ?? 0;
        const idsLen = currentInputIds.dims[1] ?? 0;
        if (maskLen <= idsLen && pastLen > 0 && pastLen < idsLen) {
          modelInputs.input_ids = currentInputIds.slice(null, [pastLen, idsLen]);
        }
      }

      const outputs = await model.forward(modelInputs);
      const rawLogits = outputs.logits as Tensor;
      const lastLogits =
        rawLogits.dims.length === 3
          ? rawLogits.slice(null, -1, null).to('float32')
          : rawLogits.to('float32');

      const presentEntries = extractPresentEntries(outputs);
      if (Object.keys(presentEntries).length > 0) {
        cache.update(presentEntries);
        hasCache = true;
      }
      disposeNonPresentOutputs(outputs);

      if (signal?.aborted) break;

      const scores =
        logitsProcessor.processors.length > 0
          ? logitsProcessor._call(allInputIds, lastLogits)
          : lastLogits;
      const scoreData = scores.data as Float32Array;
      const currentBatch = activeSlots.length;
      const vocabSize = scores.dims[scores.dims.length - 1]!;
      const nextTokens = new Array<bigint>(currentBatch);
      const slotTokens: bigint[][] = Array.from({ length: originalBatchSize }, () => []);
      const generatedCount = step + 1;

      for (let row = 0; row < currentBatch; row++) {
        const tok = BigInt(argmaxRow(scoreData, row * vocabSize, vocabSize));
        nextTokens[row] = tok;
        if (rowFinished[row]) continue;
        const origSlot = activeSlots[row]!;
        allInputIds[row]!.push(tok);
        slotTokens[origSlot] = [tok];
        const cap = slotMaxNewTokens[origSlot] ?? Number.POSITIVE_INFINITY;
        if (eosSet.has(tok) || generatedCount >= cap) {
          rowFinished[row] = true;
        }
      }

      streamer?.put(slotTokens);

      const keepRowIndices: number[] = [];
      for (let row = 0; row < currentBatch; row++) {
        if (!rowFinished[row]) keepRowIndices.push(row);
      }
      if (keepRowIndices.length === 0 || signal?.aborted) break;

      if (shouldCompactBatch(currentBatch, keepRowIndices.length) && hasCache) {
        const seqLen = cache.get_seq_length();
        await compactKvCache(cache, keepRowIndices);
        const nextBatch = keepRowIndices.length;
        const event: BatchCompactionEvent = {
          fromBatch: currentBatch,
          toBatch: nextBatch,
          step,
          seqLen,
        };
        compactions.push(event);
        onCompact?.(event);

        activeSlots = keepRowIndices.map((r) => activeSlots[r]!);
        allInputIds = keepRowIndices.map((r) => allInputIds[r]!);
        rowFinished = new Array<boolean>(nextBatch).fill(false);

        const nextIdsData = new BigInt64Array(nextBatch);
        for (let i = 0; i < nextBatch; i++) {
          nextIdsData[i] = nextTokens[keepRowIndices[i]!]!;
        }
        currentInputIds = new Tensor('int64', nextIdsData, [nextBatch, 1]);
        currentAttentionMask = extendAttentionMask(currentAttentionMask, keepRowIndices);
      } else {
        const nextIdsData = new BigInt64Array(currentBatch);
        for (let i = 0; i < currentBatch; i++) {
          nextIdsData[i] = nextTokens[i]!;
        }
        currentInputIds = new Tensor('int64', nextIdsData, [currentBatch, 1]);
        currentAttentionMask = extendAttentionMask(currentAttentionMask);
      }
    }

    streamer?.end();
  } finally {
    cache.dispose();
  }

  return { sequencesBySlot, compactions };
}

/**
 * 将同批多条已分词的 prompt 对齐到等长且零 left-padding（attention_mask 全 1）。
 *
 * 上游 onnx-community/gemma-4-E2B-it-ONNX 的 23/35 层（layers 4/9/14 及 15..34 共享层）
 * 未使用 attention_mask，而是直接用 `position_ids >= Range(0, T)` 构造因果掩码；
 * 一旦存在左侧 `<pad>`（attention_mask=0），这些层会误看 pad 并遮蔽用户原文末尾的真实 token。
 * 在 system turn 的 `<turn|>` 之后插入中性换行 token（`\n`）补齐长度，可令所有 35 层的
 * 因果掩码完全一致且不截断任何用户输入。
 */
export function alignBatchTokenIds(
  sequences: number[][],
  { insertAfterTokenId, fillTokenId }: { insertAfterTokenId: number; fillTokenId: number },
): { input_ids: Tensor; attention_mask: Tensor; promptLength: number } {
  const batchSize = sequences.length;
  const maxLen = sequences.reduce((m, s) => Math.max(m, s.length), 0);
  const flatIds = new BigInt64Array(batchSize * maxLen);
  const flatMask = new BigInt64Array(batchSize * maxLen);
  flatMask.fill(1n);

  for (let b = 0; b < batchSize; b++) {
    const seq = sequences[b]!;
    const pad = maxLen - seq.length;
    const offset = b * maxLen;
    if (pad === 0) {
      for (let i = 0; i < seq.length; i++) flatIds[offset + i] = BigInt(seq[i]!);
      continue;
    }
    // 找到第一处 `<turn|>`（system 轮结束），在其后插入 pad 个 `\n`。
    const splitIdx = seq.indexOf(insertAfterTokenId);
    const insertPos = splitIdx >= 0 ? splitIdx + 1 : 0;
    let cursor = offset;
    for (let i = 0; i < insertPos; i++) flatIds[cursor++] = BigInt(seq[i]!);
    for (let p = 0; p < pad; p++) flatIds[cursor++] = BigInt(fillTokenId);
    for (let i = insertPos; i < seq.length; i++) flatIds[cursor++] = BigInt(seq[i]!);
  }

  return {
    input_ids: new Tensor('int64', flatIds, [batchSize, maxLen]),
    attention_mask: new Tensor('int64', flatMask, [batchSize, maxLen]),
    promptLength: maxLen,
  };
}

export interface BatchSlotDone {
  slot: number;
  text: string;
  tokens: number;
  ms: number;
  firstTokenMs: number | null;
}

/**
 * 批量生成的粘性 EOS + 分槽位上限停止准则。
 *
 * transformers.js 内置的 EosTokenCriteria 只检查 `ids.at(-1)` 是否恰好在同一步都是 EOS；
 * batch 中各段长度不同，短段先吐 EOS 后下一步可能再吐非 EOS，导致整批永远不停直到 max_new_tokens。
 * 这里记录每个槽位一旦命中任意 EOS 或达到该槽位自己的 maxNewTokens 即永久标记完成。
 */
export class StickyBatchEosCriteria extends StoppingCriteria {
  private readonly eosSet: Set<bigint>;
  private readonly finished: boolean[];

  constructor(
    batchSize: number,
    eosTokenIds: number[],
    private readonly promptLength: number,
    private readonly slotMaxNewTokens: number[],
  ) {
    super();
    this.eosSet = new Set(eosTokenIds.map((id) => BigInt(id)));
    this.finished = new Array(batchSize).fill(false);
  }

  override _call(input_ids: Array<Array<number | bigint>>, _scores?: number[][]): boolean[] {
    for (let i = 0; i < input_ids.length; i++) {
      if (this.finished[i]) continue;
      const seq = input_ids[i]!;
      const generated = seq.length - this.promptLength;
      if (generated <= 0) continue;
      const last = BigInt(seq[seq.length - 1]!);
      const cap = this.slotMaxNewTokens[i] ?? Number.POSITIVE_INFINITY;
      if (this.eosSet.has(last) || generated >= cap) {
        this.finished[i] = true;
      }
    }
    return [...this.finished];
  }
}

export interface BatchTextStreamerOptions {
  batchSize: number;
  eosTokenIds: number[];
  slotMaxNewTokens: number[];
  startedAt: number;
  signal?: AbortSignal;
  onSlotDelta?: (slot: number, delta: string) => void;
  onSlotDone?: (info: BatchSlotDone) => void;
}

export interface BatchSlotSummary {
  text: string;
  tokens: number;
  ms: number;
  firstTokenMs: number | null;
  deltaCount: number;
  firstDeltaMs: number | null;
}

/**
 * 面向 batch > 1 的分槽位流式解码器。
 *
 * TextStreamer 仅支持 batch=1；这里为每个槽位维护独立的 TextStreamer 和完成态：
 * 一旦某个槽位吐出 EOS（或达到自身上限），立即 flush 并回调 onSlotDone，
 * 后续整批继续为其他长段解码时忽略该槽位的尾随 token。
 */
export class BatchTextStreamer extends BaseStreamer {
  private readonly eosSet: Set<bigint>;
  private readonly streamers: TextStreamer[];
  private readonly finished: boolean[];
  private readonly texts: string[];
  private readonly tokens: number[];
  private readonly firstTokenMs: Array<number | null>;
  private readonly doneMs: Array<number | null>;
  private readonly deltaCounts: number[];
  private readonly firstDeltaMs: Array<number | null>;
  private nextTokensArePrompt = true;

  constructor(
    tokenizer: any,
    private readonly opts: BatchTextStreamerOptions,
  ) {
    super();
    const { batchSize, eosTokenIds, startedAt, signal, onSlotDelta } = opts;
    this.eosSet = new Set(eosTokenIds.map((id) => BigInt(id)));
    this.finished = new Array(batchSize).fill(false);
    this.texts = new Array(batchSize).fill('');
    this.tokens = new Array(batchSize).fill(0);
    this.firstTokenMs = new Array(batchSize).fill(null);
    this.doneMs = new Array(batchSize).fill(null);
    this.deltaCounts = new Array(batchSize).fill(0);
    this.firstDeltaMs = new Array(batchSize).fill(null);

    this.streamers = Array.from({ length: batchSize }, (_, slot) => {
      const s = new TextStreamer(tokenizer, {
        skip_prompt: false,
        skip_special_tokens: true,
        callback_function: (delta: string) => {
          if (!delta || signal?.aborted) return;
          this.deltaCounts[slot]! += 1;
          if (this.firstDeltaMs[slot] == null) {
            this.firstDeltaMs[slot] = Math.round(performance.now() - startedAt);
          }
          this.texts[slot] += delta;
          onSlotDelta?.(slot, delta);
        },
      });
      // 我们只把生成出来的单步 token 喂给子 streamer，跳过它的 prompt 阶段。
      s.next_tokens_are_prompt = false;
      return s;
    });
  }

  override put(value: bigint[][]): void {
    if (this.nextTokensArePrompt) {
      this.nextTokensArePrompt = false;
      return;
    }
    const now = performance.now();
    for (let slot = 0; slot < this.opts.batchSize; slot++) {
      if (this.finished[slot]) continue;
      const row = value[slot];
      if (!row?.length) continue;

      for (const tok of row) {
        if (this.finished[slot]) break;
        if (this.eosSet.has(tok)) {
          this.finishSlot(slot, now);
          break;
        }
        this.tokens[slot]! += 1;
        if (this.firstTokenMs[slot] == null) {
          this.firstTokenMs[slot] = Math.round(now - this.opts.startedAt);
        }
        this.streamers[slot]!.put([[tok]]);

        const cap = this.opts.slotMaxNewTokens[slot] ?? Number.POSITIVE_INFINITY;
        if (this.tokens[slot]! >= cap) {
          this.finishSlot(slot, now);
          break;
        }
      }
    }
  }

  override end(): void {
    const now = performance.now();
    for (let slot = 0; slot < this.opts.batchSize; slot++) {
      if (!this.finished[slot]) {
        this.finishSlot(slot, now);
      }
    }
  }

  private finishSlot(slot: number, now: number): void {
    this.finished[slot] = true;
    this.streamers[slot]!.end();
    const ms = Math.round(now - this.opts.startedAt);
    this.doneMs[slot] = ms;
    if (!this.opts.signal?.aborted) {
      this.opts.onSlotDone?.({
        slot,
        text: this.texts[slot]!.trim(),
        tokens: this.tokens[slot]!,
        ms,
        firstTokenMs: this.firstTokenMs[slot]!,
      });
    }
  }

  summaries(): BatchSlotSummary[] {
    const fallbackMs = Math.round(performance.now() - this.opts.startedAt);
    return Array.from({ length: this.opts.batchSize }, (_, slot) => ({
      text: this.texts[slot]!.trim(),
      tokens: this.tokens[slot]!,
      ms: this.doneMs[slot] ?? fallbackMs,
      firstTokenMs: this.firstTokenMs[slot]!,
      deltaCount: this.deltaCounts[slot]!,
      firstDeltaMs: this.firstDeltaMs[slot]!,
    }));
  }
}
