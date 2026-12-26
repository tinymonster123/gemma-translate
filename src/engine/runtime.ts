import {
  InterruptableStoppingCriteria,
  pipeline,
  StoppingCriteriaList,
  TextStreamer,
} from '@huggingface/transformers';
import type { BenchRun } from '../shared/protocol';
import { alignBatchTokenIds, BatchTextStreamer, StickyBatchEosCriteria } from './batch';
import { ReusableCache } from './cache';
import { configure, DEVICE, DTYPE, MODEL_ID } from './source';
import {
  appendChunk,
  buildMessages,
  type ChunkTiming,
  maxNewTokens,
  splitText,
  summarizeTimings,
  type TimingSummary,
} from './text';

export { MODEL_ID, setModelHost } from './source';

export interface Progress {
  status: string;
  file?: string;
  loaded?: number;
  total?: number;
}

export interface LoadResult {
  cached: boolean;
  ms: number;
}

export interface TranslateBatchItem {
  seq: number;
  text: string;
}

export interface TranslateBatchArgs {
  items: TranslateBatchItem[];
  target: string;
  usePrefix?: boolean;
  signal?: AbortSignal;
  onSlotDelta?: (seq: number, delta: string) => void;
  onSlotDone?: (info: {
    seq: number;
    text: string;
    chunks: number;
    ms: number;
    stats: TimingSummary;
  }) => void;
}

export interface TranslateBatchSlotResult extends TranslateResult {
  seq: number;
  aborted: boolean;
}

function resolveEosTokenIds(): number[] {
  const raw =
    generator?.model?.generation_config?.eos_token_id ??
    generator?.model?.config?.eos_token_id ??
    generator?.tokenizer?.eos_token_id;
  if (Array.isArray(raw) && raw.length) return raw.map(Number);
  if (typeof raw === 'number') return [raw];
  return [1, 106, 50];
}

/**
 * 张量级 batch=N 翻译：将多段单块文本左填充拼成 [B, S] 一次 prefill + 同步 decode，
 * 每个槽位独立流式回调、命中 EOS 立即完成并忽略后续尾随 token。
 */
export async function translateBatch({
  items,
  target,
  usePrefix,
  signal,
  onSlotDelta,
  onSlotDone,
}: TranslateBatchArgs): Promise<TranslateBatchSlotResult[]> {
  if (!items.length) return [];
  if (!generator) await load();

  // 单段直接复用 translate()（保留 system prompt KV 前缀复用）。
  if (items.length === 1) {
    const only = items[0]!;
    const r = await translate({
      text: only.text,
      target,
      usePrefix,
      signal,
      onDelta: (delta) => onSlotDelta?.(only.seq, delta),
    });
    if (!signal?.aborted) {
      onSlotDone?.({
        seq: only.seq,
        text: r.text,
        chunks: r.chunks,
        ms: r.ms,
        stats: r.stats,
      });
    }
    return [{ seq: only.seq, aborted: Boolean(signal?.aborted), ...r }];
  }

  const resultsBySeq = new Map<number, TranslateBatchSlotResult>();
  const singleItems: Array<{ item: TranslateBatchItem; chunk: string }> = [];
  const multiItems: TranslateBatchItem[] = [];

  for (const item of items) {
    const chunks = splitText(item.text);
    if (chunks.length === 1) singleItems.push({ item, chunk: chunks[0]! });
    else multiItems.push(item);
  }

  // 单块条目 >= 2 才走真正的张量批处理；否则回落串行 translate。
  if (singleItems.length === 1) {
    multiItems.unshift(singleItems[0]!.item);
    singleItems.length = 0;
  }

  if (singleItems.length >= 2 && !signal?.aborted) {
    const tokenizer = generator.tokenizer;
    const sequences = singleItems.map(({ chunk }) => {
      const prompt = tokenizer.apply_chat_template(buildMessages(chunk, target), {
        tokenize: false,
        add_generation_prompt: true,
      });
      return tokenizer.encode(prompt, { add_special_tokens: false }) as number[];
    });

    const newlineIds = tokenizer.encode('\n', { add_special_tokens: false }) as number[];
    const turnEndIds = tokenizer.encode('<turn|>', { add_special_tokens: false }) as number[];
    const fillTokenId = newlineIds[0] ?? 107;
    const insertAfterTokenId = turnEndIds[0] ?? 106;
    const { input_ids, attention_mask, promptLength } = alignBatchTokenIds(sequences, {
      insertAfterTokenId,
      fillTokenId,
    });

    const slotMaxTokens = singleItems.map(({ chunk }) => maxNewTokens(chunk.length));
    const batchMaxNewTokens = Math.max(...slotMaxTokens);
    const eosIds = resolveEosTokenIds();
    const t0 = performance.now();

    const stopper = new InterruptableStoppingCriteria();
    const stoppingCriteria = new StoppingCriteriaList();
    stoppingCriteria.push(stopper);
    stoppingCriteria.push(
      new StickyBatchEosCriteria(singleItems.length, eosIds, promptLength, slotMaxTokens),
    );
    const onAbort = () => stopper.interrupt();
    if (signal?.aborted) stopper.interrupt();
    signal?.addEventListener('abort', onAbort, { once: true });

    const streamer = new BatchTextStreamer(tokenizer, {
      batchSize: singleItems.length,
      eosTokenIds: eosIds,
      slotMaxNewTokens: slotMaxTokens,
      startedAt: t0,
      signal,
      onSlotDelta: (slot, delta) => {
        const entry = singleItems[slot];
        if (entry) onSlotDelta?.(entry.item.seq, delta);
      },
      onSlotDone: (info) => {
        const entry = singleItems[info.slot];
        if (!entry) return;
        const stats = summarizeTimings([
          { ms: info.ms, tokens: info.tokens, firstTokenMs: info.firstTokenMs },
        ]);
        onSlotDone?.({
          seq: entry.item.seq,
          text: info.text,
          chunks: 1,
          ms: info.ms,
          stats,
        });
      },
    });

    try {
      await generator.model.generate({
        input_ids,
        attention_mask,
        max_new_tokens: batchMaxNewTokens,
        do_sample: false,
        repetition_penalty: 1.15,
        no_repeat_ngram_size: 6,
        stopping_criteria: stoppingCriteria,
        streamer,
      });
    } finally {
      signal?.removeEventListener('abort', onAbort);
    }

    const sums = streamer.summaries();
    for (let slot = 0; slot < singleItems.length; slot++) {
      const entry = singleItems[slot]!;
      const sum = sums[slot]!;
      const stats = summarizeTimings([
        { ms: sum.ms, tokens: sum.tokens, firstTokenMs: sum.firstTokenMs },
      ]);
      resultsBySeq.set(entry.item.seq, {
        seq: entry.item.seq,
        aborted: Boolean(signal?.aborted),
        text: sum.text,
        chunks: 1,
        ms: sum.ms,
        stats,
        prefix: false,
        deltaCount: sum.deltaCount,
        firstDeltaMs: sum.firstDeltaMs,
      });
    }
  }

  for (const item of multiItems) {
    if (signal?.aborted) {
      resultsBySeq.set(item.seq, {
        seq: item.seq,
        aborted: true,
        text: '',
        chunks: 0,
        ms: 0,
        stats: summarizeTimings([]),
        prefix: false,
        deltaCount: 0,
        firstDeltaMs: null,
      });
      continue;
    }
    const r = await translate({
      text: item.text,
      target,
      usePrefix,
      signal,
      onDelta: (delta) => onSlotDelta?.(item.seq, delta),
    });
    if (!signal?.aborted) {
      onSlotDone?.({
        seq: item.seq,
        text: r.text,
        chunks: r.chunks,
        ms: r.ms,
        stats: r.stats,
      });
    }
    resultsBySeq.set(item.seq, { seq: item.seq, aborted: Boolean(signal?.aborted), ...r });
  }

  return items.map(
    (item) =>
      resultsBySeq.get(item.seq) ?? {
        seq: item.seq,
        aborted: Boolean(signal?.aborted),
        text: '',
        chunks: 0,
        ms: 0,
        stats: summarizeTimings([]),
        prefix: false,
        deltaCount: 0,
        firstDeltaMs: null,
      },
  );
}
export interface TranslateArgs {
  text: string;
  target: string;
  onDelta?: (delta: string) => void;
  /** 实验开关：复用 system prompt 的 KV 前缀 */
  usePrefix?: boolean;
  /** 可选中断信号：通过 InterruptableStoppingCriteria 在下一 token 立即停机 */
  signal?: AbortSignal;
}

export interface TranslateResult {
  text: string;
  chunks: number;
  ms: number;
  /** 每段的 token 数 / 首 token 时间 / decode 拆分 */
  stats: TimingSummary;
  /** 这一段是否真的走了前缀复用 */
  prefix: boolean;
  /** 实验用：detokenize 回调次数与首次到达时间 */
  deltaCount: number;
  firstDeltaMs: number | null;
}

// 不同版本的 transformers.js 对 pipeline 的泛型不一致，这里只关心调用形状。
type Generator = any;

let generator: Generator | null = null;
let loadingPromise: Promise<LoadResult> | null = null;

export function isReady(): boolean {
  return generator !== null;
}

/** 诊断用：确认实际落到的 device / dtype 和 ORT session 的可见字段。 */
export function deviceInfo(): Record<string, unknown> {
  const sessions = (generator as any)?.model?.sessions ?? {};
  const first: any = Object.values(sessions)[0];
  return {
    configuredDevice: DEVICE,
    dtype: DTYPE,
    hasWebGpu: typeof navigator !== 'undefined' && 'gpu' in navigator,
    sessionKeys: first ? Object.keys(first) : [],
    sessionConfig: first?.config ?? null,
    sessionOptions: first?.sessionOptions ?? null,
    handlerKeys: first?.handler ? Object.keys(first.handler) : [],
  };
}

interface PrefixState {
  cache: ReusableCache;
  prefix: Record<string, any>;
  prefixIds: number[];
}

const prefixCaches = new Map<string, Promise<PrefixState | null>>();

export async function disposeEngine(): Promise<void> {
  const pending = [...prefixCaches.values()];
  prefixCaches.clear();
  for (const p of pending) {
    const state = await p.catch(() => null);
    state?.cache.dispose();
  }
  const current = generator;
  generator = null;
  loadingPromise = null;
  await current?.dispose?.().catch(() => {});
}

export function load(onProgress?: (p: Progress) => void): Promise<LoadResult> {
  if (generator) return Promise.resolve({ cached: true, ms: 0 });
  if (loadingPromise) return loadingPromise;

  const t0 = performance.now();

  loadingPromise = (async () => {
    prefixCaches.clear();
    configure();
    const g = await pipeline('text-generation', MODEL_ID, {
      device: DEVICE,
      dtype: DTYPE,
      progress_callback: (p: any) =>
        onProgress?.({
          status: p.status,
          file: p.file,
          loaded: p.loaded,
          total: p.total,
        }),
    } as any);

    generator = g;
    return { cached: false, ms: Math.round(performance.now() - t0) };
  })();

  // 失败时不要把 rejected promise 永久留在缓存里
  loadingPromise.catch(() => {
    loadingPromise = null;
  });

  return loadingPromise;
}

/**
 * 预热：模型加载完成后先跑一次 1-token 生成。
 *
 * `pipeline()` resolve 时 session 还没完全就绪；第一段真实翻译会额外付
 * 2–6 秒的 session / 着色器初始化。放在面板打开时做，点击翻译就不用再付。
 */
export async function warmup({
  target = 'Chinese (Simplified)',
  usePrefix = false,
}: {
  target?: string;
  usePrefix?: boolean;
} = {}): Promise<{ ms: number; prefixMs: number | null }> {
  if (!generator) await load();

  const t0 = performance.now();
  await generator(buildMessages('Hello', target), {
    max_new_tokens: 1,
    do_sample: false,
  });
  const ms = Math.round(performance.now() - t0);

  let prefixMs: number | null = null;
  if (usePrefix) {
    const p0 = performance.now();
    await getPrefixState(target);
    prefixMs = Math.round(performance.now() - p0);
  }

  return { ms, prefixMs };
}

function absorbPresent(cache: ReusableCache, outputs: Record<string, any>): void {
  const entries: Record<string, any> = {};
  for (const name of Object.keys(outputs)) {
    if (name.startsWith('present')) {
      entries[name.replace('present', 'past_key_values')] = outputs[name];
    }
  }
  cache.update(entries);
}

/** 预填 system prompt，得到可复用的 KV 前缀；按目标语言缓存。 */
async function getPrefixState(target: string): Promise<PrefixState | null> {
  const existing = prefixCaches.get(target);
  if (existing) return existing;

  const p = (async (): Promise<PrefixState | null> => {
    try {
      const tokenizer = generator.tokenizer;
      const system = buildMessages('', target)[0]!;
      const prefixText = tokenizer.apply_chat_template([system], {
        tokenize: false,
        add_generation_prompt: false,
      });
      const encoded = tokenizer(prefixText, { add_special_tokens: false });
      const cache = new ReusableCache();
      const outputs = await generator.model.forward({
        input_ids: encoded.input_ids,
        attention_mask: encoded.attention_mask,
        past_key_values: cache,
      });

      const before = { ...cache };
      absorbPresent(cache, outputs);

      // prefill 的 logits 和旧 zero-size cache 都不再需要。
      for (const [name, value] of Object.entries(outputs)) {
        if (!name.startsWith('present') && (value as any)?.location === 'gpu-buffer') {
          (value as any).dispose?.();
        }
      }
      for (const [name, old] of Object.entries(before)) {
        const current = (cache as any)[name];
        if (current !== old && (old as any)?.location === 'gpu-buffer') {
          (old as any).dispose?.();
        }
      }

      const prefix: Record<string, any> = {};
      for (const name of Object.keys(cache)) {
        if (name.startsWith('past_key_values.')) prefix[name] = (cache as any)[name];
      }
      cache.protect(prefix);
      const prefixIds = encoded.input_ids.tolist()[0].map((x: bigint) => Number(x));

      if (!prefixIds.length || !Object.keys(prefix).length) return null;
      return { cache, prefix, prefixIds };
    } catch (e) {
      console.warn('[gemma-translate] prefix cache 初始化失败:', e);
      return null;
    }
  })();

  prefixCaches.set(target, p);
  return p;
}

/** 丢掉上一段生成写进 cache 的所有非前缀 GPU 张量，恢复到 system prompt 前缀。 */
function resetPrefixCache(state: PrefixState): void {
  state.cache.resetTo(state.prefix);
}

/**
 * 并发实验：同样的生成，串行跑 K 次 vs 同时跑 K 次。
 *
 * WebGPU 的 batch=1 decode 大部分时间花在 CPU 准备 dispatch 上（GPU 很快
 * 做完）。如果确实如此，同时跑两个序列应该能把空闲的 dispatch 间隙填满。
 */
export async function benchParallel({
  text,
  target,
  maxNewTokens,
  repeats,
  parallel,
  options,
}: {
  text: string;
  target: string;
  maxNewTokens: number;
  repeats: number;
  parallel: number;
  options?: Record<string, unknown>;
}): Promise<
  Array<{ mode: 'seq' | 'par'; ms: number; tokens: number; firstTokenMs: number | null }>
> {
  if (!generator) await load();
  const messages = buildMessages(text, target);

  const runOne = async (tag: 'seq' | 'par') => {
    let tokens = 0;
    let firstTokenMs: number | null = null;
    const t0 = performance.now();
    const streamer = new TextStreamer(generator.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      token_callback_function: (generated: bigint[]) => {
        tokens += generated.length;
        if (firstTokenMs == null) firstTokenMs = Math.round(performance.now() - t0);
      },
      callback_function: () => {},
    });
    await generator(messages, {
      max_new_tokens: maxNewTokens,
      do_sample: false,
      streamer,
      ...options,
    });
    return { mode: tag, ms: Math.round(performance.now() - t0), tokens, firstTokenMs };
  };

  await runOne('seq'); // 预热

  const runs: Array<{
    mode: 'seq' | 'par';
    ms: number;
    tokens: number;
    firstTokenMs: number | null;
  }> = [];
  const runSeqGroup = async () => {
    const t0 = performance.now();
    let tokens = 0;
    for (let i = 0; i < parallel; i++) tokens += (await runOne('seq')).tokens;
    return {
      mode: 'seq' as const,
      ms: Math.round(performance.now() - t0),
      tokens,
      firstTokenMs: null,
    };
  };
  const runParGroup = async () => {
    const t0 = performance.now();
    const batch = await Promise.all(Array.from({ length: parallel }, () => runOne('par')));
    return {
      mode: 'par' as const,
      ms: Math.round(performance.now() - t0),
      tokens: batch.reduce((a, b) => a + b.tokens, 0),
      firstTokenMs: batch[0]!.firstTokenMs,
    };
  };

  for (let rep = 0; rep < repeats; rep++) {
    // 交替顺序，抵消热漂移。
    if (rep % 2 === 0) {
      runs.push(await runSeqGroup(), await runParGroup());
    } else {
      runs.push(await runParGroup(), await runSeqGroup());
    }
  }
  return runs;
}

/**
 * 实验用微基准：同一段输入，交替跑多组 generate 参数。
 *
 * 跨 run 的绝对数字受 GPU 热漂移和系统负载影响太大，所以把变体放在
 * 同一个会话里逐轮交替（A B / B A），只比较同轮内的相对差异。
 */
export async function bench({
  text,
  target,
  maxNewTokens,
  repeats,
  variants,
}: {
  text: string;
  target: string;
  maxNewTokens: number;
  repeats: number;
  variants: Array<{
    name: string;
    options?: Record<string, unknown>;
    system?: string;
    withTextCallback?: boolean;
  }>;
}): Promise<BenchRun[]> {
  if (!generator) await load();

  const runOne = async (variant: (typeof variants)[number]): Promise<BenchRun> => {
    const baseMessages = buildMessages(text, target);
    const messages = variant.system
      ? [{ role: 'system' as const, content: variant.system }, baseMessages[1]!]
      : baseMessages;
    let tokens = 0;
    let firstTokenMs: number | null = null;
    let piece = '';
    const t0 = performance.now();

    const streamer = new TextStreamer(generator.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      token_callback_function: (generated: bigint[]) => {
        tokens += generated.length;
        if (firstTokenMs == null) firstTokenMs = Math.round(performance.now() - t0);
      },
      ...(variant.withTextCallback === false
        ? {}
        : {
            callback_function: (s: string) => {
              piece += s;
            },
          }),
    });

    await generator(messages, {
      max_new_tokens: maxNewTokens,
      do_sample: false,
      streamer,
      ...variant.options,
    });

    return {
      variant: variant.name,
      ms: Math.round(performance.now() - t0),
      tokens,
      firstTokenMs,
      chars: piece.length,
      text: piece,
    };
  };

  // 先跑一次丢掉，让着色器 / 分配器进入稳定态。
  await runOne(variants[0]!);

  const runs: BenchRun[] = [];
  for (let rep = 0; rep < repeats; rep++) {
    const order = rep % 2 === 0 ? variants : [...variants].reverse();
    for (const variant of order) runs.push(await runOne(variant));
  }
  return runs;
}

export async function translate({
  text,
  target,
  onDelta,
  usePrefix,
  signal,
}: TranslateArgs): Promise<TranslateResult> {
  if (!generator) await load();

  const chunks = splitText(text);
  const t0 = performance.now();
  const timings: ChunkTiming[] = [];
  const prefixState = usePrefix ? await getPrefixState(target) : null;
  let usedPrefixAny = false;
  let out = '';
  let deltaCount = 0;
  let firstDeltaMs: number | null = null;

  const stopper = new InterruptableStoppingCriteria();
  const stoppingCriteria = new StoppingCriteriaList();
  stoppingCriteria.push(stopper);
  const onAbort = () => stopper.interrupt();
  if (signal?.aborted) stopper.interrupt();
  signal?.addEventListener('abort', onAbort, { once: true });

  try {
    for (let i = 0; i < chunks.length; i++) {
      if (signal?.aborted) break;
      const chunk = chunks[i]!;
      const chunkStart = performance.now();
      let piece = '';
      let tokens = 0;
      let firstTokenMs: number | null = null;
      let chunkStartedStreaming = false;
      const streamer = new TextStreamer(generator.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        token_callback_function: (generated: bigint[]) => {
          tokens += generated.length;
          if (firstTokenMs == null) {
            firstTokenMs = Math.round(performance.now() - chunkStart);
          }
        },
        callback_function: (s: string) => {
          if (signal?.aborted) return;
          deltaCount += 1;
          if (firstDeltaMs == null) firstDeltaMs = Math.round(performance.now() - t0);
          if (!chunkStartedStreaming && out && s) {
            chunkStartedStreaming = true;
            const joined = appendChunk(out, s.trimStart());
            if (joined.length > out.length + s.trimStart().length) {
              onDelta?.(' ');
            }
          }
          piece += s;
          onDelta?.(s);
        },
      });

      const messages = buildMessages(chunk, target);
      const generation = {
        max_new_tokens: maxNewTokens(chunk.length),
        do_sample: false, // 贪婪 → 同一输入同一输出

        // 治小模型的复读机；贪婪解码下同样生效。
        repetition_penalty: 1.15,
        no_repeat_ngram_size: 6,
        stopping_criteria: stoppingCriteria,
        streamer,
      };

      let usedPrefix = false;
      if (prefixState) {
        try {
          const tokenizer = generator.tokenizer;
          const prompt = tokenizer.apply_chat_template(messages, {
            tokenize: false,
            add_generation_prompt: true,
          });
          const encoded = tokenizer(prompt, { add_special_tokens: false });
          const ids: number[] = encoded.input_ids.tolist()[0].map((x: bigint) => Number(x));
          const prefixMatches = prefixState.prefixIds.every((value, index) => ids[index] === value);

          if (prefixMatches) {
            resetPrefixCache(prefixState);
            await generator.model.generate({
              input_ids: encoded.input_ids,
              attention_mask: encoded.attention_mask,
              past_key_values: prefixState.cache,
              ...generation,
            });
            resetPrefixCache(prefixState);
            usedPrefix = true;
            usedPrefixAny = true;
          }
        } catch (e) {
          console.warn('[gemma-translate] prefix 推理失败，回退逐段:', e);
          resetPrefixCache(prefixState);
        }
      }

      if (!usedPrefix) {
        await generator(messages, generation);
      }

      timings.push({
        ms: Math.round(performance.now() - chunkStart),
        tokens,
        firstTokenMs,
      });

      const cleaned = piece.trim();
      if (cleaned) {
        out = appendChunk(out, cleaned);
      }
    }
  } finally {
    signal?.removeEventListener('abort', onAbort);
  }

  return {
    text: out,
    chunks: chunks.length,
    ms: Math.round(performance.now() - t0),
    stats: summarizeTimings(timings),
    prefix: usedPrefixAny,
    deltaCount,
    firstDeltaMs,
  };
}
