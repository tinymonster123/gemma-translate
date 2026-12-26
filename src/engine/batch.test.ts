import { Tensor } from '@huggingface/transformers';
import { describe, expect, it, vi } from 'vitest';
import {
  alignBatchTokenIds,
  BatchTextStreamer,
  compactKvCache,
  generateBatchedWithCompaction,
  type PrefixCpuTensor,
  readFloat16AsUint16,
  StickyBatchEosCriteria,
  shouldCompactBatch,
  sliceBatchRowsFloat16,
  tilePrefixCache,
} from './batch';
import { ReusableCache } from './cache';

function fakeTokenizer(vocab: Record<number, string>, specialIds: number[] = [1, 106]) {
  return {
    all_special_ids: specialIds,
    decode(ids: Array<bigint | number>) {
      return ids
        .map((id) => Number(id))
        .filter((id) => !specialIds.includes(id))
        .map((id) => vocab[id] ?? '')
        .join('');
    },
  };
}

describe('StickyBatchEosCriteria', () => {
  it('短槽位先命中 EOS 后保持完成态，不因后续非 EOS token 取消完成', () => {
    const criteria = new StickyBatchEosCriteria(2, [1, 106], 4, [20, 20]);

    // 仅 prompt，未生成
    expect(
      criteria._call([
        [0n, 2n, 3n, 4n],
        [2n, 3n, 4n, 5n],
      ]),
    ).toEqual([false, false]);

    // step 1: 槽位 0 命中 EOS 106，槽位 1 还在生成
    expect(
      criteria._call([
        [0n, 2n, 3n, 4n, 106n],
        [2n, 3n, 4n, 5n, 10n],
      ]),
    ).toEqual([true, false]);

    // step 2: 槽位 0 吐了尾随 token 99，但仍保持 true；槽位 1 命中 EOS 1 → 整批结束
    expect(
      criteria._call([
        [0n, 2n, 3n, 4n, 106n, 99n],
        [2n, 3n, 4n, 5n, 10n, 1n],
      ]),
    ).toEqual([true, true]);
  });

  it('按槽位独立执行 maxNewTokens 上限', () => {
    const criteria = new StickyBatchEosCriteria(2, [106], 2, [2, 5]);
    expect(
      criteria._call([
        [2n, 3n, 10n],
        [2n, 3n, 10n],
      ]),
    ).toEqual([false, false]);
    expect(
      criteria._call([
        [2n, 3n, 10n, 11n],
        [2n, 3n, 10n, 11n],
      ]),
    ).toEqual([true, false]);
  });
});

describe('BatchTextStreamer', () => {
  it('分槽位流式输出、先结束槽位立即回调并忽略 EOS 后的尾随 token', () => {
    const tok = fakeTokenizer({ 10: '你', 11: '好', 12: '世', 13: '界', 99: '错' }, [1, 106]);
    const deltas: Array<[number, string]> = [];
    const done = vi.fn();

    const streamer = new BatchTextStreamer(tok, {
      batchSize: 2,
      eosTokenIds: [1, 106],
      slotMaxNewTokens: [20, 20],
      startedAt: performance.now(),
      onSlotDelta: (slot, delta) => deltas.push([slot, delta]),
      onSlotDone: done,
    });

    // prompt 被跳过
    streamer.put([
      [0n, 2n],
      [2n, 3n],
    ]);
    expect(deltas).toEqual([]);

    // step 1: 两个槽位分别吐字
    streamer.put([[10n], [12n]]);
    // step 2: 槽位 0 吐「好」，槽位 1 吐「界」
    streamer.put([[11n], [13n]]);
    // step 3: 槽位 0 结束 (106)，槽位 1 继续吐「好」
    streamer.put([[106n], [11n]]);
    expect(done).toHaveBeenCalledTimes(1);
    expect(done).toHaveBeenLastCalledWith(
      expect.objectContaining({ slot: 0, text: '你好', tokens: 2 }),
    );

    // step 4: 槽位 0 吐尾随垃圾 token 99（必须被忽略），槽位 1 命中 EOS
    streamer.put([[99n], [1n]]);
    streamer.end();

    expect(done).toHaveBeenCalledTimes(2);
    const sums = streamer.summaries();
    expect(sums[0]?.text).toBe('你好');
    expect(sums[0]?.tokens).toBe(2);
    expect(sums[1]?.text).toBe('世界好');
    expect(sums[1]?.tokens).toBe(3);
    expect(deltas.some(([, d]) => d.includes('错'))).toBe(false);
  });
});

describe('alignBatchTokenIds', () => {
  it('在首个 <turn|> 后插入换行 token 对齐等长且 attention_mask 全为 1', () => {
    const { input_ids, attention_mask, promptLength } = alignBatchTokenIds(
      [
        [2, 105, 9731, 106, 107, 105, 2364, 10],
        [2, 105, 9731, 106, 107, 105, 2364, 10, 11, 12],
      ],
      { insertAfterTokenId: 106, fillTokenId: 107 },
    );
    expect(promptLength).toBe(10);
    expect(input_ids.dims).toEqual([2, 10]);
    expect(attention_mask.dims).toEqual([2, 10]);
    expect(input_ids.tolist()[0].map(Number)).toEqual([
      2, 105, 9731, 106, 107, 107, 107, 105, 2364, 10,
    ]);
    expect(input_ids.tolist()[1].map(Number)).toEqual([
      2, 105, 9731, 106, 107, 105, 2364, 10, 11, 12,
    ]);
    expect(attention_mask.tolist()[0].map(Number)).toEqual([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
  });
});

function rawUint16View(tensor: Tensor): Uint16Array {
  const data = tensor.data as ArrayBufferView;
  return new Uint16Array(data.buffer, data.byteOffset, data.byteLength / 2);
}

describe('tilePrefixCache', () => {
  it('将 [1, 1, P, D] Float16 Uint16Array 精确平铺为 [B, 1, P, D] 并装入 ReusableCache', () => {
    const kData = new Uint16Array([0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600]);
    const vData = new Uint16Array([0x3800, 0x3a00, 0x3e00, 0x4100, 0x4300, 0x4700]);
    const prefixCpu: Record<string, PrefixCpuTensor> = {
      'past_key_values.0.key': { data: kData, dims: [1, 1, 3, 2] },
      'past_key_values.0.value': { data: vData, dims: [1, 1, 3, 2] },
    };

    const cache = tilePrefixCache(prefixCpu, 4);
    expect(cache).toBeInstanceOf(ReusableCache);
    expect(Object.keys(cache).sort()).toEqual(['past_key_values.0.key', 'past_key_values.0.value']);
    expect(cache.get_seq_length()).toBe(3);

    const kTensor = cache['past_key_values.0.key'] as Tensor;
    const vTensor = cache['past_key_values.0.value'] as Tensor;
    expect(kTensor.type).toBe('float16');
    expect(kTensor.dims).toEqual([4, 1, 3, 2]);
    expect(vTensor.dims).toEqual([4, 1, 3, 2]);

    const kBits = rawUint16View(kTensor);
    const vBits = rawUint16View(vTensor);
    for (let b = 0; b < 4; b++) {
      expect(Array.from(kBits.subarray(b * 6, (b + 1) * 6))).toEqual(Array.from(kData));
      expect(Array.from(vBits.subarray(b * 6, (b + 1) * 6))).toEqual(Array.from(vData));
    }
  });

  it('校验非法 batchSize 与非 batch=1 前缀张量', () => {
    const valid: Record<string, PrefixCpuTensor> = {
      'past_key_values.0.key': { data: new Uint16Array(4), dims: [1, 1, 2, 2] },
    };
    expect(() => tilePrefixCache(valid, 0)).toThrow(RangeError);
    expect(() => tilePrefixCache(valid, -1)).toThrow(RangeError);

    const badBatch: Record<string, PrefixCpuTensor> = {
      'past_key_values.0.key': { data: new Uint16Array(8), dims: [2, 1, 2, 2] },
    };
    expect(() => tilePrefixCache(badBatch, 3)).toThrow();
  });
});

describe('shouldCompactBatch & sliceBatchRowsFloat16 & compactKvCache', () => {
  it('精确匹配 WebGPU 耗时悬崖触发条件（>=4→<=3 或 >=2→1）', () => {
    expect(shouldCompactBatch(8, 7)).toBe(false);
    expect(shouldCompactBatch(8, 5)).toBe(false);
    expect(shouldCompactBatch(8, 4)).toBe(false);
    expect(shouldCompactBatch(8, 3)).toBe(true);
    expect(shouldCompactBatch(8, 2)).toBe(true);
    expect(shouldCompactBatch(8, 1)).toBe(true);
    expect(shouldCompactBatch(4, 3)).toBe(true);
    expect(shouldCompactBatch(3, 2)).toBe(false);
    expect(shouldCompactBatch(3, 1)).toBe(true);
    expect(shouldCompactBatch(2, 1)).toBe(true);
    expect(shouldCompactBatch(2, 0)).toBe(false);
    expect(shouldCompactBatch(1, 0)).toBe(false);
    expect(shouldCompactBatch(4, 4)).toBe(false);
  });

  it('按存活行索引精确切片 float16 KV 张量', () => {
    // shape [4, 1, 2, 2] => rowStride = 4 (rows 0..3: 10..13, 20..23, 30..33, 40..43)
    const data = new Uint16Array([10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 40, 41, 42, 43]);
    const sliced = sliceBatchRowsFloat16(data, [4, 1, 2, 2], [1, 3]);
    expect(sliced.type).toBe('float16');
    expect(sliced.dims).toEqual([2, 1, 2, 2]);
    expect(Array.from(rawUint16View(sliced))).toEqual([20, 21, 22, 23, 40, 41, 42, 43]);
  });

  it('compactKvCache 回读所有 GPU KV 张量、裁剪行并恰好释放每个旧 GPU buffer 一次', async () => {
    const cache = new ReusableCache();
    const kData = new Uint16Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    const vData = new Uint16Array([101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]);
    const gpuK = {
      location: 'gpu-buffer',
      dims: [3, 1, 2, 2],
      getData: vi.fn(async (_release?: boolean) => kData),
      dispose: vi.fn(),
    };
    const gpuV = {
      location: 'gpu-buffer',
      dims: [3, 1, 2, 2],
      getData: vi.fn(async (_release?: boolean) => vData),
      dispose: vi.fn(),
    };
    cache.update({
      'past_key_values.0.key': gpuK,
      'past_key_values.0.value': gpuV,
    });

    await compactKvCache(cache, [0, 2]);

    expect(gpuK.getData).toHaveBeenCalledWith(true);
    expect(gpuV.getData).toHaveBeenCalledWith(true);
    expect(gpuK.dispose).toHaveBeenCalledTimes(1);
    expect(gpuV.dispose).toHaveBeenCalledTimes(1);

    const nextK = cache['past_key_values.0.key'] as Tensor;
    const nextV = cache['past_key_values.0.value'] as Tensor;
    expect(nextK.dims).toEqual([2, 1, 2, 2]);
    expect(Array.from(rawUint16View(nextK))).toEqual([1, 2, 3, 4, 9, 10, 11, 12]);
    expect(Array.from(rawUint16View(nextV))).toEqual([101, 102, 103, 104, 109, 110, 111, 112]);
  });
});

interface MockGpuKvTensor {
  location: string;
  dims: number[];
  data: Uint16Array;
  getData: ReturnType<typeof vi.fn>;
  dispose: ReturnType<typeof vi.fn>;
}

function makeMockGpuKv(data: Uint16Array, dims: number[]): MockGpuKvTensor {
  const tensor: MockGpuKvTensor = {
    location: 'gpu-buffer',
    dims,
    data,
    getData: vi.fn(async () => data),
    dispose: vi.fn(() => {
      tensor.location = 'none';
    }),
  };
  return tensor;
}

describe('generateBatchedWithCompaction', () => {
  it('完整执行 B=8 → B=2 → B=1 跨悬崖压缩、保留各槽位 KV 归属、正确流式输出且零 GPU buffer 泄漏', async () => {
    const EOS = 106;
    const VOCAB = 120;
    const D = 2;

    // 8 个槽位各自预设的 token 序列（含 EOS 106）：
    // - 槽位 0, 1：步 1 结束（8→6，不触发压缩）
    // - 槽位 2, 3, 4, 5：步 2 结束（6→2，触发 8→2 压缩！）
    // - 槽位 6：步 4 结束（2→1，触发 2→1 压缩！）
    // - 槽位 7：步 6 结束（1→0，结束）
    const plans: number[][] = [
      [10, EOS], // slot 0 (len 2)
      [11, EOS], // slot 1 (len 2)
      [12, 22, EOS], // slot 2 (len 3)
      [13, 23, EOS], // slot 3 (len 3)
      [14, 24, EOS], // slot 4 (len 3)
      [15, 25, EOS], // slot 5 (len 3)
      [16, 26, 36, 46, EOS], // slot 6 (len 5)
      [17, 27, 37, 47, 57, 67, EOS], // slot 7 (len 7)
    ];

    const vocab: Record<number, string> = {};
    for (let s = 0; s < plans.length; s++) {
      for (const id of plans[s]!) {
        if (id !== EOS) vocab[id] = `t${id}_`;
      }
    }

    const createdGpuTensors: Array<{ dispose: ReturnType<typeof vi.fn>; tag: string }> = [];
    const forwardHistory: Array<{
      batch: number;
      inputSeq: number;
      maskLen: number;
      kvBatch: number | null;
      kvSeq: number;
      slotTags: number[];
    }> = [];

    let stepIdx = 0;
    const mockModel = {
      async forward(inputs: Record<string, any>) {
        const inputIds = inputs.input_ids as Tensor;
        const mask = inputs.attention_mask as Tensor;
        const pkv = inputs.past_key_values as ReusableCache | undefined;
        const batch = inputIds.dims[0]!;
        const inputSeq = inputIds.dims[1]!;
        const maskLen = mask.dims[1]!;

        // 通过 KV 首元素读取每个存活行对应的原始 slot tag，校验压缩没有错位！
        let slotTags: number[];
        let kvBatch: number | null = null;
        let kvSeq = 0;
        if (pkv && Object.keys(pkv).length > 0) {
          const prevK = pkv['past_key_values.0.key'];
          kvBatch = prevK.dims[0];
          kvSeq = prevK.dims[2];
          const prevBits = await readFloat16AsUint16(prevK, false);
          const stride = kvSeq * D;
          slotTags = Array.from({ length: batch }, (_, r) => prevBits[r * stride]! - 1000);
        } else {
          // step 0：从 prompt 最后一个 token 编码出 slot id（200 + slot）
          const rows = inputIds.tolist() as bigint[][];
          slotTags = rows.map((r) => Number(r[r.length - 1]!) - 200);
        }

        forwardHistory.push({ batch, inputSeq, maskLen, kvBatch, kvSeq, slotTags });

        // 构造 [batch, 1, VOCAB] logits，为每个存活槽位把目标 token 设为最高分
        const logitsData = new Float32Array(batch * VOCAB).fill(-10);
        for (let r = 0; r < batch; r++) {
          const origSlot = slotTags[r]!;
          const plan = plans[origSlot]!;
          const tok = plan[Math.min(stepIdx, plan.length - 1)]!;
          logitsData[r * VOCAB + tok] = 10;
        }

        const nextSeq = maskLen;
        const kBuf = new Uint16Array(batch * nextSeq * D);
        const vBuf = new Uint16Array(batch * nextSeq * D);
        for (let r = 0; r < batch; r++) {
          const tag = 1000 + slotTags[r]!;
          kBuf.fill(tag, r * nextSeq * D, (r + 1) * nextSeq * D);
          vBuf.fill(tag + 100, r * nextSeq * D, (r + 1) * nextSeq * D);
        }

        const presentK = makeMockGpuKv(kBuf, [batch, 1, nextSeq, D]);
        const presentV = makeMockGpuKv(vBuf, [batch, 1, nextSeq, D]);
        const auxGpu = { location: 'gpu-buffer', dispose: vi.fn() };
        createdGpuTensors.push(
          { dispose: presentK.dispose, tag: `step${stepIdx}.k` },
          { dispose: presentV.dispose, tag: `step${stepIdx}.v` },
          { dispose: auxGpu.dispose, tag: `step${stepIdx}.aux` },
        );

        stepIdx += 1;
        return {
          logits: new Tensor('float32', logitsData, [batch, 1, VOCAB]),
          'present.0.key': presentK,
          'present.0.value': presentV,
          aux_hidden: auxGpu,
        };
      },
    };

    const sequences = Array.from({ length: 8 }, (_, slot) => [2, 105, 106, 107, 200 + slot]);
    const { input_ids, attention_mask } = alignBatchTokenIds(sequences, {
      insertAfterTokenId: 106,
      fillTokenId: 107,
    });

    const doneBySlot = new Map<number, { text: string; tokens: number }>();
    const streamer = new BatchTextStreamer(fakeTokenizer(vocab, [1, EOS]), {
      batchSize: 8,
      eosTokenIds: [1, EOS],
      slotMaxNewTokens: Array(8).fill(20),
      startedAt: performance.now(),
      onSlotDone: (info) => doneBySlot.set(info.slot, { text: info.text, tokens: info.tokens }),
    });

    const { compactions } = await generateBatchedWithCompaction({
      model: mockModel,
      input_ids,
      attention_mask,
      eosTokenIds: [1, EOS],
      slotMaxNewTokens: Array(8).fill(20),
      repetitionPenalty: 1.0,
      noRepeatNgramSize: 0,
      streamer,
    });

    // 1) 验证精确发生两次跨悬崖压缩：B=8→2（step 2）与 B=2→1（step 4）
    expect(compactions).toEqual([
      { fromBatch: 8, toBatch: 2, step: 2, seqLen: 7 },
      { fromBatch: 2, toBatch: 1, step: 4, seqLen: 9 },
    ]);

    // 2) 验证每一步 forward 的真实 batch 大小、attention_mask 长度与存活槽位 KV 归属
    expect(forwardHistory.map((h) => h.batch)).toEqual([8, 8, 8, 2, 2, 1, 1]);
    expect(forwardHistory[3]?.slotTags).toEqual([6, 7]);
    expect(forwardHistory[3]?.kvBatch).toBe(2);
    expect(forwardHistory[3]?.kvSeq).toBe(7);
    expect(forwardHistory[3]?.maskLen).toBe(8);
    expect(forwardHistory[5]?.slotTags).toEqual([7]);
    expect(forwardHistory[5]?.kvBatch).toBe(1);
    expect(forwardHistory[5]?.kvSeq).toBe(9);
    expect(forwardHistory[5]?.maskLen).toBe(10);

    // 3) 验证所有 8 个槽位的最终译文和 token 计数与预设完全一致
    expect(doneBySlot.size).toBe(8);
    expect(doneBySlot.get(0)).toEqual({ text: 't10_', tokens: 1 });
    expect(doneBySlot.get(1)).toEqual({ text: 't11_', tokens: 1 });
    expect(doneBySlot.get(2)).toEqual({ text: 't12_t22_', tokens: 2 });
    expect(doneBySlot.get(5)).toEqual({ text: 't15_t25_', tokens: 2 });
    expect(doneBySlot.get(6)).toEqual({ text: 't16_t26_t36_t46_', tokens: 4 });
    expect(doneBySlot.get(7)).toEqual({ text: 't17_t27_t37_t47_t57_t67_', tokens: 6 });

    // 4) 验证零 GPU buffer 泄漏：每个 step 创建的 present.* 与 aux GPU 张量都恰好释放 1 次
    expect(createdGpuTensors.length).toBe(7 * 3);
    for (const item of createdGpuTensors) {
      expect(item.dispose, `${item.tag} should be disposed exactly once`).toHaveBeenCalledTimes(1);
    }
  });

  it('复用 tilePrefixCache：step 0 仅 prefill 后缀并释放全部临时 GPU 张量', async () => {
    const EOS = 106;
    const VOCAB = 120;
    const prefixCpu: Record<string, PrefixCpuTensor> = {
      'past_key_values.0.key': {
        data: new Uint16Array([0x3c00, 0x3c00, 0x4000, 0x4000, 0x4200, 0x4200]),
        dims: [1, 1, 3, 2],
      },
      'past_key_values.0.value': {
        data: new Uint16Array([0x3800, 0x3800, 0x3a00, 0x3a00, 0x3e00, 0x3e00]),
        dims: [1, 1, 3, 2],
      },
    };
    const tiledCache = tilePrefixCache(prefixCpu, 2);

    const seenSteps: Array<{ inputIds: number[][]; maskDims: number[]; pastSeq: number }> = [];
    const gpuTensors: MockGpuKvTensor[] = [];

    const mockModel = {
      async forward(inputs: Record<string, any>) {
        const ids = inputs.input_ids as Tensor;
        const mask = inputs.attention_mask as Tensor;
        const pkv = inputs.past_key_values as ReusableCache;
        seenSteps.push({
          inputIds: (ids.tolist() as bigint[][]).map((r) => r.map(Number)),
          maskDims: [...mask.dims],
          pastSeq: pkv.get_seq_length(),
        });

        const batch = ids.dims[0]!;
        const nextSeq = mask.dims[1]!;
        const logitsData = new Float32Array(batch * VOCAB).fill(-10);
        const tok = seenSteps.length === 1 ? 20 : EOS;
        for (let r = 0; r < batch; r++) logitsData[r * VOCAB + tok] = 10;

        const pk = makeMockGpuKv(new Uint16Array(batch * nextSeq * 2), [batch, 1, nextSeq, 2]);
        const pv = makeMockGpuKv(new Uint16Array(batch * nextSeq * 2), [batch, 1, nextSeq, 2]);
        gpuTensors.push(pk, pv);
        return {
          logits: new Tensor('float32', logitsData, [batch, 1, VOCAB]),
          'present.0.key': pk,
          'present.0.value': pv,
        };
      },
    };

    // 前缀长度 3（[2, 105, 106]），后缀长度 2（[107, 50] / [107, 51]）
    const { input_ids, attention_mask } = alignBatchTokenIds(
      [
        [2, 105, 106, 107, 50],
        [2, 105, 106, 107, 51],
      ],
      { insertAfterTokenId: 106, fillTokenId: 107 },
    );

    const { sequencesBySlot } = await generateBatchedWithCompaction({
      model: mockModel,
      input_ids,
      attention_mask,
      past_key_values: tiledCache,
      eosTokenIds: [EOS],
      slotMaxNewTokens: [5, 5],
      repetitionPenalty: 1.0,
      noRepeatNgramSize: 0,
    });

    // Step 0 只喂入后缀 [2, 2]，但 attention_mask 为完整 [2, 5]，past_key_values seqLen 为 3
    expect(seenSteps[0]).toEqual({
      inputIds: [
        [107, 50],
        [107, 51],
      ],
      maskDims: [2, 5],
      pastSeq: 3,
    });
    expect(seenSteps[1]).toEqual({
      inputIds: [[20], [20]],
      maskDims: [2, 6],
      pastSeq: 5,
    });
    expect(sequencesBySlot[0]?.map(Number)).toEqual([2, 105, 106, 107, 50, 20, EOS]);
    expect(sequencesBySlot[1]?.map(Number)).toEqual([2, 105, 106, 107, 51, 20, EOS]);
    for (const t of gpuTensors) {
      expect(t.dispose).toHaveBeenCalledTimes(1);
    }
  });

  it('应用 RepetitionPenalty 与 NoRepeatNGram，并支持 signal 中断立即释放 GPU buffer', async () => {
    const EOS = 106;
    const VOCAB = 120;
    const controller = new AbortController();
    const gpuTensors: MockGpuKvTensor[] = [];
    let calls = 0;

    const mockModel = {
      async forward(inputs: Record<string, any>) {
        calls += 1;
        const batch = (inputs.input_ids as Tensor).dims[0]!;
        const nextSeq = (inputs.attention_mask as Tensor).dims[1]!;
        const logitsData = new Float32Array(batch * VOCAB).fill(-10);
        // token 50 已在 prompt 中出现过，分值 1.1；token 51 未出现，分值 1.0。
        // 在 repetitionPenalty = 1.5 下，50 被压到 1.1 / 1.5 = 0.733 < 1.0，应选出 51！
        for (let r = 0; r < batch; r++) {
          logitsData[r * VOCAB + 50] = 1.1;
          logitsData[r * VOCAB + 51] = 1.0;
        }
        const pk = makeMockGpuKv(new Uint16Array(batch * nextSeq * 2), [batch, 1, nextSeq, 2]);
        gpuTensors.push(pk);
        if (calls === 2) controller.abort();
        return {
          logits: new Tensor('float32', logitsData, [batch, 1, VOCAB]),
          'present.0.key': pk,
        };
      },
    };

    const { input_ids, attention_mask } = alignBatchTokenIds(
      [
        [2, 50],
        [2, 50],
      ],
      { insertAfterTokenId: 106, fillTokenId: 107 },
    );

    const { sequencesBySlot } = await generateBatchedWithCompaction({
      model: mockModel,
      input_ids,
      attention_mask,
      eosTokenIds: [EOS],
      slotMaxNewTokens: [10, 10],
      repetitionPenalty: 1.5,
      noRepeatNgramSize: 6,
      signal: controller.signal,
    });

    expect(calls).toBe(2);
    // 第 1 步因 repetitionPenalty 选出 51；第 2 步前向内触发 abort，不再推进第 3 步
    expect(sequencesBySlot[0]?.map(Number)).toEqual([2, 50, 51]);
    for (const t of gpuTensors) {
      expect(t.dispose).toHaveBeenCalledTimes(1);
    }
  });
});
