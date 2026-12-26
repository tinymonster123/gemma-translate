import { describe, expect, it } from 'vitest';
import { estimateBatchMs, estimateSerialMs, pickNextBatch, planBatchSize } from './scheduler';

describe('planBatchSize', () => {
  it('避开 N=4..6 的 MatMulNBitsWideTile 悬崖死亡区', () => {
    expect(planBatchSize(1, 'viewport')).toBe(1);
    expect(planBatchSize(2, 'viewport')).toBe(2);
    expect(planBatchSize(3, 'viewport')).toBe(3);
    expect(planBatchSize(4, 'viewport')).toBe(2);
    expect(planBatchSize(5, 'viewport')).toBe(3);

    expect(planBatchSize(1, 'offscreen')).toBe(1);
    expect(planBatchSize(2, 'offscreen')).toBe(2);
    expect(planBatchSize(3, 'offscreen')).toBe(3);
    expect(planBatchSize(4, 'offscreen')).toBe(2);
    expect(planBatchSize(5, 'offscreen')).toBe(3);
    expect(planBatchSize(6, 'offscreen')).toBe(3);
    expect(planBatchSize(7, 'offscreen')).toBe(7);
    expect(planBatchSize(8, 'offscreen')).toBe(8);
    expect(planBatchSize(20, 'offscreen')).toBe(12);
  });
});

describe('pickNextBatch', () => {
  it('视口内同长度正文优先合批 batch<=3，且不混入短标题', () => {
    const items = [
      { id: 0, text: 'a'.repeat(180), singleChunk: true },
      { id: 1, text: 'Short title', singleChunk: true },
      { id: 2, text: 'b'.repeat(200), singleChunk: true },
      { id: 3, text: 'c'.repeat(190), singleChunk: true },
    ];
    const picked = pickNextBatch(items, new Set([0, 1, 2, 3]));
    expect(picked?.mode).toBe('viewport');
    expect(picked?.items.map((x) => x.id)).toEqual([0, 2, 3]);
  });

  it('视口内孤立超长段不与短标题强行合批，直接走单段 prefixCache', () => {
    const items = [
      { id: 0, text: 'Short heading A', singleChunk: true },
      { id: 1, text: 'Short heading B', singleChunk: true },
      { id: 2, text: 'x'.repeat(260), singleChunk: true },
    ];
    // 先取短标题（若短标题合批不划算或只合短标题，绝不把 260 字长段拉进来）
    const picked = pickNextBatch(items, new Set([0, 1, 2]));
    expect(picked?.items.some((x) => x.id === 2)).toBe(false);
  });

  it('视口外多段相似长度正文聚成 batch=8..12 摊薄 WideTile 成本', () => {
    const items = Array.from({ length: 10 }, (_, i) => ({
      id: i,
      text: 'x'.repeat(180 + (i % 3) * 15),
      singleChunk: true,
    }));
    const picked = pickNextBatch(items, new Set());
    expect(picked?.mode).toBe('offscreen');
    expect(picked?.items.length).toBeGreaterThanOrEqual(8);
    expect(estimateBatchMs(picked!.items.map((x) => x.text.length))).toBeLessThan(
      estimateSerialMs(picked!.items.map((x) => x.text.length)),
    );
  });

  it('多块超长段单独翻译，不混入普通批次', () => {
    const items = [
      { id: 0, text: 'long...', singleChunk: false },
      { id: 1, text: 'short', singleChunk: true },
    ];
    const picked = pickNextBatch(items, new Set([0, 1]));
    expect(picked?.items.map((x) => x.id)).toEqual([0]);
  });

  it('视口外 WideTile 允许适度长度差异（<=2.6）但仍拒绝极端悬殊与 N=4..6 死亡区', () => {
    const moderate = [
      { id: 0, text: 'a'.repeat(100), singleChunk: true },
      ...Array.from({ length: 7 }, (_, i) => ({
        id: i + 1,
        text: 'b'.repeat(240), // ratio = 2.4 <= 2.6
        singleChunk: true,
      })),
      { id: 8, text: 'c'.repeat(300), singleChunk: true }, // ratio = 3.0 > 2.6
    ];
    const picked = pickNextBatch(moderate, new Set());
    expect(picked?.mode).toBe('offscreen');
    expect(picked?.items.length).toBe(8);
    expect(picked?.items.some((x) => x.id === 8)).toBe(false);

    // 仅 5 段相似文本时严格避开 N=4..6 死亡区，取 <=3
    const five = Array.from({ length: 5 }, (_, i) => ({
      id: i,
      text: 'x'.repeat(180),
      singleChunk: true,
    }));
    const pickedFive = pickNextBatch(five, new Set());
    expect(pickedFive?.items.length).toBeLessThanOrEqual(3);
  });
});

describe('estimateBatchMs (tail compaction)', () => {
  it('拖尾单段压缩后按 SERIAL_STEP_MS 收尾，远低于未压缩的 WideTile 步耗时', () => {
    // 7 段 120 字（30 tok）+ 1 段 280 字（70 tok）：
    // 30 步后 8→1 压缩，剩余 40 步按 26ms/step 而非 ~106ms/step。
    const base = Array(7).fill(120);
    const withShort8 = [...base, 120];
    const withStraggler = [...base, 280];
    const extraMs = estimateBatchMs(withStraggler) - estimateBatchMs(withShort8);
    // 额外 prefill（40*1.85*8 = 592ms）+ 12ms 压缩 + 40*26ms（1040ms）≈ 1644ms，
    // 若未压缩仅 decode 拖尾就要 40*105.8 = 4232ms！
    expect(extraMs).toBeLessThan(2000);
    expect(estimateBatchMs(withStraggler)).toBeLessThan(estimateSerialMs(withStraggler));
  });

  it('中等正文 3 段合批依然盈利', () => {
    const lengths = [160, 160, 160];
    expect(estimateBatchMs(lengths)).toBeLessThan(estimateSerialMs(lengths));
  });
});
