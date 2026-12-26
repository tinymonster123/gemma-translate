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
});
