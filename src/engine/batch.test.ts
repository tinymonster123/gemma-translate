import { describe, expect, it, vi } from 'vitest';
import { alignBatchTokenIds, BatchTextStreamer, StickyBatchEosCriteria } from './batch';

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
