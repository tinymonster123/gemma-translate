import { describe, expect, it, vi } from 'vitest';
import { ReusableCache } from './cache';

function gpuTensor(seqLen: number) {
  return {
    location: 'gpu-buffer',
    dims: [1, 1, seqLen, 256],
    dispose: vi.fn<() => void>(),
  };
}

describe('ReusableCache', () => {
  it('update 释放被覆盖的中间步 GPU 张量，但不释放受保护的前缀张量', () => {
    const cache = new ReusableCache();
    const p0 = gpuTensor(20);
    const prefix = { 'past_key_values.0.key': p0 };
    cache.update(prefix);
    cache.protect(prefix);

    const step1 = gpuTensor(25);
    cache.update({ 'past_key_values.0.key': step1 });
    expect(p0.dispose).not.toHaveBeenCalled();
    expect(cache.get_seq_length()).toBe(25);

    const step2 = gpuTensor(26);
    cache.update({ 'past_key_values.0.key': step2 });
    expect(step1.dispose).toHaveBeenCalledTimes(1);
    expect(p0.dispose).not.toHaveBeenCalled();
    expect(cache.get_seq_length()).toBe(26);
  });

  it('resetTo 释放最后一步的同 key GPU 张量并恢复前缀快照', () => {
    const cache = new ReusableCache();
    const p0 = gpuTensor(20);
    const prefix = { 'past_key_values.0.key': p0 };
    cache.update(prefix);
    cache.protect(prefix);

    const finalStep = gpuTensor(42);
    const extraKey = gpuTensor(42);
    cache.update({
      'past_key_values.0.key': finalStep,
      'past_key_values.1.key': extraKey,
    });

    cache.resetTo(prefix);

    expect(finalStep.dispose).toHaveBeenCalledTimes(1);
    expect(extraKey.dispose).toHaveBeenCalledTimes(1);
    expect(p0.dispose).not.toHaveBeenCalled();
    expect(cache['past_key_values.0.key']).toBe(p0);
    expect('past_key_values.1.key' in cache).toBe(false);
    expect(cache.get_seq_length()).toBe(20);
  });

  it('dispose 释放包含前缀在内的所有 GPU 张量且不重复释放', () => {
    const cache = new ReusableCache();
    const p0 = gpuTensor(20);
    const prefix = { 'past_key_values.0.key': p0 };
    cache.update(prefix);
    cache.protect(prefix);

    cache.dispose();
    expect(p0.dispose).toHaveBeenCalledTimes(1);
    expect(cache.get_seq_length()).toBe(0);
  });
});
