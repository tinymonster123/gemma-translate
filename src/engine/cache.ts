// 可复用的 KV cache：保留 system prompt 前缀张量，同时及时释放每步解码覆盖掉的
// 中间 GPU buffer（避免 DynamicCache 释放前缀，也避免 Object.assign 泄漏显存）。

export interface DisposableTensor {
  location?: string;
  dims?: number[];
  dispose?: () => void;
}

function disposeIfGpu(value: unknown): void {
  const tensor = value as DisposableTensor | null | undefined;
  if (tensor?.location === 'gpu-buffer') {
    tensor.dispose?.();
  }
}

export class ReusableCache {
  [key: string]: any;

  // 必须使用 ES 私有字段而非 TS private 属性：transformers.js 通过 Object.keys(cache)
  // 判断 cache 是否为空并遍历张量，任何可枚举自有属性都会破坏 prefix cache 初始化。
  #protectedValues = new Set<unknown>();

  /** 标记一批不可在 update/reset 中被释放的前缀张量。 */
  protect(entries: Record<string, unknown>): void {
    this.#protectedValues.clear();
    for (const value of Object.values(entries)) {
      if (value != null) this.#protectedValues.add(value);
    }
  }

  get_seq_length(): number {
    for (const name of Object.keys(this)) {
      if (name.startsWith('past_key_values.')) {
        const dims = (this[name] as DisposableTensor | undefined)?.dims;
        if (Array.isArray(dims) && dims.length >= 2) return dims.at(-2) ?? 0;
      }
    }
    return 0;
  }

  update(entries: Record<string, unknown>): void {
    for (const [key, next] of Object.entries(entries)) {
      const prev = this[key];
      if (prev !== undefined && prev !== next && !this.#protectedValues.has(prev)) {
        disposeIfGpu(prev);
      }
      this[key] = next;
    }
  }

  /** 释放本次生成新增/覆盖的所有非前缀 GPU 张量，并恢复到 prefix 快照。 */
  resetTo(prefix: Record<string, unknown>): void {
    for (const key of Object.keys(this)) {
      if (!key.startsWith('past_key_values.')) continue;
      const cur = this[key];
      const base = prefix[key];
      if (cur !== base && !this.#protectedValues.has(cur)) {
        disposeIfGpu(cur);
      }
      if (key in prefix) {
        this[key] = base;
      } else {
        delete this[key];
      }
    }
    for (const [key, base] of Object.entries(prefix)) {
      this[key] = base;
    }
  }

  /** 彻底释放全部张量（含前缀），用于卸载模型或闲置回收。 */
  dispose(): void {
    const disposed = new Set<unknown>();
    for (const key of Object.keys(this)) {
      if (!key.startsWith('past_key_values.')) continue;
      const value = this[key];
      if (value != null && !disposed.has(value)) {
        disposeIfGpu(value);
        disposed.add(value);
      }
      delete this[key];
    }
    for (const value of this.#protectedValues) {
      if (!disposed.has(value)) {
        disposeIfGpu(value);
        disposed.add(value);
      }
    }
    this.#protectedValues.clear();
  }
}
