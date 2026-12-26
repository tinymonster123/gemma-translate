export const DEFAULT_CACHE_DB_NAME = 'gemma-translate-cache';
export const DEFAULT_CACHE_STORE_NAME = 'segments';
export const DEFAULT_MODEL_VERSION = 'gemma-4-e2b-v1';
export const DEFAULT_MAX_ENTRIES = 5000;

const DB_SCHEMA_VERSION = 1;
const UPDATED_AT_INDEX = 'by_updatedAt';

export interface TranslationCacheRecord {
  key: string;
  text: string;
  updatedAt: number;
}

export interface TranslationCacheOptions {
  /** IndexedDB 数据库名（默认 'gemma-translate-cache'） */
  dbName?: string;
  /** ObjectStore 名（默认 'segments'） */
  storeName?: string;
  /** 最大缓存条目数，超出时按 LRU 淘汰（默认 5000） */
  maxEntries?: number;
  /** 模型 / schema 版本标签，升级后自动失效旧译文（默认 'gemma-4-e2b-v1'） */
  modelVersion?: string;
  /** 可选注入 IDBFactory；传 null 时强制走内存 Map（便于测试或禁用持久化） */
  indexedDB?: IDBFactory | null;
  /** 可选时钟注入（默认 Date.now） */
  now?: () => number;
}

/** 规范化段文本：去掉首尾空白并折叠连续空白，让不同排版的相同文案命中同一缓存键。 */
export function normalizeSegmentText(text: string): string {
  return text.trim().replace(/\s+/g, ' ');
}

/** 生成包含模型版本、目标语言与规范化原文的唯一缓存键；无效输入返回空串。 */
export function makeCacheKey(modelVersion: string, targetCode: string, text: string): string {
  const version = modelVersion.trim();
  const target = targetCode.trim();
  const normalized = normalizeSegmentText(text);
  if (!version || !target || !normalized) return '';
  return `${version}\0${target}\0${normalized}`;
}

/**
 * 段级译文持久化 LRU 缓存。
 *
 * 优先写入 IndexedDB（`gemma-translate-cache` / `segments`），当环境不支持或被
 * 隐私模式 / CSP 拦截时静默降级为内存 Map；任何存储异常都不会向外抛出，确保
 * 翻译主流程绝不因缓存故障中断。
 */
export class TranslationCache {
  readonly dbName: string;
  readonly storeName: string;
  readonly maxEntries: number;
  readonly modelVersion: string;

  private readonly injectedFactory: IDBFactory | null | undefined;
  private readonly now: () => number;
  private readonly memory = new Map<string, TranslationCacheRecord>();

  private db: IDBDatabase | null = null;
  private dbPromise: Promise<IDBDatabase | null> | null = null;
  private fallbackOnly = false;
  private lastTimestamp = 0;

  constructor(options: TranslationCacheOptions = {}) {
    this.dbName = options.dbName ?? DEFAULT_CACHE_DB_NAME;
    this.storeName = options.storeName ?? DEFAULT_CACHE_STORE_NAME;
    this.maxEntries =
      options.maxEntries !== undefined && Number.isFinite(options.maxEntries)
        ? Math.max(0, Math.floor(options.maxEntries))
        : DEFAULT_MAX_ENTRIES;
    this.modelVersion = options.modelVersion ?? DEFAULT_MODEL_VERSION;
    this.injectedFactory = options.indexedDB;
    this.now = options.now ?? (() => Date.now());
  }

  async get(targetCode: string, text: string): Promise<string | null> {
    const key = makeCacheKey(this.modelVersion, targetCode, text);
    if (!key) return null;

    const db = await this.openDb();
    if (!db) return this.getMemory(key);

    let found: string | null = null;
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(this.storeName, 'readwrite');
        const store = tx.objectStore(this.storeName);

        const req = store.get(key);
        req.onsuccess = () => {
          const record = req.result as TranslationCacheRecord | undefined;
          if (record && typeof record.text === 'string') {
            found = record.text;
            try {
              store.put({
                key: record.key,
                text: record.text,
                updatedAt: this.nextTimestamp(),
              } satisfies TranslationCacheRecord);
            } catch {
              // LRU 时间戳刷新失败不影响命中结果
            }
          }
        };
        req.onerror = () => reject(req.error ?? new Error('IDB get failed'));
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error('IDB transaction error'));
        tx.onabort = () => reject(tx.error ?? new Error('IDB transaction aborted'));
      });
      return found;
    } catch {
      return found ?? this.getMemory(key);
    }
  }

  /**
   * 批量读取多个段落的缓存译文。
   * 返回的 Map 以调用方传入的原始字符串为键，仅包含命中的条目；
   * 空白变体或重复文案会去重查询并全部映射到对应译文。
   */
  async getMany(targetCode: string, texts: readonly string[]): Promise<Map<string, string>> {
    const result = new Map<string, string>();
    if (!texts.length) return result;

    const keyToOriginals = new Map<string, string[]>();
    for (const original of texts) {
      const key = makeCacheKey(this.modelVersion, targetCode, original);
      if (!key) continue;
      const list = keyToOriginals.get(key);
      if (list) list.push(original);
      else keyToOriginals.set(key, [original]);
    }
    if (keyToOriginals.size === 0) return result;

    const db = await this.openDb();
    if (!db) {
      for (const [key, originals] of keyToOriginals) {
        const hit = this.getMemory(key);
        if (hit !== null) {
          for (const orig of originals) result.set(orig, hit);
        }
      }
      return result;
    }

    const hitsByKey = new Map<string, string>();
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(this.storeName, 'readwrite');
        const store = tx.objectStore(this.storeName);

        for (const key of keyToOriginals.keys()) {
          const req = store.get(key);
          req.onsuccess = () => {
            const record = req.result as TranslationCacheRecord | undefined;
            if (record && typeof record.text === 'string') {
              hitsByKey.set(key, record.text);
              try {
                store.put({
                  key: record.key,
                  text: record.text,
                  updatedAt: this.nextTimestamp(),
                } satisfies TranslationCacheRecord);
              } catch {
                // LRU 时间戳刷新失败不影响命中结果
              }
            }
          };
          req.onerror = () => reject(req.error ?? new Error('IDB getMany failed'));
        }

        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error('IDB transaction error'));
        tx.onabort = () => reject(tx.error ?? new Error('IDB transaction aborted'));
      });

      for (const [key, hit] of hitsByKey) {
        const originals = keyToOriginals.get(key);
        if (!originals) continue;
        for (const orig of originals) result.set(orig, hit);
      }
      return result;
    } catch {
      for (const [key, originals] of keyToOriginals) {
        const hit = hitsByKey.get(key) ?? this.getMemory(key);
        if (hit !== null) {
          for (const orig of originals) result.set(orig, hit);
        }
      }
      return result;
    }
  }

  async set(targetCode: string, text: string, translated: string): Promise<void> {
    if (this.maxEntries <= 0) return;
    const key = makeCacheKey(this.modelVersion, targetCode, text);
    if (!key || !translated.trim()) return;

    const record: TranslationCacheRecord = {
      key,
      text: translated,
      updatedAt: this.nextTimestamp(),
    };

    const db = await this.openDb();
    if (!db) {
      this.setMemory(record);
      return;
    }

    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(this.storeName, 'readwrite');
        const store = tx.objectStore(this.storeName);

        const putReq = store.put(record);
        putReq.onsuccess = () => {
          const countReq = store.count();
          countReq.onsuccess = () => {
            const excess = countReq.result - this.maxEntries;
            if (excess <= 0) return;

            let deleted = 0;
            const cursorReq = store.index(UPDATED_AT_INDEX).openCursor();
            cursorReq.onsuccess = () => {
              const cursor = cursorReq.result;
              if (!cursor || deleted >= excess) return;
              cursor.delete();
              deleted += 1;
              if (deleted < excess) cursor.continue();
            };
            cursorReq.onerror = () => reject(cursorReq.error ?? new Error('IDB cursor failed'));
          };
          countReq.onerror = () => reject(countReq.error ?? new Error('IDB count failed'));
        };
        putReq.onerror = () => reject(putReq.error ?? new Error('IDB put failed'));

        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error('IDB transaction error'));
        tx.onabort = () => reject(tx.error ?? new Error('IDB transaction aborted'));
      });
    } catch {
      this.setMemory(record);
    }
  }

  async clear(): Promise<void> {
    this.memory.clear();
    const db = await this.openDb();
    if (!db) return;

    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(this.storeName, 'readwrite');
        const req = tx.objectStore(this.storeName).clear();
        req.onerror = () => reject(req.error ?? new Error('IDB clear failed'));
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error('IDB transaction error'));
        tx.onabort = () => reject(tx.error ?? new Error('IDB transaction aborted'));
      });
    } catch {
      // 静默降级
    }
  }

  async size(): Promise<number> {
    const db = await this.openDb();
    if (!db) return this.memory.size;

    try {
      return await new Promise<number>((resolve, reject) => {
        const tx = db.transaction(this.storeName, 'readonly');
        const req = tx.objectStore(this.storeName).count();
        let count = 0;
        req.onsuccess = () => {
          count = req.result;
        };
        req.onerror = () => reject(req.error ?? new Error('IDB count failed'));
        tx.oncomplete = () => resolve(count);
        tx.onerror = () => reject(tx.error ?? new Error('IDB transaction error'));
        tx.onabort = () => reject(tx.error ?? new Error('IDB transaction aborted'));
      });
    } catch {
      return this.memory.size;
    }
  }

  close(): void {
    if (this.db) {
      try {
        this.db.close();
      } catch {
        // ignore
      }
      this.db = null;
    }
    this.dbPromise = null;
  }

  private nextTimestamp(): number {
    const now = this.now();
    this.lastTimestamp = now > this.lastTimestamp ? now : this.lastTimestamp + 1;
    return this.lastTimestamp;
  }

  private resolveFactory(): IDBFactory | null {
    if (this.injectedFactory !== undefined) return this.injectedFactory;
    try {
      const idb = (globalThis as { indexedDB?: IDBFactory }).indexedDB;
      return idb ?? null;
    } catch {
      return null;
    }
  }

  private openDb(): Promise<IDBDatabase | null> {
    if (this.fallbackOnly) return Promise.resolve(null);
    if (this.dbPromise) return this.dbPromise;

    const factory = this.resolveFactory();
    if (!factory) {
      this.fallbackOnly = true;
      return Promise.resolve(null);
    }

    this.dbPromise = new Promise<IDBDatabase | null>((resolve) => {
      let settled = false;
      const finish = (db: IDBDatabase | null) => {
        if (settled) return;
        settled = true;
        if (!db) {
          this.fallbackOnly = true;
          this.dbPromise = null;
        }
        resolve(db);
      };

      try {
        const req = factory.open(this.dbName, DB_SCHEMA_VERSION);
        req.onupgradeneeded = () => {
          try {
            const db = req.result;
            const store = db.objectStoreNames.contains(this.storeName)
              ? req.transaction!.objectStore(this.storeName)
              : db.createObjectStore(this.storeName, { keyPath: 'key' });
            if (!store.indexNames.contains(UPDATED_AT_INDEX)) {
              store.createIndex(UPDATED_AT_INDEX, 'updatedAt', { unique: false });
            }
          } catch {
            // schema 建表异常交给 onerror 降级
          }
        };
        req.onsuccess = () => {
          const db = req.result;
          if (settled) {
            try {
              db.close();
            } catch {
              // ignore
            }
            return;
          }
          db.onversionchange = () => {
            try {
              db.close();
            } catch {
              // ignore
            }
            if (this.db === db) this.db = null;
            this.dbPromise = null;
          };
          this.db = db;
          finish(db);
        };
        req.onerror = () => finish(null);
        req.onblocked = () => finish(null);
      } catch {
        finish(null);
      }
    });

    return this.dbPromise;
  }

  private getMemory(key: string): string | null {
    const existing = this.memory.get(key);
    if (!existing) return null;
    const refreshed: TranslationCacheRecord = {
      key: existing.key,
      text: existing.text,
      updatedAt: this.nextTimestamp(),
    };
    this.memory.delete(key);
    this.memory.set(key, refreshed);
    return refreshed.text;
  }

  private setMemory(record: TranslationCacheRecord): void {
    this.memory.delete(record.key);
    this.memory.set(record.key, record);
    while (this.memory.size > this.maxEntries) {
      const oldest = this.memory.keys().next();
      if (oldest.done) break;
      this.memory.delete(oldest.value);
    }
  }
}

export function createTranslationCache(options?: TranslationCacheOptions): TranslationCache {
  return new TranslationCache(options);
}

/** 懒初始化默认实例：构造不触碰 IndexedDB，首次读写时才打开连接。 */
export const translationCache = new TranslationCache();
