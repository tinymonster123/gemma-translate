import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CACHE_DB_NAME,
  DEFAULT_CACHE_STORE_NAME,
  DEFAULT_MODEL_VERSION,
  makeCacheKey,
  normalizeSegmentText,
  TranslationCache,
  type TranslationCacheRecord,
} from './translation-cache';

/**
 * 轻量内存 Fake IndexedDB，用于在 Node/Vitest 环境中真实覆盖
 * IDB 建库、索引游标 LRU 淘汰、持久化及事务异常路径。
 */
function createFakeIndexedDB(options?: {
  failOpenSync?: Error;
  failOpenAsync?: Error;
  blockOpen?: boolean;
  failTransactionOn?: Set<string>;
  abortTransactionOn?: Set<string>;
}) {
  const databases = new Map<
    string,
    {
      stores: Map<
        string,
        {
          keyPath: string;
          indexes: Set<string>;
          records: Map<string, TranslationCacheRecord>;
        }
      >;
    }
  >();

  const openedDbNames: string[] = [];

  const schedule = (fn: () => void) => {
    queueMicrotask(fn);
  };

  const makeDomStringList = (names: () => Iterable<string>) =>
    ({
      contains: (name: string) => {
        for (const n of names()) if (n === name) return true;
        return false;
      },
    }) as unknown as DOMStringList;

  const factory = {
    open(name: string) {
      openedDbNames.push(name);
      if (options?.failOpenSync) throw options.failOpenSync;

      const openReq: Record<string, any> = {
        result: null,
        error: null,
        transaction: null,
        onupgradeneeded: null,
        onsuccess: null,
        onerror: null,
        onblocked: null,
      };

      schedule(() => {
        if (options?.blockOpen) {
          openReq.onblocked?.();
          return;
        }
        if (options?.failOpenAsync) {
          openReq.error = options.failOpenAsync;
          openReq.onerror?.();
          return;
        }

        let dbState = databases.get(name);
        const isNew = !dbState;
        if (!dbState) {
          dbState = { stores: new Map() };
          databases.set(name, dbState);
        }

        const makeStoreApi = (
          storeName: string,
          pendingOps: { count: number; maybeComplete: () => void },
          txObj: Record<string, any>,
        ) => {
          const storeState = dbState!.stores.get(storeName);
          if (!storeState) throw new Error(`Missing store ${storeName}`);

          const runOp = (
            opName: string,
            exec: () => unknown,
            onResult?: (req: Record<string, any>, value: unknown) => void,
          ) => {
            const req: Record<string, any> = {
              result: undefined,
              error: null,
              onsuccess: null,
              onerror: null,
            };
            pendingOps.count += 1;
            schedule(() => {
              if (options?.abortTransactionOn?.has(opName)) {
                txObj.error = new Error(`Aborted on ${opName}`);
                txObj.onabort?.();
                return;
              }
              try {
                const value = exec();
                req.result = value;
                if (onResult) onResult(req, value);
                else req.onsuccess?.();
              } catch (err) {
                req.error = err;
                req.onerror?.();
                txObj.error = err;
                txObj.onerror?.();
                return;
              }
              pendingOps.count -= 1;
              pendingOps.maybeComplete();
            });
            return req;
          };

          const api: Record<string, any> = {
            indexNames: makeDomStringList(() => storeState.indexes),
            createIndex(indexName: string) {
              storeState.indexes.add(indexName);
              return {};
            },
            get(key: string) {
              return runOp('get', () => {
                const rec = storeState.records.get(key);
                return rec ? { ...rec } : undefined;
              });
            },
            put(record: TranslationCacheRecord) {
              return runOp('put', () => {
                storeState.records.set(record.key, { ...record });
                return record.key;
              });
            },
            count() {
              return runOp('count', () => storeState.records.size);
            },
            clear() {
              return runOp('clear', () => {
                storeState.records.clear();
              });
            },
            index(indexName: string) {
              if (!storeState.indexes.has(indexName)) {
                throw new Error(`Missing index ${indexName}`);
              }
              return {
                openCursor() {
                  const req: Record<string, any> = {
                    result: null,
                    error: null,
                    onsuccess: null,
                    onerror: null,
                  };
                  const orderedKeys = [...storeState.records.values()]
                    .sort((a, b) => a.updatedAt - b.updatedAt)
                    .map((r) => r.key);
                  let idx = 0;

                  const emitNext = () => {
                    pendingOps.count += 1;
                    schedule(() => {
                      if (idx >= orderedKeys.length) {
                        req.result = null;
                        req.onsuccess?.();
                        pendingOps.count -= 1;
                        pendingOps.maybeComplete();
                        return;
                      }
                      const currentKey = orderedKeys[idx]!;
                      const currentVal = storeState.records.get(currentKey);
                      idx += 1;
                      if (!currentVal) {
                        pendingOps.count -= 1;
                        emitNext();
                        return;
                      }
                      req.result = {
                        primaryKey: currentKey,
                        key: currentVal.updatedAt,
                        value: { ...currentVal },
                        delete() {
                          storeState.records.delete(currentKey);
                        },
                        continue() {
                          emitNext();
                        },
                      };
                      req.onsuccess?.();
                      pendingOps.count -= 1;
                      pendingOps.maybeComplete();
                    });
                  };

                  emitNext();
                  return req;
                },
              };
            },
          };

          return api;
        };

        const dbApi: Record<string, any> = {
          objectStoreNames: makeDomStringList(() => dbState!.stores.keys()),
          onversionchange: null,
          createObjectStore(storeName: string, params?: { keyPath?: string }) {
            const storeState = {
              keyPath: params?.keyPath ?? 'key',
              indexes: new Set<string>(),
              records: new Map<string, TranslationCacheRecord>(),
            };
            dbState!.stores.set(storeName, storeState);
            return {
              indexNames: makeDomStringList(() => storeState.indexes),
              createIndex(indexName: string) {
                storeState.indexes.add(indexName);
                return {};
              },
            };
          },
          transaction(_storeName: string, mode: string) {
            if (options?.failTransactionOn?.has(mode) || options?.failTransactionOn?.has('*')) {
              throw new Error(`Transaction failed (${mode})`);
            }
            const txObj: Record<string, any> = {
              error: null,
              oncomplete: null,
              onerror: null,
              onabort: null,
            };
            let completed = false;
            const pendingOps = {
              count: 0,
              maybeComplete: () => {
                if (completed || pendingOps.count > 0) return;
                completed = true;
                schedule(() => {
                  txObj.oncomplete?.();
                });
              },
            };
            txObj.objectStore = (s: string) => makeStoreApi(s, pendingOps, txObj);
            return txObj;
          },
          close() {},
        };

        openReq.result = dbApi;
        if (isNew && openReq.onupgradeneeded) {
          openReq.transaction = {
            objectStore: (s: string) => makeStoreApi(s, { count: 0, maybeComplete: () => {} }, {}),
          };
          openReq.onupgradeneeded();
        }
        openReq.onsuccess?.();
      });

      return openReq;
    },
  } as unknown as IDBFactory;

  return { factory, databases, openedDbNames };
}

describe('normalizeSegmentText & makeCacheKey', () => {
  it('规范化首尾空白与内部多空白', () => {
    expect(normalizeSegmentText('  Home  ')).toBe('Home');
    expect(normalizeSegmentText('Sign\n\t  In   Now')).toBe('Sign In Now');
    expect(normalizeSegmentText('   \n\t  ')).toBe('');
  });

  it('缓存键包含模型版本、目标语言和规范化原文', () => {
    const key = makeCacheKey(DEFAULT_MODEL_VERSION, ' zh-CN ', '  Archive\n ');
    expect(key).toBe(`${DEFAULT_MODEL_VERSION}\0zh-CN\0Archive`);
    expect(makeCacheKey(DEFAULT_MODEL_VERSION, 'zh-CN', '   ')).toBe('');
    expect(makeCacheKey(DEFAULT_MODEL_VERSION, '   ', 'Home')).toBe('');
  });
});

describe('TranslationCache (memory fallback)', () => {
  it('命中/未命中与空白输入忽略', async () => {
    const cache = new TranslationCache(); // Node 环境无 indexedDB，自动走内存 Map
    expect(await cache.get('zh-CN', 'Home')).toBeNull();
    expect(await cache.size()).toBe(0);

    await cache.set('zh-CN', 'Home', '首页');
    expect(await cache.get('zh-CN', 'Home')).toBe('首页');
    expect(await cache.size()).toBe(1);

    // 空原文或空译文不写入
    await cache.set('zh-CN', '   ', '忽略');
    await cache.set('zh-CN', 'Archive', '   ');
    expect(await cache.get('zh-CN', 'Archive')).toBeNull();
    expect(await cache.size()).toBe(1);
  });

  it('空白规范化后命中同一译文', async () => {
    const cache = new TranslationCache({ indexedDB: null });
    await cache.set('zh-CN', '  Read   more\n\there  ', '在此阅读更多');

    expect(await cache.get('zh-CN', 'Read more here')).toBe('在此阅读更多');
    expect(await cache.get('zh-CN', '\tRead   more here\n')).toBe('在此阅读更多');
  });

  it('目标语言严格隔离', async () => {
    const cache = new TranslationCache({ indexedDB: null });
    await cache.set('zh-CN', 'Archive', '归档');
    await cache.set('ja', 'Archive', 'アーカイブ');

    expect(await cache.get('zh-CN', 'Archive')).toBe('归档');
    expect(await cache.get('ja', 'Archive')).toBe('アーカイブ');
    expect(await cache.get('fr', 'Archive')).toBeNull();
  });

  it('模型版本隔离：升级模型版本自动失效旧缓存', async () => {
    const cacheV1 = new TranslationCache({
      indexedDB: null,
      modelVersion: 'gemma-4-e2b-v1',
    });
    const cacheV2 = new TranslationCache({
      indexedDB: null,
      modelVersion: 'gemma-4-e2b-v2',
    });

    await cacheV1.set('zh-CN', 'Home', '首页-v1');
    expect(await cacheV1.get('zh-CN', 'Home')).toBe('首页-v1');
    expect(await cacheV2.get('zh-CN', 'Home')).toBeNull();
    expect(makeCacheKey('gemma-4-e2b-v1', 'zh-CN', 'Home')).not.toBe(
      makeCacheKey('gemma-4-e2b-v2', 'zh-CN', 'Home'),
    );
  });

  it('超出 maxEntries 时按 LRU 淘汰最久未使用的条目', async () => {
    let t = 1000;
    const cache = new TranslationCache({
      indexedDB: null,
      maxEntries: 3,
      now: () => t, // 固定时钟也应依赖单调递增/访问顺序正确淘汰
    });

    await cache.set('zh-CN', 'A', '甲');
    await cache.set('zh-CN', 'B', '乙');
    await cache.set('zh-CN', 'C', '丙');
    expect(await cache.size()).toBe(3);

    // 命中 A 刷新其活跃度，此时最久未使用的是 B
    expect(await cache.get('zh-CN', 'A')).toBe('甲');

    // 写入 D，应淘汰 B，保留 A、C、D
    t += 10;
    await cache.set('zh-CN', 'D', '丁');
    expect(await cache.size()).toBe(3);
    expect(await cache.get('zh-CN', 'B')).toBeNull();
    expect(await cache.get('zh-CN', 'A')).toBe('甲');
    expect(await cache.get('zh-CN', 'C')).toBe('丙');
    expect(await cache.get('zh-CN', 'D')).toBe('丁');

    // 覆盖已有键 A 不触发多余淘汰
    await cache.set('zh-CN', 'A', '甲2');
    expect(await cache.size()).toBe(3);
    expect(await cache.get('zh-CN', 'A')).toBe('甲2');
    expect(await cache.get('zh-CN', 'C')).toBe('丙');
    expect(await cache.get('zh-CN', 'D')).toBe('丁');
  });

  it('getMany 批量命中、去重空白变体并刷新 LRU', async () => {
    const cache = new TranslationCache({ indexedDB: null, maxEntries: 3 });
    await cache.set('zh-CN', 'Home', '首页');
    await cache.set('zh-CN', 'Archive', '归档');
    await cache.set('zh-CN', 'About', '关于');

    // getMany 命中 Home，使其活跃度高于 Archive
    const hits = await cache.getMany('zh-CN', ['Home', '  Home  ', 'Missing', '   ', 'About']);
    expect(hits.size).toBe(3);
    expect(hits.get('Home')).toBe('首页');
    expect(hits.get('  Home  ')).toBe('首页');
    expect(hits.get('About')).toBe('关于');
    expect(hits.has('Missing')).toBe(false);

    // 再写入 Contact，应淘汰最久未碰过的 Archive
    await cache.set('zh-CN', 'Contact', '联系');
    expect(await cache.get('zh-CN', 'Archive')).toBeNull();
    expect(await cache.get('zh-CN', 'Home')).toBe('首页');
    expect(await cache.get('zh-CN', 'About')).toBe('关于');
    expect(await cache.get('zh-CN', 'Contact')).toBe('联系');
  });

  it('clear 清空所有条目，maxEntries=0 不存储', async () => {
    const cache = new TranslationCache({ indexedDB: null });
    await cache.set('zh-CN', 'Home', '首页');
    await cache.clear();
    expect(await cache.size()).toBe(0);
    expect(await cache.get('zh-CN', 'Home')).toBeNull();

    const disabled = new TranslationCache({ indexedDB: null, maxEntries: 0 });
    await disabled.set('zh-CN', 'Home', '首页');
    expect(await disabled.size()).toBe(0);
    expect(await disabled.get('zh-CN', 'Home')).toBeNull();
  });
});

describe('TranslationCache (IndexedDB backend)', () => {
  it('按约定库名与 store 持久化，跨实例共享并按 modelVersion 自动隔离', async () => {
    const fake = createFakeIndexedDB();
    const cacheA = new TranslationCache({
      indexedDB: fake.factory,
      modelVersion: 'gemma-4-e2b-v1',
    });

    await cacheA.set('zh-CN', 'Home', '首页');
    await cacheA.set('zh-CN', 'Archive', '归档');

    expect(fake.openedDbNames).toContain(DEFAULT_CACHE_DB_NAME);
    const store = fake.databases.get(DEFAULT_CACHE_DB_NAME)?.stores.get(DEFAULT_CACHE_STORE_NAME);
    expect(store).toBeDefined();
    expect(store!.records.size).toBe(2);
    const firstRecord = [...store!.records.values()][0]!;
    expect(typeof firstRecord.key).toBe('string');
    expect(typeof firstRecord.text).toBe('string');
    expect(typeof firstRecord.updatedAt).toBe('number');

    // 同版本新实例可读取持久化记录
    const cacheB = new TranslationCache({
      indexedDB: fake.factory,
      modelVersion: 'gemma-4-e2b-v1',
    });
    expect(await cacheB.get('zh-CN', '  Home ')).toBe('首页');
    expect(await cacheB.size()).toBe(2);

    // 升级模型版本后自动失效旧译文
    const cacheV2 = new TranslationCache({
      indexedDB: fake.factory,
      modelVersion: 'gemma-4-e2b-v2',
    });
    expect(await cacheV2.get('zh-CN', 'Home')).toBeNull();
    await cacheV2.set('zh-CN', 'Home', '主页-v2');
    expect(await cacheV2.get('zh-CN', 'Home')).toBe('主页-v2');
    expect(await cacheB.get('zh-CN', 'Home')).toBe('首页');
  });

  it('IndexedDB 下通过 updatedAt 索引执行 LRU 淘汰与批量读取', async () => {
    const fake = createFakeIndexedDB();
    let clock = 5000;
    const cache = new TranslationCache({
      indexedDB: fake.factory,
      maxEntries: 3,
      now: () => clock,
    });

    await cache.set('zh-CN', 'One', '一');
    await cache.set('zh-CN', 'Two', '二');
    await cache.set('zh-CN', 'Three', '三');

    // 通过 getMany 刷新 One 的 updatedAt（Two 成为最旧条目）
    clock += 100;
    const hits = await cache.getMany('zh-CN', ['  One  ', 'Four']);
    expect(hits.get('  One  ')).toBe('一');
    expect(hits.has('Four')).toBe(false);

    // 写入 Four 触发游标淘汰 Two
    clock += 100;
    await cache.set('zh-CN', 'Four', '四');

    expect(await cache.size()).toBe(3);
    expect(await cache.get('zh-CN', 'Two')).toBeNull();
    expect(await cache.get('zh-CN', 'One')).toBe('一');
    expect(await cache.get('zh-CN', 'Three')).toBe('三');
    expect(await cache.get('zh-CN', 'Four')).toBe('四');

    await cache.clear();
    expect(await cache.size()).toBe(0);
    cache.close();
  });
});

describe('TranslationCache error resilience', () => {
  it('globalThis.indexedDB getter 抛 SecurityError 时静默降级为内存缓存', async () => {
    const originalDesc = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
    Object.defineProperty(globalThis, 'indexedDB', {
      configurable: true,
      get() {
        throw new Error('SecurityError: blocked by CSP');
      },
    });
    try {
      const cache = new TranslationCache();
      await expect(cache.set('zh-CN', 'Home', '首页')).resolves.toBeUndefined();
      await expect(cache.get('zh-CN', 'Home')).resolves.toBe('首页');
      await expect(cache.size()).resolves.toBe(1);
    } finally {
      if (originalDesc) Object.defineProperty(globalThis, 'indexedDB', originalDesc);
      else delete (globalThis as { indexedDB?: unknown }).indexedDB;
    }
  });

  it('indexedDB.open 同步抛错 / 异步 onerror / onblocked 均静默降级不抛异常', async () => {
    const cases = [
      createFakeIndexedDB({ failOpenSync: new Error('InvalidStateError') }),
      createFakeIndexedDB({ failOpenAsync: new Error('PermissionDenied') }),
      createFakeIndexedDB({ blockOpen: true }),
    ];

    for (const fake of cases) {
      const cache = new TranslationCache({ indexedDB: fake.factory });
      await expect(cache.set('zh-CN', 'Home', '首页')).resolves.toBeUndefined();
      await expect(cache.get('zh-CN', 'Home')).resolves.toBe('首页');
      const batch = await cache.getMany('zh-CN', ['Home', 'Other']);
      expect(batch.get('Home')).toBe('首页');
      expect(batch.has('Other')).toBe(false);
    }
  });

  it('运行时 transaction 抛错或事务 abort（如 QuotaExceededError）绝不抛异常', async () => {
    const throwingTx = createFakeIndexedDB({ failTransactionOn: new Set(['*']) });
    const cacheA = new TranslationCache({ indexedDB: throwingTx.factory });
    await expect(cacheA.set('zh-CN', 'Home', '首页')).resolves.toBeUndefined();
    await expect(cacheA.get('zh-CN', 'Home')).resolves.toBe('首页');
    await expect(cacheA.getMany('zh-CN', ['Home'])).resolves.toEqual(new Map([['Home', '首页']]));
    await expect(cacheA.size()).resolves.toBe(1);
    await expect(cacheA.clear()).resolves.toBeUndefined();
    await expect(cacheA.size()).resolves.toBe(0);

    const abortingTx = createFakeIndexedDB({
      abortTransactionOn: new Set(['put', 'get', 'count', 'clear']),
    });
    const cacheB = new TranslationCache({ indexedDB: abortingTx.factory });
    await expect(cacheB.set('zh-CN', 'Home', '首页')).resolves.toBeUndefined();
    await expect(cacheB.get('zh-CN', 'Home')).resolves.toBe('首页');
    await expect(cacheB.getMany('zh-CN', ['Home', 'Miss'])).resolves.toEqual(
      new Map([['Home', '首页']]),
    );
    await expect(cacheB.size()).resolves.toBe(1);
    await expect(cacheB.clear()).resolves.toBeUndefined();
  });
});
