import { browser } from 'wxt/browser';
import {
  bench,
  benchParallel,
  deviceInfo,
  disposeEngine,
  isReady,
  load,
  MODEL_ID,
  setModelHost,
  translate,
  translateBatch,
  warmup,
} from '../../src/engine/runtime';
import { type EngineEvent, isEngineRequest } from '../../src/shared/protocol';

const IDLE_DISPOSE_MS = 10 * 60 * 1000;

let state: 'cold' | 'loading' | 'ready' | 'error' = 'cold';
let lastError: string | null = null;
/** 所有已注册接收引擎状态广播的标签页；避免多标签互相覆盖。 */
const subscriberTabs = new Set<number>();

/** 串行化 GPU 推理队列：避免多标签或快速停止/继续并发读写同一份 prefix KV cache。 */
let inferenceTail: Promise<unknown> = Promise.resolve();
let inFlightInference = 0;
let idleTimer: ReturnType<typeof setTimeout> | null = null;

/** 按 taskKey 追踪可中断的推理任务，支持按 reqId 或 tabId 批量取消。 */
const activeControllers = new Map<
  string,
  { controller: AbortController; reqId: string; tabId: number | null }
>();

function clearIdleTimer(): void {
  if (idleTimer != null) {
    clearTimeout(idleTimer);
    idleTimer = null;
  }
}

function touchIdleTimer(): void {
  clearIdleTimer();
  if (inFlightInference > 0 || !isReady()) return;
  idleTimer = setTimeout(() => {
    if (inFlightInference > 0) return;
    void disposeEngine().then(() => {
      state = 'cold';
      ensurePromise = null;
      fileProgress.clear();
    });
  }, IDLE_DISPOSE_MS);
}

function enqueueInference<T>(fn: () => Promise<T>): Promise<T> {
  clearIdleTimer();
  inFlightInference += 1;
  const task = inferenceTail.then(fn, fn);
  inferenceTail = task.then(
    () => undefined,
    () => undefined,
  );
  return task.finally(() => {
    inFlightInference -= 1;
    touchIdleTimer();
  });
}

function abortByReqId(reqId?: string): void {
  for (const entry of activeControllers.values()) {
    if (!reqId || entry.reqId === reqId) entry.controller.abort();
  }
}

function abortByTabId(tabId: number): void {
  subscriberTabs.delete(tabId);
  for (const entry of activeControllers.values()) {
    if (entry.tabId === tabId) entry.controller.abort();
  }
}

function broadcast(msg: EngineEvent, tabId?: number | null): void {
  try {
    if (tabId != null) {
      void browser.runtime
        .sendMessage({ to: 'bg', type: 'engine:relay', tabId, event: msg })
        .catch(() => {});
      return;
    }
    if (subscriberTabs.size > 0) {
      const tabIds = [...subscriberTabs];
      void browser.runtime
        .sendMessage({ to: 'bg', type: 'engine:relay', tabIds, event: msg })
        .then((res: any) => {
          const dead: number[] = res?.data?.deadTabs ?? [];
          for (const id of dead) subscriberTabs.delete(id);
        })
        .catch(() => {});
    } else {
      void browser.runtime.sendMessage(msg).catch(() => {});
    }
  } catch {
    /* 扩展正在卸载 */
  }
}

// 进度聚合：库按文件回调，这里给用户一个「整体下了多少」。
const fileProgress = new Map<string, { loaded: number; total: number }>();

function snapshotProgress(): { loaded: number; total: number | null } {
  let loaded = 0;
  let total = 0;
  let complete = true;
  for (const v of fileProgress.values()) {
    loaded += v.loaded ?? 0;
    if (v.total) total += v.total;
    else complete = false;
  }
  return { loaded, total: complete ? total : null };
}

let ensurePromise: Promise<{ cached: boolean; ms: number }> | null = null;

function ensureLoaded(): Promise<{ cached: boolean; ms: number }> {
  if (isReady()) return Promise.resolve({ cached: true, ms: 0 });
  if (ensurePromise) return ensurePromise;

  clearIdleTimer();
  state = 'loading';
  broadcast({ from: 'engine', type: 'status', state: 'loading', model: MODEL_ID, file: null });

  ensurePromise = load((p) => {
    if (p.status !== 'progress' || !p.file) return;
    fileProgress.set(p.file, { loaded: p.loaded ?? 0, total: p.total ?? 0 });
    const agg = snapshotProgress();
    broadcast({
      from: 'engine',
      type: 'status',
      state: 'loading',
      model: MODEL_ID,
      file: p.file,
      loaded: agg.loaded,
      total: agg.total,
      percent: agg.total ? Math.min(100, (agg.loaded / agg.total) * 100) : null,
    });
  })
    .then((r) => {
      state = 'ready';
      lastError = null;
      touchIdleTimer();
      broadcast({
        from: 'engine',
        type: 'status',
        state: 'ready',
        model: MODEL_ID,
        ms: r.ms,
        cached: r.cached,
        loaded: snapshotProgress().loaded,
      });
      return r;
    })
    .catch((e) => {
      state = 'error';
      lastError = String((e as Error)?.message ?? e).slice(0, 400);
      ensurePromise = null; // 允许下次重试
      broadcast({
        from: 'engine',
        type: 'status',
        state: 'error',
        model: MODEL_ID,
        message: lastError,
      });
      throw e;
    });

  return ensurePromise;
}

browser.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!isEngineRequest(msg)) return;
  const senderTabId = sender.tab?.id ?? null;
  if (senderTabId != null) subscriberTabs.add(senderTabId);

  // Chrome 的 onMessage 不支持 return Promise；异步回复必须 sendResponse + return true。
  (async () => {
    try {
      switch (msg.type) {
        case 'ping':
          sendResponse({
            ok: state !== 'error',
            state,
            ready: isReady(),
            model: MODEL_ID,
            error: lastError,
            device: isReady() ? deviceInfo() : null,
          });
          return;

        case 'config':
          setModelHost(msg.modelHost);
          if (msg.relayTabId != null) subscriberTabs.add(msg.relayTabId);
          sendResponse({
            ok: true,
            modelHost: msg.modelHost ?? null,
            relayTabId: msg.relayTabId ?? null,
          });
          return;

        case 'abort':
          abortByReqId(msg.reqId);
          sendResponse({ ok: true });
          return;

        case 'tab-closed':
          abortByTabId(msg.tabId);
          sendResponse({ ok: true });
          return;

        case 'ensure': {
          const r = await ensureLoaded();
          sendResponse({ ok: true, model: MODEL_ID, ...r });
          return;
        }

        case 'warmup': {
          const { target, usePrefix } = msg;
          await ensureLoaded();
          const r = await enqueueInference(() => warmup({ target, usePrefix }));
          sendResponse({ ok: true, ...r });
          return;
        }

        case 'translate': {
          const { reqId, seq, text, target, usePrefix } = msg;
          const controller = new AbortController();
          const key = `${reqId}:${seq}`;
          activeControllers.set(key, { controller, reqId, tabId: senderTabId });
          try {
            await ensureLoaded();
            if (controller.signal.aborted) {
              sendResponse({
                ok: true,
                aborted: true,
                text: '',
                chunks: 0,
                ms: 0,
                stats: null,
                prefix: false,
                deltaCount: 0,
                firstDeltaMs: null,
              });
              return;
            }
            const r = await enqueueInference(() =>
              translate({
                text,
                target,
                usePrefix,
                signal: controller.signal,
                onDelta: (delta) =>
                  broadcast({ from: 'engine', type: 'chunk', reqId, seq, delta }, senderTabId),
              }),
            );
            sendResponse({
              ok: true,
              aborted: controller.signal.aborted,
              text: r.text,
              chunks: r.chunks,
              ms: r.ms,
              stats: r.stats,
              prefix: r.prefix,
              deltaCount: r.deltaCount,
              firstDeltaMs: r.firstDeltaMs,
            });
          } finally {
            activeControllers.delete(key);
          }
          return;
        }

        case 'translate-batch': {
          const { reqId, items, target, usePrefix } = msg;
          const controller = new AbortController();
          const key = `${reqId}:batch:${items[0]?.seq ?? 0}`;
          activeControllers.set(key, { controller, reqId, tabId: senderTabId });
          try {
            await ensureLoaded();
            if (controller.signal.aborted) {
              sendResponse({ ok: true, aborted: true, results: [] });
              return;
            }
            const results = await enqueueInference(() =>
              translateBatch({
                items,
                target,
                usePrefix,
                signal: controller.signal,
                onSlotDelta: (seq, delta) =>
                  broadcast({ from: 'engine', type: 'chunk', reqId, seq, delta }, senderTabId),
                onSlotDone: (info) =>
                  broadcast({ from: 'engine', type: 'slot-done', reqId, ...info }, senderTabId),
              }),
            );
            sendResponse({
              ok: true,
              aborted: controller.signal.aborted,
              results,
            });
          } finally {
            activeControllers.delete(key);
          }
          return;
        }

        case 'bench': {
          const { text, target, maxNewTokens, repeats, variants } = msg;
          await ensureLoaded();
          const runs = await enqueueInference(() =>
            bench({ text, target, maxNewTokens, repeats, variants }),
          );
          sendResponse({ ok: true, runs });
          return;
        }

        case 'bench-parallel': {
          const { text, target, maxNewTokens, repeats, parallel, options } = msg;
          await ensureLoaded();
          const runs = await enqueueInference(() =>
            benchParallel({
              text,
              target,
              maxNewTokens,
              repeats,
              parallel,
              options,
            }),
          );
          sendResponse({ ok: true, runs });
          return;
        }
      }
    } catch (e) {
      sendResponse({ ok: false, error: String((e as Error)?.message ?? e).slice(0, 400) });
    }
  })();

  return true;
});

// 握手信号：SW 靠它（或靠 ping）判断脚本已经挂上监听，不靠 sleep。
broadcast({ from: 'engine', type: 'boot', model: MODEL_ID, state });
