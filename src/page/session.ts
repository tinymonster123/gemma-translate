import { baseLangCode, defaultTarget, pageLanguage } from '../shared/language';
import {
  type EngineEnsureResult,
  type EngineEvent,
  type EngineRequest,
  type PageProbeResult,
  type SessionState,
  type TargetLanguage,
  targetByCode,
} from '../shared/protocol';
import { getSettings, isModelCached, markModelCached } from '../shared/settings';
import { type Block, collectBlocks, shouldInsertInside, themeOf } from './blocks';
import { FloatView } from './float';
import { pickNextBatch } from './scheduler';
import { type TranslationCache, translationCache } from './translation-cache';

export interface SessionDeps {
  doc: Document;
  /** 让 background 确保 offscreen 存在并把配置转发进去；不等待模型加载 */
  ensureEngine: () => Promise<EngineEnsureResult>;
  /** 页面直接和 offscreen 说话（ensure / translate） */
  sendEngine: (msg: EngineRequest) => Promise<any>;
  /** 浮标点击：打开悬浮面板（面板和会话在同一个上下文） */
  onFloatClick: () => void;
  /** 可选覆盖段级译文缓存（默认使用 IndexedDB + 内存降级单例） */
  cache?: TranslationCache;
}

const IDLE: SessionState = { phase: 'idle', done: 0, total: 0 };

export class PageTranslationSession {
  private state: SessionState = { ...IDLE };
  private pending = new Map<
    number,
    { el: HTMLElement; buf: string; text: string; done?: boolean }
  >();
  private seq = 0;
  private doneCount = 0;
  private totalCount = 0;
  private useTranslationCache = true;
  private cancelled = false;
  private reqId = `gt-${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36)}`;
  private target: TargetLanguage | null = null;
  private float: FloatView | null = null;
  private floatHidden = false;
  private listeners = new Set<(state: SessionState) => void>();
  private preloadInFlight: Promise<void> | null = null;

  constructor(private deps: SessionDeps) {}

  getState(): SessionState {
    return { ...this.state };
  }

  /** 面板直接订阅会话状态；不需要跨上下文消息。 */
  subscribe(listener: (state: SessionState) => void): () => void {
    this.listeners.add(listener);
    listener(this.getState());
    return () => {
      this.listeners.delete(listener);
    };
  }

  /**
   * 面板打开时后台预热。
   *
   * 只有成功加载过模型（modelCached）才做，避免第一次打开面板就无提示下 3GB。
   * 预热包含模型加载 + 一次 1-token 推理，把模型加载和首段 session/着色器
   * 初始化都移出「点击翻译」这条路径。
   */
  preload(): Promise<void> | null {
    if (this.preloadInFlight) return this.preloadInFlight;
    if (this.state.phase !== 'idle') return null;

    let p: Promise<void>;
    p = this.doPreload().finally(() => {
      if (this.preloadInFlight === p) this.preloadInFlight = null;
    });
    this.preloadInFlight = p;
    return p;
  }

  private async doPreload(): Promise<void> {
    try {
      if (!(await isModelCached())) return;

      const ready = await this.deps
        .sendEngine({ to: 'engine', type: 'ping' })
        .then((r) => !!r?.ready)
        .catch(() => false);
      if (ready) return;

      this.setState({ ...this.state, preloading: true });

      const ens = await this.deps.ensureEngine().catch((e) => ({
        ok: false,
        error: String(e),
      }));
      if (!ens?.ok) return;

      const loaded = await this.deps
        .sendEngine({ to: 'engine', type: 'ensure' })
        .catch((e) => ({ ok: false, error: String((e as Error)?.message ?? e) }));
      if (!loaded?.ok) return;

      await markModelCached().catch(() => {});

      const settings = await getSettings().catch(() => null);
      const target = targetByCode(settings?.targetLanguage ?? 'zh-CN');
      await this.deps
        .sendEngine({
          to: 'engine',
          type: 'warmup',
          target: target.prompt,
          usePrefix: settings?.prefixCache !== false,
        })
        .catch(() => {});
    } catch (e) {
      console.warn('[gemma-translate] 预热失败:', e);
    } finally {
      if (this.state.preloading) this.setState({ ...this.state, preloading: false });
    }
  }

  /** 面板打开时隐藏浮标，关闭后恢复。 */
  setFloatHidden(hidden: boolean): void {
    this.floatHidden = hidden;
    this.float?.setHidden(hidden);
  }

  /** 只读探测：popup 打开时用，不会插节点、不会开跑。 */
  probe(): PageProbeResult {
    const language = pageLanguage(this.deps.doc);
    const target = defaultTarget(language);
    const blocks = collectBlocks(this.deps.doc, baseLangCode(target.code));
    return {
      url: location.href,
      title: this.deps.doc.title,
      language,
      blockCount: blocks.length,
      session: this.getState(),
    };
  }

  async start(target: TargetLanguage): Promise<SessionState> {
    if (this.state.phase === 'loading' || this.state.phase === 'translating') {
      return this.getState();
    }

    this.target = target;
    this.cancelled = false;
    this.pending.clear();
    this.ensureFloat();
    this.setState({
      phase: 'loading',
      done: 0,
      total: 0,
      target,
      enginePercent: null,
      message: undefined,
    });
    this.float?.set('准备引擎…', true);

    // 先探测页面段落并查询段级缓存：若整页全部命中缓存，无需唤醒 offscreen/GPU。
    const blocks = collectBlocks(this.deps.doc, baseLangCode(target.code));
    this.doneCount = 0;
    this.totalCount = blocks.length;

    if (!blocks.length) {
      this.setState({ phase: 'done', done: 0, total: 0, target, message: '没有可翻的段落' });
      this.float?.set('没有可翻的段落');
      return this.getState();
    }

    const settings = await getSettings().catch(() => null);
    const usePrefix = settings?.prefixCache !== false;
    const useBatch = settings?.batchMode !== false;
    const useCache = settings?.translationCache !== false;
    this.useTranslationCache = useCache;
    const cache = this.deps.cache ?? translationCache;

    const uncachedBlocks: Block[] = [];
    if (useCache) {
      const hits = await cache
        .getMany(
          target.code,
          blocks.map((b) => b.text),
        )
        .catch(() => new Map<string, string>());
      for (const block of blocks) {
        const cached = hits.get(block.text);
        if (cached) {
          const holder = this.mountHolder(block);
          holder.textContent = cached;
          holder.title = '缓存命中 · 0ms';
          holder.dataset.gtCached = '1';
          holder.dataset.gtState = 'done';
          this.doneCount += 1;
        } else {
          uncachedBlocks.push(block);
        }
      }
    } else {
      uncachedBlocks.push(...blocks);
    }

    if (!uncachedBlocks.length) {
      this.setState({
        phase: 'done',
        done: blocks.length,
        total: blocks.length,
        target,
        enginePercent: null,
      });
      this.float?.set('已翻译 · 点此还原');
      return this.getState();
    }

    // 面板打开时可能已经在后台预热；等它结束，避免 warmup 和第一段推理并发。
    if (this.preloadInFlight) await this.preloadInFlight;
    if (this.cancelled) return this.stop();

    // 1) background 确保 offscreen 存在，并把 modelHost 转发进去
    const ens = await this.deps.ensureEngine().catch((e) => ({ ok: false, error: String(e) }));
    if (!ens?.ok) return this.fail(ens?.error ?? '引擎不可用');
    if (this.cancelled) return this.stop();

    // 2) 页面直接请求 offscreen 加载模型（长任务，不占 SW 的生命周期）
    this.float?.set('加载模型…', true);
    const loaded = (await this.deps.sendEngine({ to: 'engine', type: 'ensure' }).catch((e) => ({
      ok: false,
      error: String((e as Error)?.message ?? e),
    }))) as EngineEnsureResult;
    if (!loaded?.ok) return this.fail(loaded?.error ?? '模型加载失败');
    void markModelCached().catch(() => {});
    if (this.cancelled) return this.stop();

    // 3) 视口优先 + 张量级 batch=N 翻译未命中缓存的段落；batchMode 关闭时退回逐段串行。
    this.setState({
      phase: 'translating',
      done: this.doneCount,
      total: blocks.length,
      target,
      enginePercent: null,
    });
    this.float?.set(`${this.doneCount}/${blocks.length}`, true);

    if (!useBatch) {
      for (let i = 0; i < uncachedBlocks.length; i++) {
        if (this.cancelled) return this.stop();
        const ok = await this.translateSingleBlock(uncachedBlocks[i]!, target, usePrefix);
        if (!ok) return this.stop();
      }
    } else {
      const queue = uncachedBlocks.map((block, id) => ({ id, block, text: block.text }));
      const visibleIds = new Set<number>();
      const win = this.deps.doc.defaultView;
      const viewH = win?.innerHeight ?? 900;
      const margin = 120;
      for (const entry of queue) {
        const rect = entry.block.el.getBoundingClientRect();
        if (rect.bottom >= -margin && rect.top <= viewH + margin) {
          visibleIds.add(entry.id);
        }
      }

      const idByEl = new Map<Element, number>(queue.map((entry) => [entry.block.el, entry.id]));
      let io: IntersectionObserver | null = null;
      if (typeof IntersectionObserver !== 'undefined') {
        io = new IntersectionObserver(
          (entries) => {
            for (const e of entries) {
              const id = idByEl.get(e.target);
              if (id == null) continue;
              if (e.isIntersecting) visibleIds.add(id);
              else visibleIds.delete(id);
            }
          },
          { rootMargin: `${margin}px 0px` },
        );
        for (const entry of queue) io.observe(entry.block.el);
      }

      try {
        while (queue.length > 0) {
          if (this.cancelled) return this.stop();
          const picked = pickNextBatch(queue, visibleIds);
          if (!picked?.items.length) break;

          const pickedIds = new Set(picked.items.map((x) => x.id));
          for (let i = queue.length - 1; i >= 0; i--) {
            if (pickedIds.has(queue[i]!.id)) {
              const removed = queue.splice(i, 1)[0]!;
              io?.unobserve(removed.block.el);
              visibleIds.delete(removed.id);
            }
          }

          if (picked.items.length === 1) {
            const ok = await this.translateSingleBlock(picked.items[0]!.block, target, usePrefix);
            if (!ok) return this.stop();
          } else {
            const ok = await this.translateBlockBatch(
              picked.items.map((x) => x.block),
              target,
              usePrefix,
            );
            if (!ok) return this.stop();
          }
        }
      } finally {
        io?.disconnect();
      }
    }

    this.setState({ phase: 'done', done: blocks.length, total: blocks.length, target });
    this.float?.set('已翻译 · 点此还原');
    return this.getState();
  }

  private async translateSingleBlock(
    block: Block,
    target: TargetLanguage,
    usePrefix: boolean,
  ): Promise<boolean> {
    const holder = this.mountHolder(block);
    const seq = ++this.seq;
    this.pending.set(seq, { el: holder, buf: '', text: block.text });
    this.float?.set(`${this.doneCount}/${this.totalCount}`, true);

    let result: any;
    try {
      result = await this.deps.sendEngine({
        to: 'engine',
        type: 'translate',
        reqId: this.reqId,
        seq,
        text: block.text,
        target: target.prompt,
        usePrefix,
      });
    } catch (e) {
      result = { ok: false, error: String((e as Error)?.message ?? e) };
    }
    this.pending.delete(seq);
    if (this.cancelled || result?.aborted) {
      if (holder.dataset.gtState !== 'done') holder.remove();
      return false;
    }

    if (result?.ok) {
      holder.textContent = result.text;
      holder.title = `${result.chunks} 块 · ${result.ms}ms`;
      if (result.stats) holder.dataset.gtStats = JSON.stringify(result.stats);
      holder.dataset.gtPrefix = result.prefix ? '1' : '0';
      holder.dataset.gtState = 'done';
      if (this.useTranslationCache && result.text) {
        void (this.deps.cache ?? translationCache)
          .set(target.code, block.text, result.text)
          .catch(() => {});
      }
    } else {
      holder.textContent = `（翻译失败：${result?.error ?? '未知错误'}）`;
      holder.dataset.gtState = 'error';
    }

    this.doneCount += 1;
    this.setState({ ...this.state, done: this.doneCount, total: this.totalCount });
    this.float?.set(`${this.doneCount}/${this.totalCount}`, true);
    return true;
  }

  private async translateBlockBatch(
    blocks: Block[],
    target: TargetLanguage,
    usePrefix: boolean,
  ): Promise<boolean> {
    const slots = blocks.map((block) => {
      const holder = this.mountHolder(block);
      const seq = ++this.seq;
      const entry = { el: holder, buf: '', text: block.text, done: false };
      this.pending.set(seq, entry);
      return { block, holder, seq, entry };
    });
    this.float?.set(`${this.doneCount}/${this.totalCount}`, true);

    let result: any;
    try {
      result = await this.deps.sendEngine({
        to: 'engine',
        type: 'translate-batch',
        reqId: this.reqId,
        items: slots.map((s) => ({ seq: s.seq, text: s.block.text })),
        target: target.prompt,
        usePrefix,
      });
    } catch (e) {
      result = { ok: false, error: String((e as Error)?.message ?? e) };
    }

    const bySeq = new Map<number, any>();
    for (const r of result?.results ?? []) {
      if (r && typeof r.seq === 'number') bySeq.set(r.seq, r);
    }

    const aborted = this.cancelled || Boolean(result?.aborted);
    for (const slot of slots) {
      this.pending.delete(slot.seq);
      if (aborted) {
        if (slot.holder.dataset.gtState !== 'done') slot.holder.remove();
        continue;
      }
      if (slot.entry.done) continue;
      const slotRes = bySeq.get(slot.seq);
      if (result?.ok && slotRes && !slotRes.aborted) {
        slot.holder.textContent = slotRes.text;
        slot.holder.title = `${slotRes.chunks} 块 · ${slotRes.ms}ms`;
        if (slotRes.stats) slot.holder.dataset.gtStats = JSON.stringify(slotRes.stats);
        slot.holder.dataset.gtPrefix = slotRes.prefix ? '1' : '0';
        slot.holder.dataset.gtState = 'done';
        if (this.useTranslationCache && slotRes.text) {
          void (this.deps.cache ?? translationCache)
            .set(target.code, slot.block.text, slotRes.text)
            .catch(() => {});
        }
      } else {
        slot.holder.textContent = `（翻译失败：${result?.error ?? '未知错误'}）`;
        slot.holder.dataset.gtState = 'error';
      }
      slot.entry.done = true;
      this.doneCount += 1;
    }

    if (aborted) return false;
    this.setState({ ...this.state, done: this.doneCount, total: this.totalCount });
    this.float?.set(`${this.doneCount}/${this.totalCount}`, true);
    return true;
  }

  stop(): SessionState {
    this.cancelled = true;
    // 移除未完成的占位/流式块，保证「继续翻译」会重翻这一段而不是留下半截。
    for (const { el } of this.pending.values()) {
      if (el.dataset.gtState !== 'done') el.remove();
    }
    this.pending.clear();
    void this.deps.sendEngine({ to: 'engine', type: 'abort', reqId: this.reqId }).catch(() => {});
    this.setState({ phase: 'stopped', target: this.target, message: '已停止' });
    this.float?.set('已停止 · 点此继续');
    return this.getState();
  }

  restore(): SessionState {
    this.cancelled = true;
    this.pending.clear();
    void this.deps.sendEngine({ to: 'engine', type: 'abort', reqId: this.reqId }).catch(() => {});
    for (const node of this.deps.doc.querySelectorAll('[data-gt]')) node.remove();
    this.target = null;
    this.setState({
      phase: 'idle',
      done: 0,
      total: 0,
      target: null,
      enginePercent: null,
      preloading: false,
      message: undefined,
    });
    this.float?.set('译');
    return this.getState();
  }

  /** 由页面入口把 from:'engine' 广播转进来。 */
  handleEngineEvent(msg: EngineEvent): void {
    if (msg.type === 'status' && msg.state === 'loading' && this.state.phase === 'loading') {
      const text =
        msg.percent != null && msg.file ? `下载 ${Math.round(msg.percent)}%` : '加载模型…';
      this.float?.set(text, true);
      this.setState({ ...this.state, enginePercent: msg.percent ?? null });
      return;
    }

    if (msg.type === 'chunk' && msg.reqId === this.reqId) {
      const pending = this.pending.get(msg.seq);
      if (!pending || pending.done) return;
      pending.buf += msg.delta;
      pending.el.textContent = pending.buf;
      pending.el.dataset.gtState = 'streaming';
      return;
    }

    if (msg.type === 'slot-done' && msg.reqId === this.reqId) {
      const pending = this.pending.get(msg.seq);
      if (!pending || pending.done || this.cancelled) return;
      pending.done = true;
      pending.el.textContent = msg.text;
      pending.el.title = `${msg.chunks} 块 · ${msg.ms}ms`;
      pending.el.dataset.gtStats = JSON.stringify(msg.stats);
      pending.el.dataset.gtPrefix = msg.prefix ? '1' : '0';
      pending.el.dataset.gtState = 'done';
      if (this.useTranslationCache && this.target && msg.text) {
        void (this.deps.cache ?? translationCache)
          .set(this.target.code, pending.text, msg.text)
          .catch(() => {});
      }
      this.doneCount += 1;
      this.setState({ ...this.state, done: this.doneCount, total: this.totalCount });
      this.float?.set(`${this.doneCount}/${this.totalCount}`, true);
    }
  }

  private fail(message: string): SessionState {
    this.setState({ phase: 'error', target: this.target, message: String(message).slice(0, 400) });
    this.float?.set('引擎异常 · 点此重试');
    return this.getState();
  }

  private setState(patch: Partial<SessionState>): void {
    this.state = { ...this.state, ...patch };
    const snapshot = this.getState();
    for (const listener of this.listeners) listener(snapshot);
  }

  private ensureFloat(): void {
    if (this.float || !this.deps.doc.documentElement) return;
    this.float = new FloatView(this.deps.doc, () => this.deps.onFloatClick());
    this.float.setHidden(this.floatHidden);
  }

  private mountHolder(block: Block): HTMLElement {
    const holder = this.deps.doc.createElement('div');
    holder.className = `gt-block ${themeOf(block.el)}`;
    holder.setAttribute('data-gt', '1');
    holder.dataset.gtState = 'pending';
    if (shouldInsertInside(block.el)) block.el.appendChild(holder);
    else block.el.insertAdjacentElement('afterend', holder);
    return holder;
  }
}
