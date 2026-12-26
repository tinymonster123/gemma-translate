import { splitText } from '../engine/text';

export interface SchedulableItem {
  id: number;
  text: string;
  /** 仅单块短/中段参与张量批处理；多块超长段单独走串行分块。 */
  singleChunk?: boolean;
}

export interface BatchPickResult<T extends SchedulableItem> {
  items: T[];
  mode: 'viewport' | 'offscreen';
}

/**
 * 根据 ORT WebGPU 的 MatMulNBitsWideTile 实测悬崖（N=3→N=4 +51ms）选择候选批大小：
 * - 视口内：最多 batch=3（52ms/step，1.5× 吞吐且保持 ~19 tok/s 流畅流式，绝不踩 N=4 悬崖）；
 *   若刚好剩 4 段，拆成 2+2（75ms < 104ms）。
 * - 视口外：>=7 段用 batch<=12（106–110ms/step，2.0–3.2× 吞吐）；
 *   5..6 段拆 3+2 / 3+3；4 段拆 2+2；1..3 段整批走悬崖前路径。
 */
export function planBatchSize(
  count: number,
  mode: 'viewport' | 'offscreen',
  { viewportMax = 3, offscreenMax = 12 }: { viewportMax?: number; offscreenMax?: number } = {},
): number {
  if (count <= 0) return 0;
  if (mode === 'viewport') {
    if (count === 4 && viewportMax >= 3) return 2;
    return Math.min(count, viewportMax);
  }
  if (count <= 3) return count;
  if (count === 4) return 2;
  if (count <= 6) return 3;
  return Math.min(count, offscreenMax);
}

// 来自 browser-decode-budget exp11 与 perf-trace 的 Apple M4 / Gemma 4 E2B 实测代价参数。
// batch=1 复用 system prompt prefixCache（prefill ~125ms，decode ~26ms/tok）；
// batch>1 因 ORT WebGPU GroupQueryAttention 禁止带 past 的多序列 prefill，需全量预填 system prompt，
// 但在活跃槽位跌破 WebGPU 悬崖（>=4→<=3 或 >=2→1）时会触发尾段压缩，
// 拖尾单段压缩后按 SERIAL_STEP_MS 跑完剩余步数，而非继续以 stepMs(B) 空转。
const SERIAL_PREFILL_MS = 125;
const SERIAL_STEP_MS = 26;
const SYSTEM_PROMPT_TOKENS = 45;
const COMPACT_OVERHEAD_MS = 12;

function estOutputTokens(srcChars: number): number {
  return Math.max(3, Math.round(srcChars * 0.25));
}

function stepMsForBatch(batchSize: number): number {
  if (batchSize <= 1) return SERIAL_STEP_MS;
  if (batchSize === 2) return 38;
  if (batchSize === 3) return 52;
  // N>=4 进入 MatMulNBitsWideTile 平台期：N=4~16 在 104..111 ms 之间缓慢线性抬升。
  return 103 + (batchSize - 4) * 0.7;
}

function shouldCompactCost(currentBatch: number, activeCount: number): boolean {
  if (activeCount <= 0 || activeCount >= currentBatch) return false;
  if (currentBatch >= 4 && activeCount <= 3) return true;
  if (currentBatch >= 2 && activeCount === 1) return true;
  return false;
}

/** 估算逐段串行（含 prefixCache）耗时。 */
export function estimateSerialMs(lengths: readonly number[]): number {
  let total = 0;
  for (const len of lengths) {
    total += SERIAL_PREFILL_MS + SERIAL_STEP_MS * estOutputTokens(len);
  }
  return total;
}

/**
 * 估算张量级合批（左对齐 prefill + 跨悬崖尾段压缩）耗时。
 *
 * - Prefill 包含 system prompt + 对齐后的用户文本（ORT WebGPU GQA 不支持 batch>1 复用 past）；
 * - Decode 按各段预计输出长度升序推进，活跃数跨过 >=4→<=3 或 >=2→1 悬崖时
 *   切换到压缩后批大小的步耗时（拖尾单段以 SERIAL_STEP_MS 收尾）。
 */
export function estimateBatchMs(lengths: readonly number[]): number {
  const b = lengths.length;
  if (b <= 1) return estimateSerialMs(lengths);
  let maxLen = 0;
  for (const len of lengths) if (len > maxLen) maxLen = len;
  const promptTokensPerRow = SYSTEM_PROMPT_TOKENS + Math.ceil(maxLen * 0.25);
  const prefillMs = 100 + 1.85 * b * promptTokensPerRow;

  const sortedTokens = lengths.map(estOutputTokens).sort((a, c) => a - c);
  let currentBatch = b;
  let active = b;
  let prevSteps = 0;
  let decodeMs = 0;

  let i = 0;
  while (i < sortedTokens.length) {
    const finishAt = sortedTokens[i]!;
    const delta = finishAt - prevSteps;
    if (delta > 0) {
      decodeMs += delta * stepMsForBatch(currentBatch);
      prevSteps = finishAt;
    }
    let finishedNow = 0;
    while (i < sortedTokens.length && sortedTokens[i] === finishAt) {
      finishedNow += 1;
      i += 1;
    }
    active -= finishedNow;
    if (active <= 0) break;
    if (shouldCompactCost(currentBatch, active)) {
      currentBatch = active;
      decodeMs += COMPACT_OVERHEAD_MS;
    }
  }

  return prefillMs + decodeMs;
}

function isSingleChunk(item: SchedulableItem): boolean {
  return item.singleChunk ?? splitText(item.text).length === 1;
}

/**
 * 从候选池中围绕锚点选出「预计合批显著快于串行」的最佳长度相似批次。
 *
 * 关键约束：
 * - 绝不把 30 字短标题和 200 字长段拼在同一批，避免短段先结束后长段按 2×/4× 步耗时独自拖尾；
 * - 依次评估候选批大小（避开 N=4..6 死亡区），选相对串行净节省时间最多且节省比例 >= 5% 的组合；
 * - 若任何合批都无法明显胜过 batch=1 + prefixCache（例如孤立超长段），直接返回单段。
 */
function selectProfitableBatch<T extends SchedulableItem>(
  pool: readonly T[],
  orderMap: ReadonlyMap<number, number>,
  mode: 'viewport' | 'offscreen',
  opts?: { viewportMax?: number; offscreenMax?: number },
): T[] {
  const anchor = pool[0]!;
  const maxCap = mode === 'viewport' ? (opts?.viewportMax ?? 3) : (opts?.offscreenMax ?? 12);
  if (maxCap <= 1 || pool.length <= 1) return [anchor];

  const anchorLen = Math.max(1, anchor.text.length);
  // 视口内保持 <=2.2 以保障流畅流式；视口外 WideTile 受益于 batch prefixCache 与尾段压缩，适度放宽至 <=2.6。
  const maxRatio = mode === 'offscreen' ? 2.6 : 2.2;
  // 按与锚点长度的接近程度排序（优先选长度最接近的邻居，减少填充与拖尾浪费）。
  const neighbors = pool
    .slice(1)
    .map((item) => {
      const len = Math.max(1, item.text.length);
      const ratio = Math.max(len / anchorLen, anchorLen / len);
      return { item, ratio, diff: Math.abs(len - anchorLen) };
    })
    .filter((c) => c.ratio <= maxRatio)
    .sort((a, b) => a.diff - b.diff);

  if (!neighbors.length) return [anchor];

  const clusterSize = 1 + neighbors.length;
  const maxAvail = Math.min(maxCap, clusterSize);
  // 候选批大小严格避开 N=4..6 死亡区；簇恰好 4 段时优先拆 2+2 避免留下孤立尾段。
  const candidateSizes: number[] = [];
  for (let size = 2; size <= maxAvail; size++) {
    if (size >= 4 && size <= 6) continue;
    if (clusterSize === 4 && size === 3) continue;
    candidateSizes.push(size);
  }

  let bestItems: T[] = [anchor];
  let bestGainPerItem = 0;

  for (const size of candidateSizes) {
    const group = [anchor, ...neighbors.slice(0, size - 1).map((n) => n.item)];
    const lengths = group.map((g) => g.text.length);
    const serial = estimateSerialMs(lengths);
    const batched = estimateBatchMs(lengths);
    // 要求至少 5% 净收益，避免在边界上白白牺牲单段流式延迟。
    if (batched >= serial * 0.95) continue;
    const gainPerItem = (serial - batched) / size;
    if (gainPerItem > bestGainPerItem) {
      bestGainPerItem = gainPerItem;
      bestItems = group;
    }
  }

  // 批内恢复 DOM 从上到下顺序，流式展示更自然。
  bestItems.sort((a, b) => (orderMap.get(a.id) ?? 0) - (orderMap.get(b.id) ?? 0));
  return bestItems;
}

/**
 * 从剩余待翻队列中挑选下一批：
 * 1. 若有当前视口内段落，优先在视口内按锚点选长度接近且代价模型盈利的 batch<=3；
 * 2. 否则在视口外按同样代价模型选长度接近的 batch<=12（自动避开 N=4..6 死亡区）；
 * 3. 多块超长段与孤立长段不进 batch，走 batch=1 + prefixCache。
 */
export function pickNextBatch<T extends SchedulableItem>(
  remaining: readonly T[],
  visibleIds: ReadonlySet<number>,
  opts?: { viewportMax?: number; offscreenMax?: number },
): BatchPickResult<T> | null {
  if (!remaining.length) return null;
  const orderMap = new Map(remaining.map((item, idx) => [item.id, idx]));

  const visible = remaining.filter((item) => visibleIds.has(item.id));
  if (visible.length > 0) {
    const first = visible[0]!;
    if (!isSingleChunk(first)) {
      return { items: [first], mode: 'viewport' };
    }
    const singleVisible = visible.filter(isSingleChunk);
    const items = selectProfitableBatch(singleVisible, orderMap, 'viewport', opts);
    return { items, mode: 'viewport' };
  }

  const first = remaining[0]!;
  if (!isSingleChunk(first)) {
    return { items: [first], mode: 'offscreen' };
  }

  const singleOffscreen = remaining.filter(isSingleChunk);
  const items = selectProfitableBatch(singleOffscreen, orderMap, 'offscreen', opts);
  return { items, mode: 'offscreen' };
}
