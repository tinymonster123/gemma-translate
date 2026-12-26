# 2026-12-26 — 张量级 batch=N 翻译、视口优先调度与实测 A/B

## 背景

`browser-decode-budget`（`docs/experiments/2026-12-26-m4-cliff.md`）对 `decoder_model_merged_q4f16.onnx` 做逐 dispatch 归因后确认：

1. `N=3 → N=4` 的 +51 ms 悬崖 99.3% 来自 242 个量化节点从 `MatMulNBits` 切换到 `MatMulNBitsWideTile`（小 N 投影如 `N=256/1536` 仅发 2–12 个 workgroup）。
2. E0b 无插桩批处理扫描给出的两个甜点档位：
   - **悬崖前 `N=3`**：52.3 ms/step（17.4 ms/token，1.5× 吞吐，且保持 ~19 tok/s 流畅流式）；
   - **悬崖后 `N=8..16`**：105.8–112.4 ms/step（13.2–7.0 ms/token，2.0–3.8× 吞吐）；
   - **`N=4..6` 是死亡区**（103–106 ms/step，吞吐甚至不如拆成 `2+2` / `3+3`）。

---

## 实现要点与落地过程中发现的三个坑

### 1. 上游 `gemma-4-E2B-it-ONNX` 不支持 left-padding（23/35 层忽略 `attention_mask`）

首次接入标准 `padding_side='left'` + `attention_mask` 后，同一批次中最长的段落译文正常，但带左侧 `<pad>` 的短段全部乱码/泄露 system prompt。

检查 `decoder_model_merged_q4f16.onnx` 计算图后确认：
- 12 个滑窗 GQA 层把 `attention_mask` 转成 `gqa_attention_bias`；
- **3 个全注意力层（layers 4/9/14）与 20 个共享 KV 层（layers 15..34，共 23/35 层）完全没使用 `attention_mask`**，而是直接用 `position_ids >= Range(0, T)` 构造因果掩码。左侧有 `P` 个 `<pad>` 时，`cumsum_masked_fill` 让真实 token 的 `position_ids` 落在 `0..L-1`，导致这 23 层把左侧 `P` 个 `<pad>` 当有效上下文、同时遮蔽用户原文末尾 `P` 个真实 token。

**解法**（`src/engine/batch.ts` 的 `alignBatchTokenIds`）：在 `system` 轮 `<turn|>` 之后插入中性换行 token（`\n`，id=107）将同批各段对齐到等长，使 `attention_mask` 全为 `1`、`position_ids` 严格等于 `0..T-1`。零改动模型文件，20 段与 16 段译文全部恢复清晰准确。

### 2. `transformers.js` 内置 `EosTokenCriteria` 与 `TextStreamer` 的批量限制

- `TextStreamer` 硬性拒绝 `batch_size > 1`；
- 内置 `EosTokenCriteria` 只检查 `ids.at(-1)`，若短段先命中 EOS、下一步又吐了非 EOS，整批永远不会停直到 `max_new_tokens`。

**解法**（`src/engine/batch.ts`）：
- `StickyBatchEosCriteria`：按槽位粘性记录 EOS 与各自 `maxNewTokens` 上限；
- `BatchTextStreamer`：为每个槽位维护独立 `TextStreamer`，命中 EOS 立即 flush 并通过 `slot-done` 事件提前在页面落地该段译文，同时忽略后续尾随 token。

### 3. 拖尾税（Straggler Tax）与 `ReusableCache` 枚举键回归

- 实测发现：若不按长度分桶，直接把 30 字标题和 172/307 字长段拼进 `batch=3`，短段 5 步结束后长段要按 `52 ms/step`（2× 单段步耗时）独自跑完剩下 50 步，反比逐段慢 **19%**（13.7s vs 11.5s）。
- 同时顺带发现 `ReusableCache` 用 TS `private` 字段导致 `Object.keys(cache)` 非空，让 `prefixCache` 退化到 `0/20`；改为 ES 私有字段 `#protectedValues` 后立刻恢复 `20/20` 命中，单段基线从 11.5s 降至 10.4s。

**解法**（`src/page/scheduler.ts`）：
- 视口优先（`IntersectionObserver` + `getBoundingClientRect`）；
- **视口内外均按长度聚桶**（`ratio <= 2.2`）并接入基于实测参数的代价模型（`estimateBatchMs < estimateSerialMs * 0.95`）：只有合批净收益 ≥5% 时才合批，自动避开 `N=4..6` 死亡区，孤立超长段与多块长段直接走 `batch=1 + prefixCache`。

---

## 实测 A/B 结果（Apple M4 10-core GPU，Chrome，2 轮奇偶交替）

### 场景 1：混合短段测试页（`testpage/index.html`，20 段：8 段 ≤20 字 + 6 段 21–50 字 + 6 段正文）

| 方案 | 第 1 轮推理 wall | 第 2 轮推理 wall | 中位数 | 首段完成 | 备注 |
|---|---:|---:|---:|---:|---|
| 逐段 + 前缀复用（基线） | 10,503 ms | 10,403 ms | 10,453 ms | 164–200 ms | 20/20 前缀命中 |
| 批处理（无长度/代价门槛） | 13,783 ms | 13,739 ms | 13,761 ms | 483–503 ms | 0.84×（反慢，拖尾税） |
| **批处理 + 视口 + 代价门槛** | **10,173 ms** | **10,214 ms** | **10,194 ms** | 428 ms | **1.03×**（零退化，同长度批次均提速 16–39%） |

### 场景 2：长文章正文页（`testpage/article.html`，16 段正文，每段 ~200 字符，807–816 输出 tokens）

| 方案 | 第 1 轮推理 wall | 第 2 轮推理 wall | 中位数 | 相对加速 |
|---|---:|---:|---:|---:|
| 逐段 + 前缀复用（基线，16/16 命中） | 24,304 ms | 24,806 ms | 24,555 ms | 1.00× |
| **批处理 + 视口（首屏 `batch=3/2`，视口外 `batch=10`）** | **17,798 ms** | **17,958 ms** | **17,878 ms** | **1.38×（节省 6.7s / 28%）** |

其中视口外的 10 段正文在单次 `batch=10` 中 9.17s 完成（含 prefill 有效吞吐 **~54.5 tok/s**，对比串行 ~15.4s 提速 **1.68×**）。

---

## 负面结果记录：`embed_tokens` 放 WASM 不可行

尝试将 1.59 GB 的 `embed_tokens_q4f16.onnx` 切到 CPU/WASM（`device: { embed_tokens: 'wasm', decoder_model_merged: 'webgpu' }`）以减半显存占用：
- ORT Web WASM 创建 session 立即失败：`Can't create a session. ERROR_CODE: 9`（当前 ORT Web WASM 不支持该 `q4f16` 词表算子/尺寸组合）。
- 结论：保持全 `webgpu` 执行，显存回收依靠 `ReusableCache` 及时释放中间 GPU buffer 与 10 分钟空闲自动 `disposeEngine()`。

---

## 第二阶段进阶：跌破悬崖自动缩批 + 段级 IndexedDB 译文缓存

### 1. 实测负面结果：Batch 级 `prefixCache` 被 ORT `GroupQueryAttention` 硬性拒绝

尝试将 system prompt KV 前缀平铺为 `[B, 1, P, D]` 复用到 `batch > 1` 的 prefill 阶段，真机 WebGPU 立即触发 ORT 底层错误：

> `GroupQueryAttention node '/model/layers.0/attn/GroupQueryAttention': batch_size must be 1 when sequence_length > 1 and past context is given.`

结论：当前 ORT WebGPU 的 `GroupQueryAttention` 仅支持 `batch=1` 复用 past 进行多 token prefill；`batch > 1` 必须从空 past 起步，仅在 `sequence_length === 1` 的 decode 阶段支持非空 past。

### 2. 跌破悬崖自动缩批（Drop-Below-Cliff Tail Compaction）

在 [batch.ts](file:///Users/fenghanli/Projects/gemma-translate/src/engine/batch.ts) 实现薄解码循环 `generateBatchedWithCompaction`：
- 批内活跃槽位一旦跨过 WebGPU 耗时悬崖（`>=4 → <=3` 从 108ms 跌回 26–52ms/step，或 `>=2 → 1` 从 38–52ms 跌回 26ms/step），立即回读存活行 KV、裁剪为小 batch 并释放全部旧 GPU buffer；
- 同步接入 [translation-cache.ts](file:///Users/fenghanli/Projects/gemma-translate/src/page/translation-cache.ts)（IndexedDB + 内存降级 LRU 缓存，按模型版本 + 目标语言 + 原文隔离），重翻/重复导航栏 0ms 命中不唤醒 GPU。

### 3. 进阶后实测 A/B（Apple M4，2 轮奇偶交替，关闭段级缓存测纯 GPU）

| 负载 | 逐段 + 前缀复用 | 批处理（无缩批） | **批处理 + 跌破悬崖缩批** | 相对逐段加速 |
|---|---:|---:|---:|---:|
| 20 段短/混合页（`index.html`） | 10,654–10,707 ms | 10,173–10,214 ms (1.03×) | **9,382–9,776 ms** | **1.10–1.14×**（p95 3.37s → 2.87s） |
| 16 段长文章页（`article.html`） | 25,769–26,422 ms | 17,798–17,958 ms (1.38×) | **17,086–17,254 ms** | **1.53×**（节省 ~9s / 35%） |
| 20 段二次重翻（开启段级缓存） | 10,654 ms | — | **43 ms**（20/20 命中，0 GPU） | **~248×** |

---

## 复现

```bash
npm run compile && npm test && npm run build
node probes/flow-verify.mjs                                       # 34/34 端到端校验
WARM_REPEATS=2 node probes/perf-trace.mjs                         # 20 段混合页 A/B
FIXTURE_PATH=/article.html SKIP_COLD=1 WARM_REPEATS=2 node probes/perf-trace.mjs  # 16 段长文章 A/B
```
