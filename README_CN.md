<p align="center">
  <img src="assets/hero-banner.svg" alt="ANE-Sidecar — 零 GPU 占用的 Apple 神经引擎本地副脑" width="100%" />
</p>

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon%20(arm64)-0f172a?logo=apple&logoColor=white" />
  <img alt="License" src="https://img.shields.io/badge/license-MIT-10b981" />
  <img alt="CoreML" src="https://img.shields.io/badge/CoreML-公开%20API-38bdf8" />
  <img alt="Xcode" src="https://img.shields.io/badge/Xcode-无需安装-6366f1" />
  <img alt="GPU Ops" src="https://img.shields.io/badge/MLComputePlan-0%20GPU%20算子-059669" />
</p>

**别再让你的 Mac 神经引擎（ANE）摸鱼吃灰了。**

`ane-sidecar` 是一个纯 Rust、无需 Xcode 的 Apple Silicon 本地 AI 副脑：专门把 **Embedding（向量化）**、**Rerank（精排）** 与 **本地混合代码检索（OpenAI API + MCP + 实时监控网页）** 全部丢给 **Apple Neural Engine（ANE）** 跑——让你的 Metal GPU 专心跑本地大模型、剪视频或打游戏。

- **白纸黑字 `0` GPU 算子**：内置苹果官方 `MLComputePlan` 审计（4D Conv2d 最高 **`99.78%` ANE 算子**）。
- **免 `sudo` 实时 GPU 功耗**：直连 `libIOReport.dylib`，ANE 模式 GPU 功耗仅 **`0.12–0.41 W`**，比 Metal GPU 模式（**`2.4–5.2 W`**）低 **`7–13×`**。
- **开箱兼容 OpenAI SDK**：`/v1/embeddings`（支持 Matryoshka `dimensions` 与 `base64`）、`/v1/rerank`、`/v1/search`。
- **原生 MCP Server**：**stdio** 默认开启，HTTP `POST /mcp` 默认关闭（需显式加 `--enable-http-mcp --auth-token <token>` 开启），接入 **Claude Code / Cursor / Codex / Trae**。
- **内置零依赖实时网页 Dashboard**（`http://127.0.0.1:8765/dashboard`）+ 终端监控（`ane-sidecar top`）。

> **API 与功耗采样说明：** 推理与审计：100% 公开 CoreML API；`libIOReport.dylib` 为可选免 sudo 功耗采样（可通过 `--no-default-features` 禁用）。
> **语言说明：** `bge-small-en-v1.5*` **仅支持英文**。中文或多语言检索请直接加 `--zh`（`paraphrase-multilingual-minilm-ane4d`）或使用 `qwen3-embedding-0.6b-int8`。

---

## 30 秒快速上手（无需 Rust · 无需 Python · 无需 Xcode）

### 1. 一行命令安装（Apple Silicon macOS）

```bash
# 英文 4D ANE 默认模型（约 115 MB）
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh

# 中文 / 多语言（50+ 语言）
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh -s -- --zh
```

### 2. 一条命令直接跑起来

```bash
# 自动补齐缺失的 4D 模型、索引并监听当前目录、启动 API 并打开 Dashboard
ane-sidecar up --open

# 中文 / 多语言模式
ane-sidecar up --zh --open

# 轻量 W8A16 INT8 模式（适合 8 GB Mac）
ane-sidecar up --int8 --open
```

### 3. 三种常用接入方式

| 场景 | 一键复制命令 / 代码 |
| :--- | :--- |
| **Claude Code / Cursor / Codex / Trae (MCP)** | `ane-sidecar install-mcp --client claude-code --workspace .`（*支持 `cursor` / `codex` / `trae`*） |
| **OpenAI Python SDK** | `OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local").embeddings.create(model="bge-small-en-v1.5-ane4d", input="hello")` |
| **CLI 检索 / 监控 / 审计** | `ane-sidecar search "MLComputePlan" --path .` · `ane-sidecar top` · `ane-sidecar audit` |

> **预转换模型来源：** `ane-sidecar pull` 和 `ane-sidecar up` 默认从 GitHub Releases `models-v1` 下载并自动校验 `SHA256SUMS.txt`（可通过 `ANE_SIDECAR_MODEL_BASE_URL` 切换镜像，或用 `--repo <hf-org/repo>` / `--url <tarball> --sha256 <hex>` 指定源）。

---

## Apple M4 真机实测

![ANE-Sidecar Apple M4 真机实测对比](assets/benchmark-m4.svg)

测试环境：**Apple M4（16 GB 统一内存，macOS 27.2 `26B123`）**。原始数据：[`bench/results/m4_benchmark.json`](bench/results/m4_benchmark.json)。

### 峰值批处理吞吐与实时 GPU 功耗（`b=8, seq_len=64`，免 `sudo` `IOReport`）

| 模型 | 类型 | 体积 | 吞吐量 | 单条耗时 | GPU 功耗 | ANE 算子占比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`ms-marco-minilm-l6`** | 精排 Reranker (FP16) | `47.47 MB` | **`4,085.7 pairs/s`** | **`0.245 ms`** | **`0.242 W`** | **`95.60%`（`0` GPU）** |
| **`bge-small-en-v1.5`** | 向量模型 (FP16) | `67.92 MB` | **`2,235.9 emb/s`** | **`0.447 ms`** | **`0.360 W`** | **`97.70%`（`0` GPU）** |
| **`paraphrase-multilingual-minilm`** | **中英双语**向量 (FP16) | `228.70 MB` | **`2,187.6 emb/s`** | **`0.457 ms`** | **`0.257 W`** | **`98.71%`（`0` GPU）** |
| **`bge-small-en-v1.5-int8`** | 向量模型 (**W8A16**) | **`34.69 MB`** | **`2,187.2 emb/s`** | **`0.457 ms`** | **`0.271 W`** | **`96.43%`（`0` GPU）** |

*（切换 4D Conv2d 后，`paraphrase-multilingual-minilm-ane4d` 在 `b8_s64` 达到 **`3,333.3 emb/s`**，`bge-small-en-v1.5-ane4d` 在 `b8_s128` 达到 **`1,281.6 ± 23.8 emb/s`** 且 GPU 功耗仅 **`0.12 W`**。）*

---

<details>
<summary><b>展开查看：GPU 抢占测试、同模型横向对比、Ollama 并发与优化阶梯</b></summary>

### 并发 Metal GPU 抢占测试（模拟边跑本地大模型边后台建索引）

前台持续运行 PyTorch MPS `FP16` `2048×2048` 矩阵乘，同时后台持续做向量索引：

| 场景 | 前台 GPU 算力 | 前台掉速 | 后台索引吞吐 |
| :--- | :---: | :---: | :---: |
| **MPS GPU 独跑（基线）** | `2.488 TFLOPS` | `0.0%` | — |
| **+ Sidecar 跑 GPU（`CpuAndGPU`）** | `2.058 TFLOPS` | **`-17.3%`** | `76.2 emb/s` |
| **+ Sidecar 跑 ANE FP16（`b=1`）** | **`2.313 TFLOPS`** | **`-7.0%`** | **`265.7 emb/s`（快 `3.49×`）** |
| **+ Sidecar 跑 ANE INT8（`b=1`）** | **`2.301 TFLOPS`** | **`-7.5%`** | **`261.9 emb/s`（快 `3.44×`）** |
| **+ Sidecar 跑 ANE 批处理（`b=8, s=128`）** | **`2.193 TFLOPS`** | **`-11.9%`** | **`803.1 emb/s`（快 `10.5×`）** |

> **为什么掉速是 `-7.0%` 而不是 `0.0%`？** 这是诚实的统一内存物理现象：虽然计算不在 GPU 上跑，但统一内存带宽和首个 CPU 查表算子（`ios18.gather`）仍共享 SoC 功耗/带宽预算。即便如此，相比传统 GPU 方案，掉速仍减少了 **2.5×**，后台并发吞吐暴涨 **3.49×～10.5×**！

### 同模型横向对比（`BAAI/bge-small-en-v1.5`，Apple M4）与 Ollama 并发初步观察

原始数据：[`bench/results/head_to_head_m4.json`](bench/results/head_to_head_m4.json)（同一模型、同一语料、安静主机 M4 16 GB）：

| 引擎 | Batch | 吞吐量 | 单条耗时 | GPU 功耗（`IOReport`） |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch MPS (FP16)** | `1` / `8` | `41.8` / `113.2 emb/s` | `23.94` / `8.83 ms` | `1.39` / `4.43 W` |
| **MLX (Metal GPU FP16)** | `1` / `8` | `146.8` / `205.4 emb/s` | `6.81` / `4.87 ms` | `5.98` / `5.45 W` |
| **FastEmbed (ONNX CPU)** | `1` / `8` | `185.0` / `196.1 emb/s` | `5.41` / `5.10 ms` | `0.39` / `0.62 W` |
| **`ane-sidecar` CoreML GPU (`s=128`)** | `1` | `167.7 emb/s` | `5.96 ms` | `6.03 W` |
| **`ane-sidecar` ANE FP16 (`s=128`)** | `1` / `8` | **`596.2` / `784.7 emb/s`** | **`1.68` / `1.27 ms`** | **`0.61` / `0.63 W`** |

**Ollama 并发测试 — 初步观察（`n=3`，solo stdev `1.34 tok/s`，min `5.429`，max `7.967`）**，模型：**`qwen3.5-9b-abliterated:latest (Q4_K_M)`**（测量期间同机有并行基准任务，load avg ~24–42）：
- **单独运行基线：** `6.95 tok/s`（`±1.34 tok/s`，区间 `5.43–7.97`）
- **+ PyTorch MPS (`b=8`, GPU)：** `5.29 tok/s`（**`-23.8%`**），后台 `24.9 emb/s`
- **+ `ane-sidecar` CoreML GPU (`b=1`)：** `4.91 tok/s`（**`-29.4%`**），后台 `15.8 emb/s`
- **+ `ane-sidecar` ANE INT8 (`b=1`)：** `6.55 tok/s`（**`-5.7%`**，落在基线波动范围内），后台 `134.3 emb/s`
- **+ `ane-sidecar` ANE INT8 (`b=8`)：** `5.07 tok/s`（**`-27.0%`**），后台 `226.6 emb/s`（*大批量 ANE 连续请求仍会争抢统一内存带宽与 SoC 功耗*）

### 单机优化阶梯（`bge-small-en-v1.5`, `seq_len=128`）

| 配置 | 吞吐量 | GPU 功耗 | ANE / GPU / CPU 算子 |
| :--- | :---: | :---: | :---: |
| `GPU (b=1, w=1)` | `150.7 emb/s` | **`4.036 W`** | `0.0% / 100.0% / 0.0%` |
| `CPU (b=1, w=1)` | `186.3 emb/s` | `0.552 W` | `0.0% / 0.0% / 100.0%` |
| `ANE FP16 (b=1, w=1)` | `572.2 emb/s` | **`0.379 W`** | `97.7% / 0.0% / 2.3%` |
| `ANE FP16 (b=8, w=2)` | **`715.6 emb/s`** | **`0.386 W`** | `97.7% / 0.0% / 2.3%` |
| `ANE INT8 W8A16 (b=1, w=1)` | **`755.9 emb/s`** | `0.475 W` | `96.4% / 0.0% / 3.6%` |

- **Reranker (`ms-marco-minilm-l6`, `seq_len=128`)**：GPU `257.3/s`（`3.321 W`）→ **ANE `b=8 w=2` `1,417.3/s`（`0.543 W`，快 `5.51×`）**
- **中英双语 (`paraphrase-multilingual-minilm`, `seq_len=128`)**：GPU `171.0/s`（`5.167 W`）→ **ANE `b=8` `772.7/s`（`0.469 W`，快 `4.52×`，GPU 功耗低 `11.0×`）**

</details>

<details>
<summary><b>展开查看：帮全网踩平的 7 个 M4 CoreML 深坑</b></summary>

完整工程笔记见 [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md)：

1. **`EnumeratedShapes` 会静默退回 0% ANE**：在 M4 / macOS 27.2 上直接 `322/322` 全跑 CPU（`17.4–177.9 ms`）；改用 **Multi-Function (`save_multifunction`)** 权重去重多函数后暴涨 **14–21×**。
2. **预计算 4D `mask_bias` 干掉 CPU 掩码回退**：`bge-small-en-v1.5` CPU 算子 `12 → 7`（`97.70%` ANE），`paraphrase-multilingual-minilm` **`21 → 4`（`98.71%` ANE，延迟 -19.1%）**。
3. **W8A16 量化必须选 `per_channel`**：`per_channel` INT8 体积直降 **48.9%（`67.92 → 34.69 MB`）** 且保留 `96.43%` ANE（cosine `0.99925+`）；`per_block` 直接 **`0%` ANE** 退回 CPU 慢 2.8×。
4. **M4 上 `b=8` 优于 `b=16`**：实测 `b=16` 单条耗时反慢 `3.3%–4.9%`，因此默认导出 `[1, 8]`。
5. **4D `Conv2d`（`ane_4d_conv2d_bkhq`）M4 A/B 实测（`bge-small-en-v1.5` / `ms-marco-minilm-l6` / `paraphrase-multilingual-minilm`）**：原始数据见 [`bench/results/ane_4d_ab_m4.json`](bench/results/ane_4d_ab_m4.json)、[`bench/results/multilingual_4d_ab_m4.json`](bench/results/multilingual_4d_ab_m4.json)。**三者均在 7 个形状中赢下 6 个**（仅 `b1_s64` 3D 略快）：`bge-small-en-v1.5-ane4d` 最高 **`1.595×`**（`b1_s128` `99.56%` ops / `63.49%` cost，`0` GPU）；`ms-marco-minilm-l6-ane4d`（`45.82 MB`）最高 **`1.585×`**（`99.12–99.23%` ops，`0` GPU）；**`paraphrase-multilingual-minilm-ane4d`**（`228.75 MB`）最高 **`1.614×`** @ `1×256`（**`99.72–99.78%` ops**，`0` GPU，`b8_s64` **`3,333.3 emb/s`**，`min_cos` `0.999988–0.999992`）。XLM-RoBERTa 转换支持（`pad_token_id=1`、RoBERTa 位置偏移与 `RobertaClassificationHead`）已就绪，`bge-reranker-base-ane4d` 待下载权重后即可在 M4 导出验证。
6. **Stateful 紧凑掩码 `Qwen3-Embedding-0.6B`（8K 通过）与 M4 32K 注意力汇塌缩发现**：紧凑掩码（`valid_key_mask` + `intra_causal_mask`）将单次掩码缓冲从 **`64 MiB → 576 KB`（缩减 `113.8×`）**。4 阶段 `MLState` FP16 **`qwen3-embedding-0.6b-8k-fp16`** 通过数值校验（`2048 tok` `cos=0.999723`，`4096 tok` `cos=0.999402`，`0` GPU 算子，`79.94%` ops / `86.91%` cost）；32K（`M/B=8` KV 块）下 `stage_0` 在 M4 `CPU_AND_NE` 上触发 FP16 与 INT8 同等的注意力汇塌缩（`ref_max=6526.9 → 1181.0`，`all_cos=0.9405`），因此未发布未通过的 32K 权重。
7. **macOS CoreML / E5RT `analytics.mil` 审计缓存自愈**：并发或中断的 `MLComputePlan` 编译可能留下损坏的 `H16G.bundle/`（含 `weights/` 但 `analytics.mil` 缺失或为 0 字节），导致后续审计永久报 `internal failure`（正常推理不受影响）。`crates/ane-coreml/src/audit.rs` 通过 `AUDIT_LOCK` 串行化审计并在重试前仅外科手术式清理损坏的审计 bundle，绝不触碰正常推理缓存。

</details>

<details>
<summary><b>展开查看：HTTP 并发压测、IVF-Flat + mmap v2 扩展与阶段 5 可信度基准</b></summary>

### HTTP 并发压测（[`bench/results/concurrency_m4.json`](bench/results/concurrency_m4.json)）

Release 模式（`target/release/ane-sidecar`，fat LTO + strip 仅 **`6.9 MB`**），`POST /v1/embeddings`（`bge-small-en-v1.5-int8`，Rust HTTP/1.1 keep-alive + `TCP_NODELAY`，`crates/ane-server/tests/concurrency_bench.rs`），`burst_active` 自适应微批（空闲 0 ms 直发，`in_flight > 0` 或 50 ms 内刚跑过合批时保持 `1.5 ms` 合批）：

| 并发度 | 吞吐量 | P50 延迟 | P95 延迟 | 批次数 | 平均批大小 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `c=1` | **`839.5 req/s`** | **`0.65 ms`** | `3.46 ms` | `128` | `1.00` |
| `c=8` | **`1,726.4 req/s`** | **`4.29 ms`** | `7.20 ms` | `16` | **`8.00`** |
| `c=16` | **`2,237.7 req/s`** | **`6.96 ms`** | **`7.55 ms`** | `16` | **`8.00`** |
| `c=32` | **`2,205.3 req/s`** | `13.89 ms` | `14.98 ms` | `16` | **`8.00`** |

- **后台 `stale-while-revalidate` 刷新（1s 定时）**：`/health` 与 `/v1/stats` 永远不再因 TTL 过期阻塞——keep-alive p50 `~0.16 ms`（`47–48 ms → 0.16 ms`），跨越原 1.5s TTL 边界 2.25s 实测（短连接）max 仅 `3.37 ms` / `1.68 ms`（零 `46 ms` 毛刺）。
- **Rerank 窗口裁剪 + 自适应候选池（`tailguard` 10-query 真机 A/B）**：rerank 耗时 `124.7 ms → 19.6 ms`（快 **`6.37×`**），端到端搜索 `126.1 ms → 21.2 ms`（快 **`5.94×`**），输入 token `7,307 → 1,574`（缩减 **`4.64×`**），并启用置信度门控 RRF 融合防止负 logit 噪声拖累代码检索。
- **统一 `/v1/search` 的 `score` 量纲**：无论是否开启 rerank，`score` 始终归一化在 `[0, 1]`（同时保留原始 `rrf_score` 和 `rerank_score` 字段）。
- **自动优先 4D 模型 & HTTP 8K Stateful 支持**：`serve`/`mcp`/`index`/`search` 检测到已安装 `bge-small-en-v1.5-ane4d` / `ms-marco-minilm-l6-ane4d` 时自动优先选用（显式传参始终覆盖，未安装自动回退 3D）；`serve --embed-model qwen3-embedding-0.6b-8k-fp16` 已支持通过 `POST /v1/embeddings` 调用 8K Stateful `MLState` 模型（单并发 `Mutex`、`max_batch=8`、单条 `256 KB` 上限、有界排队 `MAX_STATEFUL_HTTP_QUEUED=4` 超限返回 `HTTP 429`、`/v1/search` 直接返回明确 `HTTP 400` 提示）。

### 流式建索引与 `IVF-Flat + mmap` v2（[`bench/results/index_scale_m4.json`](bench/results/index_scale_m4.json)、[`bench/results/ivf_real_m4.json`](bench/results/ivf_real_m4.json)、[`bench/results/ivf_1m_m4.json`](bench/results/ivf_1m_m4.json)）

- `index_workspace` 每满 `64` 个文件或 `512` 个 chunk 提交一次 SQLite 事务并释放内存、输出进度日志（结合 `blake3` 哈希支持崩溃断点续传）。`100,000` 条以内采用连续平铺 `f32` 向量矩阵 + **Apple Accelerate `cblas_sgemv`（AMX/NEON）** + 无全量分配 Top-K + **FTS5 子查询先 `LIMIT` 再 `JOIN`**：
  - `10,000 chunks`：`15.2 MB` DB / `14.6 MB` 缓存，纯向量 **`p50 = 0.27 ms`**（`p95 = 0.45 ms`），混合检索 **`p50 = 0.73 ms`**（`p95 = 1.71 ms`，原 `5.20 ms` / `2.71 ms`）
  - `50,000 chunks`：`64.4 MB` DB / `73.2 MB` 缓存，纯向量 **`p50 = 1.70 ms`**（`p95 = 3.48 ms`），混合检索 **`p50 = 3.28 ms`**（`p95 = 5.66 ms`，原 `26.02 ms` / `13.22 ms`）
  - `100,000 chunks`：`127.5 MB` DB / `146.5 MB` 缓存，纯向量 **`p50 = 2.99 ms`**（`p95 = 3.38 ms`），混合检索 **`p50 = 6.25 ms`**（`p95 = 6.67 ms`，原 `45.20 ms` / `26.73 ms`）
- **`IVF-Flat + mmap` v2（纯 Rust、零外部依赖，`ANEIVF01` FP16 + `db_generation` 头校验 + 原子 rename + 后台重建）**：写入仅递增 SQLite `index_generation`，不删 `.ivf`、不在 `search()` 同步重建；查询自动跳过已删除行（零幽灵结果），FTS5 查询不再持有向量/IVF 锁。
  - **真实代码流形（[`bench/results/ivf_real_m4.json`](bench/results/ivf_real_m4.json)，49,900 条真实 Python 块 + 100 留出查询，`K=256`，构建 `0.57 s`，`37.3 MB`）：** `nprobe=16` **`p50=0.20 ms` / `p99=0.27 ms` / `Recall@10=0.9950`**；`nprobe=24` **`p50=0.30 ms` / `p99=0.48 ms` / `Recall@10=0.9990`**（*实时删除校验：`search_during_stale_ms=0.631`，零幽灵命中，后台重建成功同步 `db_generation`*）。
  - **100 万合成簇吞吐/内存压测（[`bench/results/ivf_1m_m4.json`](bench/results/ivf_1m_m4.json)，紧致簇 `spread=0.06`，不作为真实召回依据）：** 构建 `4.45 s`（落盘 `741.6 MB`，对比 `48.01 ms` 精确基线）；`nprobe=24` `p50=0.77 ms` / `p99=1.02 ms`。
- **`--interactive` GPU 负载限速器与 `ScopedThreadQos`（[`bench/results/interactive_contention_m4.json`](bench/results/interactive_contention_m4.json)）**：`ane-sidecar serve --interactive` 使用 RAII `ScopedThreadQos` 临时设置 `QOS_CLASS_UTILITY`（退出即恢复原优先级，不再污染 Tokio 阻塞线程池），并在 GPU 利用率 `>= 45%`、功耗 `>= 3.0 W` 或 `thermal >= Fair` 时将批大小锁至 `1` 并插入 `5 ms` 节流（上限 ~`166 emb/s`）。热机 `n=15` 轮换实测（`15 s` 预热，`thermal=fair`，独跑中位数 `1.022 TFLOPS`，均值 `0.991 ± 0.150`）：`normal b=8` 为 `-12.54%`（配对均值 `-4.84%`，后台 `310.5 emb/s`），`--interactive` 为 `-14.51%`（配对均值 `-11.59%`，后台 `141.8 emb/s`）。*诚实结论：在无风扇 M4 热机稳态下，`--interactive` 本质上是可控的吞吐/功耗限速器，并非被证实的 MPS 掉速消除器。*
- **纯 Rust 热路径优化（阶段 1，零新增依赖）**：每 slot 复用 `MLMultiArray` + `MLDictionaryFeatureProvider`（`bge-small-en-v1.5-ane4d` `b1_s128` P50 `1.163 → 1.062 ms`，`0.0%` GPU / `0.01 W`；`ms-marco-minilm-l6-ane4d` `b8_s128` P50 `3.180 ms`，`2,464.6 pairs/s`），以及 Embedding / Rerank 批量路径切换 `encode_batch_fast` 并行分词与复用扁平 scratch 缓冲。

### 阶段 5 可信度基准（`n=15` 交替轮次、真实代码语料与排序一致性回归）

完整表格与限制说明见 [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md#12-stage-5-credibility-evidence--tokenizer-truncation-fix-verified-on-m4)：

- **一条命令复现 H2H（[`bench/results/cli_h2h_m4.json`](bench/results/cli_h2h_m4.json)）：** `ane-sidecar bench --suite h2h --rounds 15 --out h2h_report.json`。M4 实测（`bge-small-en-v1.5-ane4d`）：**`ANE b=8 s=128`** **`1,281.6 ± 23.8 emb/s`**（单条 P50 `0.770 ms`，GPU 功耗仅 **`0.12 W`**，`99.6%` ANE 算子），对比 `GPU b=1 s=128` `100.2 ± 11.0 emb/s`（**`2.39 W`**）与 `CPU b=1 s=128` `261.2 ± 11.8 emb/s`。
- **512 段真实代码语料对比（[`bench/results/stage5_h2h_m4.json`](bench/results/stage5_h2h_m4.json)，`p50=319` tokens，`http_prompt_tokens_first_8_chunks: 2351`，`executed_kernel_dispatches: {'b8_s512': 232, 'b1_s256': 220, 'b4_s512': 8, 'b8_s256': 4}`）：**
  - **动态/分桶 `<=512`（`b=8`，已补齐 `b4_s512`/`b8_s512` 内核）：** `ane-sidecar` HTTP ANE 4D FP16 **`91.9 ± 20.2 emb/s`**（GPU **`0.27 W`**）对比 PyTorch MPS FP16 `33.9 ± 12.0 emb/s`（GPU **`3.45 W`**，**快 `2.71×`、GPU 功耗低 `12.8×`**）及 FastEmbed ONNX CPU `8.3–10.4 emb/s`（**快 `8.84×–11.07×`**）。（*本次测量受同机后台负载影响整体偏低，但相对优势稳定保持*。）
  - **固定 `s=128` 对照组：** ANE 4D FP16 `b=8` **`772.6 ± 308.6 emb/s`**（GPU `0.28 W`）对比 PyTorch MPS `122.2 ± 26.8 emb/s`（`3.33 W`）与 FastEmbed ONNX CPU `27.4–29.6 emb/s`。
- **内部 CoreML vs FP32 排序一致性回归集（[`bench/results/retrieval_quality_m4.json`](bench/results/retrieval_quality_m4.json)，非公开 MTEB/BEIR 榜单；零 `|ΔnDCG@10| > 0.01` 项）：**
  - **Track A（自建英文，25×150，`bge-small-en-v1.5`）：** FP32 `0.7329` vs 3D/4D FP16 **`0.7325`（`Δ=-0.0004`）** vs W8A16 INT8 `0.7291`（`Δ=-0.0038`）。
  - **Track B（自建中英，20×100，`paraphrase-multilingual-MiniLM-L12-v2`）：** FP32 `0.2430` vs 3D/4D FP16 **`0.2430`（`Δ=+0.0000`）**（*对称复述模型绝对分偏低，但 3D/4D 与 FP32 排序完全一致*）。
  - **Track C（真实 `crates/`，20 查询，940 chunks / 32 文件）：** 稠密 FP32 `0.8843` vs 稠密 4D FP16 **`0.8843`（`Δ=+0.0000`）** vs 稠密 INT8 `0.8796`（`Δ=-0.0047`）vs Rust 在线混合检索+精排 `0.8903`（`MRR@10=0.9500`；*20 条样本上 `±0.006` 无统计显著性*）。
- **顺手修复关键 Bug：** 阶段 5 审计发现 `bge-small-en-v1.5-ane4d` 等导出模型的 `tokenizer.json` 残余了转换期 `truncation`/`Fixed` padding（曾静默截断 >128 tokens 的输入）；现已在 `ane-engine` 加载时及 `converter/ane_4d_pass.py` 保存前彻底清除。
- **建索引与混合检索冲刺（[`bench/results/chunker_ab_m4.json`](bench/results/chunker_ab_m4.json)、[`bench/results/index_scale_m4.json`](bench/results/index_scale_m4.json)）：**
  - **FTS5 停用词过滤 + `AND` 优先回退 `OR`（第 2 刀）：** 10 万条混合检索 P50 从 **`26.73 ms → 6.25 ms`（快 `4.28×`，较最初 `45.20 ms` 快 `7.2×`）**。
  - **分块尺寸三档实测 A/B（第 1 刀）：** 在真实 `crates/` 上对比 `1400 / 820 / 460`，**`balanced_820`（`600 / 820` 字符）** 胜出并设为默认——全库建索引 **`25.57 s → 15.32 s`（快 `1.67×`，`>256` token 从 `84.3% → 19.2%`）**，`nDCG@10` **`0.8718 → 0.8818`（`+0.0100`）**、`Recall@10` **`0.8750 → 0.9000`（`+0.0250`）**；激进 `460` 耗时持平（`15.27 s`）但 `nDCG@10` 掉至 `0.8519`。
  - **内存 `vector_cache` 增量 delta + 三阶段耗时埋点（第 3–4 刀）：** 写入原地维护墓碑与增量区（累计 `>= 2,000` 才压缩），避免 `--watch` 全量重载；实测 `embed_ms` 占 **`99.2%`**（`5,352.9 / 5,393.7 ms`），`sqlite_commit_ms` 仅 **`0.4%`（`23.4 ms`）**，因此暂无需异步写库流水线。

</details>

<details>
<summary><b>展开查看：源码构建、离线转模型与 Homebrew</b></summary>

```bash
# 从源码仓库构建（仅需 CommandLineTools，无需 Xcode）
./scripts/install.sh --from-source --with-int8

# 同时安装 macOS 开机自启后台守护进程
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh -s -- --install-daemon

# 手动编译 & 离线模型转换（运行时不依赖 Python）
cargo build --release
uv venv converter/.venv --python 3.12
uv pip install --python converter/.venv/bin/python -e converter
converter/.venv/bin/python converter/convert.py --model bge-small-en-v1.5
converter/.venv/bin/python converter/convert.py --model bge-small-en-v1.5-int8
converter/.venv/bin/python converter/convert.py --model ms-marco-minilm-l6
converter/.venv/bin/python converter/convert.py --model paraphrase-multilingual-minilm --local-files-only
```

Homebrew Formula 见 [`packaging/homebrew/ane-sidecar.rb`](packaging/homebrew/ane-sidecar.rb)（内置 `service do`，支持 `brew services start ane-sidecar`）。

</details>

---

## HTTP 接口（`http://127.0.0.1:8765`）

| 路由 | 用途 |
| :--- | :--- |
| `GET /` · `GET /dashboard` | 内置零依赖深色模式实时监控与检索演练场 |
| `POST /v1/embeddings` | 兼容 OpenAI SDK（支持字符串/数组、`dimensions` 截断、`float`/`base64`） |
| `POST /v1/rerank` | 兼容 Cohere / Jina 的 ANE 精排接口 |
| `POST /v1/search` | `f16` 向量 + FTS5 BM25 + RRF + ANE 精排混合检索 |
| `POST /mcp` | 可选 Streamable HTTP JSON-RPC 2.0 MCP（默认关闭，需 `--enable-http-mcp --auth-token <token>`） |
| `GET /v1/ane/audit` | 实时 `MLComputePlan` JSON 审计报告 |
| `GET /v1/stats` · `GET /health` | 请求数、Token、延迟、GPU 利用率与实时 `IOReport` GPU 功耗 |

### 默认安全策略

- **Localhost CORS 与 `Host` 校验**：默认仅绑定并允许本地 `127.0.0.1:8765` 访问。
- **工作区沙盒**：通过 `--allow-root <dir>` 限制 `/v1/search` 与 MCP 可访问的目录边界。
- **HTTP `/mcp` 默认关闭**：stdio MCP（`ane-sidecar mcp`）始终可用；如需启用 HTTP `POST /mcp`，须显式传入 `--enable-http-mcp --auth-token <token>`。
- **模型包完整性校验**：`ane-sidecar pull` 自动校验 `SHA256SUMS.txt`；自定义 `--url` 未提供 `--sha256` 时须显式传入 `--allow-unverified`。

---

## 更多文档

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md) · [`docs/MODELS.md`](docs/MODELS.md)
- [`examples/`](examples/)（OpenAI SDK / LangChain / LlamaIndex / MCP JSON / `curl_demo.sh`）
- [`docs/LAUNCH_KIT.md`](docs/LAUNCH_KIT.md)（Show HN / r/LocalLLaMA / X / V2EX / 即刻小红书宣发文案）

## 开源协议

MIT — 详见 [`LICENSE`](LICENSE)。
