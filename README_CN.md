<p align="center">
  <img src="assets/hero-banner.svg" alt="ANE-Sidecar：零 GPU 占用的 Apple 神经引擎本地推理服务" width="100%" />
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

`ane-sidecar` 是一个用 Rust 写的 Apple Silicon 本地推理与检索服务。它把 Embedding、Rerank 和本地混合代码检索放到 Apple Neural Engine（ANE）上跑，运行时不依赖 Xcode 也不依赖 Python，把 Metal GPU 留给本地大模型、渲染或游戏。

内置的 `MLComputePlan` 审计在已导出模型上报告 0 个 GPU 算子，4D Conv2d 版本的 ANE 算子占比最高到 99.78%。可选的免 sudo `libIOReport.dylib` 采样显示，ANE 推理时 GPU 功耗在 0.12 到 0.41 W 之间，而 Metal GPU 模式在 2.4 到 5.2 W 之间（低约 7 到 13 倍）。服务提供兼容 OpenAI 的 HTTP 接口（`/v1/embeddings` 支持 Matryoshka `dimensions` 和 `base64`，另有 `/v1/rerank`、`/v1/search`），也通过共享本地守护进程提供包含 11 个工具的 MCP 服务，支持 Antigravity、WorkBuddy、Codex、VS Code、Claude Code、Cursor 和 Trae（stdio 默认开启，HTTP `POST /mcp` 需显式加 `--enable-http-mcp --auth-token <token>` 才开启）。另带一个内嵌网页 Dashboard（`http://127.0.0.1:8765/dashboard`）和终端监控命令 `ane-sidecar top`。

> 推理与审计只调用公开的 CoreML API。`libIOReport.dylib` 仅用于可选的免 sudo 功耗采样，降级逻辑覆盖库、符号或通道缺失（不覆盖未来 macOS 未公开 ABI 变更）；运行期可用 `ANE_SIDECAR_DISABLE_IOREPORT=1` 关闭，编译期可加 `--no-default-features` 彻底剔除。
>
> `bge-small-en-v1.5*` 仅支持英文。中文检索请加 `--zh`（默认使用 `bge-small-zh-v1.5-ane4d` 加 `bge-reranker-base-ane4d`），追求最高中文精度可选用 `qwen3-embedding-0.6b-int8`。

## 30 秒上手

在 Apple Silicon Mac 上运行，不需要装 Rust、Python 或 Xcode。

### 1. 安装

```bash
# 英文 4D ANE 默认模型（约 115 MB）
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh

# 中文 4D 检索组合（bge-small-zh-v1.5-ane4d + bge-reranker-base-ane4d）
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh -s -- --zh
```

### 2. 启动

```bash
# 自动补齐缺失的 4D 模型、索引并监听当前目录、启动 API 并打开 Dashboard
ane-sidecar up --open

# 中文 4D 检索组合（bge-small-zh-v1.5-ane4d + bge-reranker-base-ane4d）
ane-sidecar up --zh --open

# 轻量 W8A16 INT8 模式（适合 8 GB Mac）
ane-sidecar up --int8 --open
```

### 3. 接入方式

| 场景 | 命令或代码 |
| :--- | :--- |
| Claude Code、Cursor、Codex、Trae、Antigravity、WorkBuddy、VS Code（MCP） | `ane-sidecar install-mcp --client all --workspace .`（也可单独指定 `antigravity`、`workbuddy`、`codex`、`vscode`、`claude-code`、`cursor`、`trae`） |
| Antigravity、WorkBuddy、Codex 共享 Skill（`SKILL.md`） | `ane-sidecar install-skill --client all` |
| Antigravity 原生 Plugin（MCP + Skill + Rules + Hook） | `ane-sidecar install-plugin`（源码在 [`plugins/ane-sidecar/`](plugins/ane-sidecar/)） |
| VS Code 轻量扩展（零外部依赖） | `code --extensionDevelopmentPath=editors/vscode`（说明见 [`editors/vscode/README.md`](editors/vscode/README.md)） |
| OpenAI Python SDK | `OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local").embeddings.create(model="bge-small-en-v1.5-ane4d", input="hello")` |
| 命令行检索、监控、审计 | `ane-sidecar search "MLComputePlan" --path .`、`ane-sidecar top`、`ane-sidecar audit` |

`ane-sidecar pull` 和 `ane-sidecar up` 默认从 GitHub Releases 的 `models-v1` 下载预转换模型包并校验 `SHA256SUMS.txt`。需要切换镜像可以设置 `ANE_SIDECAR_MODEL_BASE_URL`，也可以用 `--repo <hf-org/repo>` 或 `--url <tarball> --sha256 <hex>` 指定来源。

## Apple M4 实测

![ANE-Sidecar Apple M4 真机实测对比](assets/benchmark-m4.svg)

测试机是 Apple M4（16 GB 统一内存，macOS 27.2 `26B123`），原始数据在 [`bench/results/m4_benchmark.json`](bench/results/m4_benchmark.json)。

### 批处理吞吐与 GPU 功耗（`b=8, seq_len=64`，`IOReport`）

| 模型 | 类型 | 体积 | 吞吐量 | 单条耗时 | GPU 功耗 | ANE 算子占比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ms-marco-minilm-l6` | 精排 Reranker (FP16) | `47.47 MB` | `4,085.7 pairs/s` | `0.245 ms` | `0.242 W` | `95.60%`（`0` GPU） |
| `bge-small-en-v1.5` | 向量模型 (FP16) | `67.92 MB` | `2,235.9 emb/s` | `0.447 ms` | `0.360 W` | `97.70%`（`0` GPU） |
| `paraphrase-multilingual-minilm` | 中英双语向量 (FP16) | `228.70 MB` | `2,187.6 emb/s` | `0.457 ms` | `0.257 W` | `98.71%`（`0` GPU） |
| `bge-small-en-v1.5-int8` | 向量模型 (W8A16) | `34.69 MB` | `2,187.2 emb/s` | `0.457 ms` | `0.271 W` | `96.43%`（`0` GPU） |

换成 4D Conv2d 布局后，`paraphrase-multilingual-minilm-ane4d` 在 `b8_s64` 跑到 `3,333.3 emb/s`，`bge-small-en-v1.5-ane4d` 在 `b8_s128` 跑到 `1,281.6 ± 23.8 emb/s`（GPU 功耗 `0.12 W`），`bge-small-zh-v1.5-ane4d`（`46.73 MB`，`512-d`，`98.18%` ANE，`0` GPU）在 `b1_s64` 为 `0.623 ms`，`b8_s64` 为 `1.591 ms`（约 `5,028 emb/s`）。

<details>
<summary>展开查看：GPU 抢占测试、同模型对比、Ollama 并发与优化阶梯</summary>

### 并发 Metal GPU 抢占测试

前台持续跑 PyTorch MPS FP16 `2048×2048` 矩阵乘，模拟本地大模型或渲染任务，后台同时连续做向量索引（除标注外均为 `bge-small-en-v1.5`、`seq_len=256`）：

| 场景 | 前台 GPU 算力 | 前台掉速 | 后台索引吞吐 |
| :--- | :---: | :---: | :---: |
| MPS GPU 独跑（基线） | `2.488 TFLOPS` | `0.0%` | - |
| + Sidecar 跑 GPU（`CpuAndGPU`） | `2.058 TFLOPS` | `-17.3%` | `76.2 emb/s` |
| + Sidecar 跑 ANE FP16（`b=1`） | `2.313 TFLOPS` | `-7.0%` | `265.7 emb/s`（快 `3.49×`） |
| + Sidecar 跑 ANE INT8（`b=1`） | `2.301 TFLOPS` | `-7.5%` | `261.9 emb/s`（快 `3.44×`） |
| + Sidecar 跑 ANE 批处理（`b=8, s=128`） | `2.193 TFLOPS` | `-11.9%` | `803.1 emb/s`（快 `10.5×`） |

掉速停在 `-7.0%` 而不是 `0.0%`，因为统一内存带宽和开头的 CPU 查表算子 `ios18.gather` 仍然共享 SoC 的功耗与带宽预算。不过相比放在 GPU 上跑，掉速降到了原来的约 40%，后台吞吐则高了 3.49 到 10.5 倍。

### 同模型横向对比（`BAAI/bge-small-en-v1.5`，Apple M4）与 Ollama 并发

原始数据在 [`bench/results/head_to_head_m4.json`](bench/results/head_to_head_m4.json)，在同一台安静的 M4 16 GB 上用同一模型和语料测得：

| 引擎 | Batch | 吞吐量 | 单条耗时 | GPU 功耗（`IOReport`） |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch MPS (FP16) | `1` / `8` | `41.8` / `113.2 emb/s` | `23.94` / `8.83 ms` | `1.39` / `4.43 W` |
| MLX (Metal GPU FP16) | `1` / `8` | `146.8` / `205.4 emb/s` | `6.81` / `4.87 ms` | `5.98` / `5.45 W` |
| FastEmbed (ONNX CPU) | `1` / `8` | `185.0` / `196.1 emb/s` | `5.41` / `5.10 ms` | `0.39` / `0.62 W` |
| `ane-sidecar` CoreML GPU (`s=128`) | `1` | `167.7 emb/s` | `5.96 ms` | `6.03 W` |
| `ane-sidecar` ANE FP16 (`s=128`) | `1` / `8` | `596.2` / `784.7 emb/s` | `1.68` / `1.27 ms` | `0.61` / `0.63 W` |

下面这组 Ollama 并发数据属于初步观察（`n=3`，独跑标准差 `1.34 tok/s`，区间 `5.429` 到 `7.967`），模型是 `qwen3.5-9b-abliterated:latest (Q4_K_M)`，测的时候机器上同时还有另一个基准任务在跑（load avg 约 24 到 42）：

- 单独运行基线：`6.95 tok/s`（`±1.34 tok/s`，区间 `5.43-7.97`）
- + PyTorch MPS (`b=8`, GPU)：`5.29 tok/s`（`-23.8%`），后台 `24.9 emb/s`
- + `ane-sidecar` CoreML GPU (`b=1`)：`4.91 tok/s`（`-29.4%`），后台 `15.8 emb/s`
- + `ane-sidecar` ANE INT8 (`b=1`)：`6.55 tok/s`（`-5.7%`，在独跑波动范围内），后台 `134.3 emb/s`
- + `ane-sidecar` ANE INT8 (`b=8`)：`5.07 tok/s`（`-27.0%`），后台 `226.6 emb/s`（连续大批量 ANE 请求仍会争抢统一内存带宽与 SoC 功耗）

### 单机优化阶梯（`bge-small-en-v1.5`, `seq_len=128`）

| 配置 | 吞吐量 | GPU 功耗 | ANE / GPU / CPU 算子 |
| :--- | :---: | :---: | :---: |
| `GPU (b=1, w=1)` | `150.7 emb/s` | `4.036 W` | `0.0% / 100.0% / 0.0%` |
| `CPU (b=1, w=1)` | `186.3 emb/s` | `0.552 W` | `0.0% / 0.0% / 100.0%` |
| `ANE FP16 (b=1, w=1)` | `572.2 emb/s` | `0.379 W` | `97.7% / 0.0% / 2.3%` |
| `ANE FP16 (b=8, w=2)` | `715.6 emb/s` | `0.386 W` | `97.7% / 0.0% / 2.3%` |
| `ANE INT8 W8A16 (b=1, w=1)` | `755.9 emb/s` | `0.475 W` | `96.4% / 0.0% / 3.6%` |

Reranker（`ms-marco-minilm-l6`，`seq_len=128`）：GPU `257.3/s`（`3.321 W`），ANE `b=8 w=2` 为 `1,417.3/s`（`0.543 W`，快 `5.51×`）。

中英双语（`paraphrase-multilingual-minilm`，`seq_len=128`）：GPU `171.0/s`（`5.167 W`），ANE `b=8` 为 `772.7/s`（`0.469 W`，快 `4.52×`，GPU 功耗低 `11.0×`）。

</details>

<details>
<summary>展开查看：M4 CoreML 踩坑记录</summary>

完整笔记见 [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md)。

1. `EnumeratedShapes` 在 M4 / macOS 27.2 上会静默退回 0% ANE，`322/322` 算子全在 CPU 上跑（`17.4-177.9 ms`）。改用 Multi-Function（`save_multifunction`）做权重去重后，速度提升 14 到 21 倍。
2. 预计算 4D `mask_bias` 可以去掉 CPU 掩码回退。`bge-small-en-v1.5` 的 CPU 算子从 12 降到 7（`97.70%` ANE）；`paraphrase-multilingual-minilm` 从 21 降到 4（`98.71%` ANE，延迟下降 19.1%）。
3. W8A16 量化要用 `per_channel`：`per_channel` INT8 体积缩小 48.9%（`67.92 MB` 降到 `34.69 MB`），保留 `96.43%` ANE 算子占比（cosine `0.99925+`）。`per_block` 会直接掉到 `0%` ANE，在 CPU 上慢 2.8 倍。
4. 在 M4 上 `b=8` 比 `b=16` 快。实测 `b=16` 的单条耗时反而慢 3.3% 到 4.9%，所以默认只导出 `[1, 8]`。
5. 4D `Conv2d`（`ane_4d_conv2d_bkhq`）在 `bge-small-en-v1.5`、`ms-marco-minilm-l6` 和 `paraphrase-multilingual-minilm` 上都是 7 个形状里赢下 6 个（只有 `b1_s64` 是 3D 略快），原始数据在 [`bench/results/ane_4d_ab_m4.json`](bench/results/ane_4d_ab_m4.json) 和 [`bench/results/multilingual_4d_ab_m4.json`](bench/results/multilingual_4d_ab_m4.json)。`bge-small-en-v1.5-ane4d` 最高快 `1.595×`（`b1_s128` `99.56%` ops / `63.49%` cost，`0` GPU）；`ms-marco-minilm-l6-ane4d`（`45.82 MB`）最高快 `1.585×`（`99.12-99.23%` ops，`0` GPU）；`paraphrase-multilingual-minilm-ane4d`（`228.75 MB`）在 `1×256` 最高快 `1.614×`（`99.72-99.78%` ops，`0` GPU，`b8_s64` `3,333.3 emb/s`，`min_cos` `0.999988-0.999992`）。两款中文 4D 模型均已在 M4 导出并验证 0 GPU 算子：`bge-small-zh-v1.5-ane4d`（`46.73 MB`，`512-d`，`432/440` = `98.18%` ANE，`cos` `0.999982-0.999983`，`b1_s64` `0.623 ms` / `b8_s64` `1.591 ms`）与 `bge-reranker-base-ane4d`（`535.29 MB`，`1,801/1,805` = `99.78%` ANE，`r=1.000000`，`b1_s64` `3.002 ms` / `b8_s64` `9.435 ms`）。
6. Stateful 紧凑掩码（`valid_key_mask` + `intra_causal_mask`）把单次掩码缓冲从 `64 MiB` 压到 `576 KB`（缩小 `113.8×`）。4 阶段 `MLState` FP16 模型 `qwen3-embedding-0.6b-8k-fp16` 在 M4 上通过数值校验（`2048 tok` `cos=0.999723`，`4096 tok` `cos=0.999402`，`0` GPU 算子，`79.94%` ops / `86.91%` cost）。修复 `stateful_embedder.rs` 中的 `valid_key_mask` 偏移一行 bug 后，短文本对比 `qwen3-embedding-0.6b-int8` 的余弦相似度从 `0.035-0.281`（CPU 出现 NaN）恢复到 `min_cos=0.996006`、`mean_cos=0.998188`。`StatefulAneEmbedder` 现自动将 `<= 1024` token 的请求路由到同源静态分桶模型（[`bench/results/stateful_router_m4.json`](bench/results/stateful_router_m4.json)）：`10` tok 从 `1,036.08 ms` 降到 `12.27 ms`（快 `84.44×`，`cos=0.998574`），`106` tok 从 `1,065.48 ms` 降到 `12.46 ms`（快 `85.51×`，`cos=0.998266`），`507` tok 从 `1,044.03 ms` 降到 `80.39 ms`（快 `12.99×`，`cos=0.998387`），`883` tok 从 `2,124.70 ms` 降到 `231.52 ms`（快 `9.18×`，`cos=0.995839`）。到了 32K（`M/B=8` KV 块），`stage_0` 在 M4 `CPU_AND_NE` 上无论 FP16 还是 INT8 都会发生注意力汇塌缩（`ref_max=6526.9` 掉到 `1181.0`，`all_cos=0.9405`），所以 32K 权重没有发布。
7. 并发或被中断的 `MLComputePlan` 编译偶尔会在 macOS CoreML/E5RT 缓存里留下损坏的 `H16G.bundle/`（有 `weights/` 但 `analytics.mil` 缺失或为 0 字节），让后续审计一直报 `internal failure`，但正常推理不受影响。`crates/ane-coreml/src/audit.rs` 用 `AUDIT_LOCK` 串行化审计，并在重试前只清理损坏的审计 bundle，不碰正常推理缓存。

</details>

<details>
<summary>展开查看：HTTP 并发压测、IVF-Flat + mmap v2 扩展与语料基准</summary>

### HTTP 并发压测（[`bench/results/concurrency_m4.json`](bench/results/concurrency_m4.json)）

Release 构建（`target/release/ane-sidecar`，fat LTO + strip 后 `6.9 MB`），测 `POST /v1/embeddings`（`bge-small-en-v1.5-int8`，Rust HTTP/1.1 keep-alive + `TCP_NODELAY`，代码在 `crates/ane-server/tests/concurrency_bench.rs`）。自适应微批策略 `burst_active` 在空闲时 0 ms 直接发出，在 `in_flight > 0` 或 50 ms 内刚跑过合批时保持 `1.5 ms` 等待窗口：

| 并发度 | 吞吐量 | P50 延迟 | P95 延迟 | 批次数 | 平均批大小 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `c=1` | `1,490.9 req/s` | `0.64 ms` | `0.78 ms` | `128` | `1.00` |
| `c=8` | `1,588.9 req/s` | `4.02 ms` | `10.52 ms` | `17` | `7.53` |
| `c=16` | `2,249.7 req/s` | `6.92 ms` | `7.84 ms` | `16` | `8.00` |
| `c=32` | `2,196.2 req/s` | `13.75 ms` | `15.08 ms` | `16` | `8.00` |

后台每秒做一次 stale-while-revalidate 刷新，`/health` 和 `/v1/stats` 不会再因 TTL 过期卡住。keep-alive P50 从 `47-48 ms` 降到 `~0.16 ms`，跨原 1.5 s TTL 边界的 2.25 s 短连接测试最大延迟为 `3.37 ms` / `1.68 ms`，没有再出现 `46 ms` 尖刺。

Rerank 窗口裁剪加自适应候选池在 `tailguard` 10 条查询对比里，把 rerank 耗时从 `124.7 ms` 降到 `19.6 ms`（快 `6.37×`），端到端搜索从 `126.1 ms` 降到 `21.2 ms`（快 `5.94×`），输入 token 从 `7,307` 降到 `1,574`（缩减 `4.64×`），并配合置信度门控 RRF 融合避免负 logit 噪声拖累代码检索。`/v1/search` 的 `score` 无论开不开 rerank 都归一化到 `[0, 1]`，同时保留原始 `rrf_score` 和 `rerank_score`。

`serve`、`mcp`、`index`、`search` 检测到已安装 `bge-small-en-v1.5-ane4d` 或 `ms-marco-minilm-l6-ane4d` 时会自动优先选用（显式传参优先，没装时回退 3D 模型）。`serve --embed-model qwen3-embedding-0.6b-8k-fp16` 可以用 `POST /v1/embeddings` 调 8K Stateful `MLState` 模型，带单并发 `Mutex`、`max_batch=8`、单条 `256 KB` 上限和有界排队（`MAX_STATEFUL_HTTP_QUEUED=4`，满了返回 `HTTP 429`）；调用 `/v1/search` 会直接返回 `HTTP 400`。

### 流式建索引与 `IVF-Flat + mmap` v2

原始数据：[`bench/results/index_scale_m4.json`](bench/results/index_scale_m4.json)、[`bench/results/ivf_real_m4.json`](bench/results/ivf_real_m4.json)、[`bench/results/ivf_1m_m4.json`](bench/results/ivf_1m_m4.json)。

`index_workspace` 每满 64 个文件或 512 个 chunk 提交一次 SQLite 事务并清空内存缓冲、打印进度，靠 `blake3` 哈希支持崩溃后断点续传。`100,000` 条以内使用连续平铺 `f32` 向量矩阵，配合 Apple Accelerate `cblas_sgemv`（AMX/NEON）、无全量分配 Top-K 和先 `LIMIT` 再 `JOIN` 的 FTS5 子查询：

- `10,000 chunks`：`15.2 MB` DB / `14.6 MB` 缓存，纯向量 `p50 = 0.27 ms`（`p95 = 0.45 ms`），混合检索 `p50 = 0.73 ms`（`p95 = 1.71 ms`，原 `5.20 ms` / `2.71 ms`）
- `50,000 chunks`：`64.4 MB` DB / `73.2 MB` 缓存，纯向量 `p50 = 1.70 ms`（`p95 = 3.48 ms`），混合检索 `p50 = 3.28 ms`（`p95 = 5.66 ms`，原 `26.02 ms` / `13.22 ms`）
- `100,000 chunks`：`127.5 MB` DB / `146.5 MB` 缓存，纯向量 `p50 = 2.99 ms`（`p95 = 3.38 ms`），混合检索 `p50 = 6.25 ms`（`p95 = 6.67 ms`，原 `45.20 ms` / `26.73 ms`）

`IVF-Flat + mmap` v2 是纯 Rust 实现，零外部依赖（`ANEIVF01` FP16 格式，带 `db_generation` 头校验、原子 rename 和后台重建）。写入只递增 SQLite `index_generation`，不删 `.ivf`，也不在 `search()` 里同步重建；查询会跳过已删除行避免返回幽灵结果，FTS5 查询也不再持有向量和 IVF 锁。

- 真实代码流形（[`bench/results/ivf_real_m4.json`](bench/results/ivf_real_m4.json)，49,900 条真实 Python 块加 100 条留出查询，`K=256`，构建 `0.57 s`，占 `37.3 MB`）：`nprobe=16` 为 `p50=0.20 ms` / `p99=0.27 ms` / `Recall@10=0.9950`；`nprobe=24` 为 `p50=0.30 ms` / `p99=0.48 ms` / `Recall@10=0.9990`。实时删除校验中 `search_during_stale_ms=0.631`，零幽灵命中，后台重建随后同步了 `db_generation`。
- 100 万合成簇压测（[`bench/results/ivf_1m_m4.json`](bench/results/ivf_1m_m4.json)，紧致簇 `spread=0.06`，只测吞吐和内存，不算真实召回）：构建 `4.45 s`（落盘 `741.6 MB`，精确基线 `48.01 ms`）；`nprobe=24` 为 `p50=0.77 ms` / `p99=1.02 ms`。

`ane-sidecar serve --interactive` 用 RAII `ScopedThreadQos` 临时设置 `QOS_CLASS_UTILITY`（退出即恢复原线程优先级，避免影响 Tokio 阻塞线程池），并在 GPU 利用率 `>= 45%`、功耗 `>= 3.0 W` 或 `thermal >= Fair` 时把批大小锁到 1 并加入 `5 ms` 间隔（上限约 `166 emb/s`）。在热机 `n=15` 轮换测试里（`15 s` 预热，`thermal=fair`，独跑中位数 `1.022 TFLOPS`，均值 `0.991 ± 0.150`），`normal b=8` 的前台掉速是 `-12.54%`（配对均值 `-4.84%`，后台 `310.5 emb/s`），`--interactive` 是 `-14.51%`（配对均值 `-11.59%`，后台 `141.8 emb/s`）。在无风扇 M4 进入 `thermal=fair` 后，`--interactive` 的作用主要是限制后台吞吐和发热（[`bench/results/interactive_contention_m4.json`](bench/results/interactive_contention_m4.json)）。

每 slot 复用 `MLMultiArray` 和 `MLDictionaryFeatureProvider` 后，`bge-small-en-v1.5-ane4d` 的 `b1_s128` P50 从 `1.163 ms` 降到 `1.062 ms`（`0.0%` GPU / `0.01 W`），`ms-marco-minilm-l6-ane4d` 的 `b8_s128` P50 为 `3.180 ms`（`2,464.6 pairs/s`）。Embedding 和 Rerank 批量路径也都切换到了并行分词 `encode_batch_fast`，复用扁平 scratch 缓冲。

### 交替 `n=15` 基准、真实代码语料与排序一致性

完整表格和限制说明见 [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md#12-stage-5-credibility-evidence--tokenizer-truncation-fix-verified-on-m4)。

- 命令行基准套件（[`bench/results/cli_h2h_m4.json`](bench/results/cli_h2h_m4.json)，复现命令 `ane-sidecar bench --suite h2h --rounds 15 --out h2h_report.json`）：M4 上跑 `bge-small-en-v1.5-ane4d`，`ANE b=8 s=128` 为 `1,281.6 ± 23.8 emb/s`（单条 P50 `0.770 ms`，GPU 功耗 `0.12 W`，`99.6%` ANE 算子）；对比 `GPU b=1 s=128` 为 `100.2 ± 11.0 emb/s`（`2.39 W`），`CPU b=1 s=128` 为 `261.2 ± 11.8 emb/s`。
- 512 段真实代码语料（[`bench/results/stage5_h2h_m4.json`](bench/results/stage5_h2h_m4.json)，`p50=319` tokens，`http_prompt_tokens_first_8_chunks: 2351`，`executed_kernel_dispatches: {'b8_s512': 232, 'b1_s256': 220, 'b4_s512': 8, 'b8_s256': 4}`）：
  - 动态/分桶 `<=512`（`b=8`，已带 `b4_s512` / `b8_s512` 内核）：`ane-sidecar` HTTP ANE 4D FP16 为 `91.9 ± 20.2 emb/s`（GPU `0.27 W`），PyTorch MPS FP16 为 `33.9 ± 12.0 emb/s`（GPU `3.45 W`，ANE 快 `2.71×` 且 GPU 功耗低 `12.8×`），FastEmbed ONNX CPU 为 `8.3-10.4 emb/s`（ANE 快 `8.84×-11.07×`）。绝对值受当时同机负载影响偏低，但相对倍率稳定。
  - 固定 `s=128` 对照组：ANE 4D FP16 `b=8` 为 `772.6 ± 308.6 emb/s`（GPU `0.28 W`），PyTorch MPS 为 `122.2 ± 26.8 emb/s`（`3.33 W`），FastEmbed ONNX CPU 为 `27.4-29.6 emb/s`。
- 内部 CoreML 对 FP32 排序一致性回归（[`bench/results/retrieval_quality_m4.json`](bench/results/retrieval_quality_m4.json)）。这是自建回归集，不是公开 MTEB/BEIR 榜单，没有出现 `|ΔnDCG@10| > 0.01` 的项：
  - Track A（自建英文，25×150，`bge-small-en-v1.5`）：FP32 `0.7329`，3D/4D FP16 `0.7325`（`Δ=-0.0004`），W8A16 INT8 `0.7291`（`Δ=-0.0038`）。
  - Track B（自建中英，20×100，实时 HTTP 对比见 [`bench/results/zh_retrieval_m4.json`](bench/results/zh_retrieval_m4.json)）：`paraphrase-multilingual-minilm-ane4d` 为 `0.2430`（`MRR@10=0.3780`，`Recall@10=0.3000`）；`bge-small-zh-v1.5-ane4d` 为 `0.4147`（`MRR@10=0.6700`，`Recall@10=0.4125`，总耗时 `75.8 ms`）；`bge-small-zh-v1.5-ane4d` + `bge-reranker-base-ane4d` 提升到 `0.5018`（`MRR@10=0.8217`，`Recall@10=0.4625`）；`qwen3-embedding-0.6b-int8` 稠密检索达到 `0.8623`（`MRR@10=1.0000`，`Recall@10=0.8000`，总耗时 `1,426.7 ms`）。若直接用较小的 `bge-reranker-base-ane4d` 覆盖 Qwen3 排序会降到 `0.7624`，因此这套数据上 Qwen3 单独用更好。
  - Track C（真实 `crates/`，20 查询，940 chunks / 32 文件）：稠密 FP32 `0.8843`，稠密 4D FP16 `0.8843`（`Δ=+0.0000`），稠密 INT8 `0.8796`（`Δ=-0.0047`），Rust 在线混合检索加精排 `0.8903`（`MRR@10=0.9500`，20 条样本上 `±0.006` 没有统计显著性）。
- 分词器截断修复：审计发现 `bge-small-en-v1.5-ane4d/tokenizer.json` 残余了转换期写入的 `truncation` 和 `Fixed` padding，会把超过 128 token 的输入静默截断。`ane-engine` 加载时和 `converter/ane_4d_pass.py` 保存前现在都会把它们清掉。
- 建索引与混合检索调优（[`bench/results/chunker_ab_m4.json`](bench/results/chunker_ab_m4.json)、[`bench/results/index_scale_m4.json`](bench/results/index_scale_m4.json)）：
  - FTS5 加停用词过滤以及 `AND` 优先回退 `OR` 后，10 万条混合检索 P50 从 `26.73 ms` 降到 `6.25 ms`（快 `4.28×`，比最初的 `45.20 ms` 快 `7.2×`）。
  - 在真实 `crates/` 上对比了 `1400`、`820`、`460` 三档分块长度后，把 `balanced_820`（`600 / 820` 字符）设为了默认值。全库建索引从 `25.57 s` 降到 `15.32 s`（快 `1.67×`，`>256` token 块占比从 `84.3%` 降到 `19.2%`），`nDCG@10` 从 `0.8718` 升到 `0.8818`（`+0.0100`），`Recall@10` 从 `0.8750` 升到 `0.9000`（`+0.0250`）。激进档 `460` 耗时差不多（`15.27 s`），但 `nDCG@10` 掉到 `0.8519`。
  - `vector_cache` 写入改为原地更新内存墓碑与增量缓冲（累计 `>= 2,000` 才压缩），避免 `--watch` 触发全量重载。三阶段计时显示 `embed_ms` 占 `99.2%`（`5,352.9 / 5,393.7 ms`），`sqlite_commit_ms` 只有 `0.4%`（`23.4 ms`），目前没必要再拆异步写库流水线。

</details>

<details>
<summary>展开查看：源码构建、离线转模型与 Homebrew</summary>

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

Homebrew Formula 在 [`packaging/homebrew/ane-sidecar.rb`](packaging/homebrew/ane-sidecar.rb)，内置 `service do`，可以用 `brew services start ane-sidecar` 托管。

</details>

## IDE 与 Agent 集成

### 共享守护进程与轻量 MCP 代理

`ane-sidecar mcp` 默认以轻量 stdio 代理模式运行，通过仅限当前用户的 `0600` Unix Domain Socket `~/.ane-sidecar/daemon.sock` 连接本地共享守护进程（可用 `--daemon-sock <path>` 或 `ANE_SIDECAR_DAEMON_SOCK` 修改路径）。后台还没有守护进程时，代理会先拿跨进程锁 `daemon.lock` 再拉起一个进程并自动回退可用端口，同时写入仅当前用户可读的 `daemon.json` 元数据；守护进程重启后代理会自动重连并重新注册工作区。多个 IDE 窗口和 Agent 会话共用同一份模型内存、缓存的 `IndexStore` 与 `MemoryStore`、微批调度队列，以及通过 `ane/register_workspace`（仅限 UDS）注册的多工作区文件监听。可用 `ane-sidecar daemon status|stop|restart` 管理后台进程，用 `ane-sidecar register-workspace <dir>` 供 hook 零 Python 调用；需要单进程隔离运行时传 `--standalone` 或设置 `ANE_SIDECAR_MCP_STANDALONE=1`。

### 在 Agent Harness 中高效调用

只把 MCP 接上去还不够。在系统提示词、`AGENTS.md` / `CLAUDE.md` 或会话 hook 里约定调用时机，才能把检索、降噪、上下文组装和记忆召回从昂贵的大模型循环里剥离出来，放到本地 ANE 上处理。这对 Harness 主要有六个实际好处：

- `ane_pack_context` 减少多轮探索调用，提高上下文信噪比。面对陌生模块时，一次调用就在本地完成混合检索、相邻片段合并、磁盘精确行号回读，并把代码和相关项目记忆严格限制在 `max_tokens` 内，替代反复 `grep` 和整文件盲读。
- `ane_rerank` 和 `POST /v1/rerank` 在 ANE 上以毫秒级成本对文档、Issue、日志或网页等外部候选做本地精排，只把最相关的几条送进大模型，省掉输入 token 并减少长上下文干扰。
- `ane_remember` 和 `ane_recall` 通过本地 `~/.ane-sidecar/memories.db` 在 Antigravity、WorkBuddy、Codex 和 VS Code 之间共享经验，按当前任务语义按需召回，避免把所有规则不断堆进静态系统提示词。
- `ane_find_similar` 能找出变量名和写法不同、但语义相似的代码，regex 很难覆盖这类场景，适合写新函数前查重以及修 Bug 时排查漏改的平行分支。
- 多个 IDE 窗口和并发子 Agent 通过 `~/.ane-sidecar/daemon.sock` 复用同一个常驻守护进程、模型内存和文件监听，同时 ANE 推理（`0` GPU 算子，GPU 功耗 `0.12` 到 `0.41 W`）不和 Ollama、MLX 等本地大模型抢 Metal GPU。
- `ane_search_images` 用按需懒加载的 CLIP 先从本地目录筛出相关截图或设计稿，避免把整个目录的图片都喂给视觉模型。

查精确符号名、配置键或全部字面引用时，继续用 `rg` 最快最准。`ane-sidecar` 负责补上概念检索、预算内打包、精排降噪、相似代码和跨 Agent 记忆这一层。

| 任务阶段 | 建议调用 | 作用 |
| :--- | :--- | :--- |
| 任务起手或陌生模块 | `ane_pack_context(query, max_tokens=4000, include_memories=true)` | 用一次调用替代多轮 `grep` 和整文件读取，返回合并去重、从磁盘回读原文的代码片段和相关项目记忆，并严格限制在 `max_tokens` 内。 |
| 范围检索或变更审查 | `ane_search(query, path_glob=..., lang=..., git_modified_only=true)` | 把混合向量、BM25 和 ANE 精排结果限定在指定目录、语言或未提交的 git 改动文件里。已知精确符号名时继续用 `rg`。 |
| 写新函数前或排查同类 Bug | `ane_find_similar(file, start_line, end_line, exclude_same_file=true)` | 找出仓库里可复用的已有工具函数，以及可能需要同步修复的相似实现。 |
| 过滤外部噪声候选 | `ane_rerank(query, documents, top_n=5)` 或 `POST /v1/rerank` | 在自建 Harness 中先用 ANE 给网页、文档或 Issue 候选重排打分，只把高相关片段送进大模型上下文。 |
| 复杂任务收尾 | `ane_remember(content, scope="project", tags=[...], source=...)` | 沉淀踩坑记录、架构决策和仓库约定，供 Antigravity、WorkBuddy、Codex、VS Code 后续复用；过期条目用 `ane_forget` 清理，保持 `ane_recall` 准确。 |
| 查找截图或设计稿 | `ane_search_images(query, dir)` | 通过按需懒加载的 CLIP 搜索本地图片，避免把目录里的每张图都送给视觉模型。 |

可以把下面这段规则放到 Claude Code、Codex、Cursor、Windsurf 或自建 Harness 的 `AGENTS.md`、`CLAUDE.md` 或系统提示词中（与 [`plugins/ane-sidecar/rules/AGENTS.md`](plugins/ane-sidecar/rules/AGENTS.md) 保持一致）：

```markdown
当 `ane-sidecar` MCP 工具可用时：
- 面对概念性、架构性或跨文件问题，优先调用 `ane_pack_context`（带 token 预算）或 `ane_search`（带 `path_glob`、`lang`、`git_modified_only` 过滤），再决定是否精读具体文件，避免大范围 `grep` 循环和整文件盲读。
- 已经知道精确符号名时，继续直接用 `rg`。
- 开始复杂任务前调用 `ane_recall` 读取其他 Agent 保存的经验；完成后调用 `ane_remember` 记录值得跨会话复用的决策、坑点和约定。
- 新增辅助函数前先用 `ane_find_similar` 检查仓库里是否已有相似实现。
```

执行 `ane-sidecar install-skill --client all` 或 `ane-sidecar install-plugin` 会自动安装同类规则。如果是自研 Agent Harness，可以直接拉起 `ane-sidecar mcp`（走 stdio 共享 `~/.ane-sidecar/daemon.sock`），也可以直连 `~/.ane-sidecar/daemon.sock` 发换行分隔 JSON-RPC（在会话启动时先发 `ane/register_workspace` 预热索引，参考 `plugins/ane-sidecar/scripts/session_register.sh` 和 `editors/vscode/src/udsClient.js`），或者直接请求本地 HTTP 接口 `POST /v1/search`、`POST /v1/rerank`、`POST /v1/embeddings`。

### MCP 工具列表（11 个）

| 工具 | 用途与主要参数 |
| :--- | :--- |
| `ane_search` | 混合向量、FTS5 BM25 和 ANE 精排检索（`query`、`path`、`top_k`、`use_rerank`、`path_glob`、`lang`、`git_modified_only`）。 |
| `ane_pack_context` | 按相关性检索并合并相邻代码段，从磁盘回读原文，按 `max_tokens`（默认 `4000`，范围 `256` 到 `32000`）打包输出。支持 `path_glob`、`lang`、`git_modified_only`、`use_rerank`；`include_memories` 会预留最多 15% 预算给共享记忆。 |
| `ane_remember` | 写入跨 Agent 共享的本地语义记忆（`content`、`scope` 默认 `project` 或 `global`、`tags`、`source`）。 |
| `ane_recall` | 用混合向量、BM25、时间新鲜度加权和可选 ANE 精排检索共享记忆（`query`、`scope`、`tags`、`top_k`、`use_rerank`）。 |
| `ane_forget` | 按 `id`、`scope`、`tag` 或 `older_than_days` 删除记忆；不带过滤条件清空全部时必须显式传 `confirm_all: true`。 |
| `ane_find_similar` | 根据给定文件和行号范围查找语义相近的代码块（`file`、`start_line`、`end_line`、`path`、`top_k`、`exclude_same_file`、`path_glob`、`lang`）。 |
| `ane_search_images` | 在指定目录 `dir` 下做文搜图（`query`、`dir`、`top_k`、`model` 默认 `clip-vit-base-patch32`），首次调用时按需懒加载 CLIP。 |
| `ane_index_path` | 在 ANE 上增量索引指定本地目录（`path`）。 |
| `ane_rerank` | 用 ANE 交叉编码器对候选文档重排打分（`query`、`documents`、`top_n`）。 |
| `ane_status` | 返回已加载模型、`MLComputePlan` ANE 占比、实时 GPU 利用率、监听工作区、索引条数和记忆条数。 |
| `ane_audit` | 返回已加载 Embedding 与 Reranker 模型的缓存或实时 `MLComputePlan` JSON。 |

### 跨 Agent 共享本地语义记忆

`ane_remember`、`ane_recall` 和 `ane_forget` 共用本地 SQLite WAL 数据库 `~/.ane-sidecar/memories.db`（可用 `ANE_SIDECAR_MEMORY_DB` 覆盖），内置 FTS5 全文索引和 `f16` 向量存储。Antigravity、WorkBuddy、Codex 和 VS Code 可以读写同一批 `project` 或 `global` 记忆，数据留在本机。内容完全相同的记忆写入时会自动合并标签；切换 Embedding 模型后，库内已有记忆会自动重新嵌入。

### 各客户端配置

```bash
# 为已安装的客户端写入 MCP 配置（支持 antigravity/agy、workbuddy/wb、codex、vscode/vs-code、claude-code、cursor、trae、all）
ane-sidecar install-mcp --client all --workspace . --dry-run
ane-sidecar install-mcp --client all --workspace .

# 安装共享 SKILL.md 到 Antigravity、WorkBuddy 和 Codex
ane-sidecar install-skill --client all

# 安装 Antigravity 原生 Plugin（包含 plugin.json、mcp_config.json、hooks.json、rules/AGENTS.md、skills/ane-sidecar/SKILL.md）
ane-sidecar install-plugin --workspace .
```

`install-mcp` 会把 Antigravity 写到 `~/.gemini/config/mcp_config.json`，把 WorkBuddy 写到 `~/.workbuddy-ai/mcp.json`，向 Codex 的 `~/.codex/config.toml` 合并 `[mcp_servers.ane-sidecar]`，向 VS Code 的 `.vscode/mcp.json` 合并 `"servers"` 与 `"type": "stdio"`。手动配置模板放在 [`examples/`](examples/)。

Antigravity 原生 Plugin 源码在 [`plugins/ane-sidecar/`](plugins/ane-sidecar/)，其中的 `SessionStart` hook 会执行 `scripts/session_register.sh`，在会话启动时把当前工作区注册到共享守护进程。

零外部依赖的 VS Code 扩展在 [`editors/vscode/`](editors/vscode/README.md)。它直连 `~/.ane-sidecar/daemon.sock`，在状态栏显示 ANE 算子占比、GPU 功耗、监听工作区数、索引块数和记忆数，并提供 Semantic Search、Pack Context to Clipboard、Find Similar Code（选中代码时也会出现在右键菜单）、Recall/Remember Shared Memory、Open Web Dashboard、Show MLComputePlan Audit 和 Start Shared Daemon 命令。

## HTTP 接口（`http://127.0.0.1:8765`）

| 路由 | 用途 |
| :--- | :--- |
| `GET /` · `GET /dashboard` | 内嵌深色模式监控和检索页面（无外部依赖） |
| `POST /v1/embeddings` | 兼容 OpenAI SDK（字符串或数组、`dimensions` 截断、`float` 或 `base64`） |
| `POST /v1/rerank` | 兼容 Cohere / Jina 的 ANE 精排接口 |
| `POST /v1/search` | `f16` 向量、FTS5 BM25、RRF 与 ANE 精排混合检索 |
| `POST /mcp` | 可选 Streamable HTTP JSON-RPC 2.0 MCP（默认关闭，需 `--enable-http-mcp --auth-token <token>`） |
| `GET /v1/ane/audit` | 实时 `MLComputePlan` JSON 审计报告 |
| `GET /v1/stats` · `GET /health` | 请求数、Token、延迟、GPU 利用率与实时 `IOReport` GPU 功耗 |

### 默认安全策略

服务默认只绑定 `127.0.0.1:8765`，启用 localhost CORS 和 `Host` 校验。共享 MCP 守护进程的 Unix Domain Socket（`~/.ane-sidecar/daemon.sock`）权限固定为 `0600`，控制方法 `ane/register_workspace` 只允许通过该 socket 调用（HTTP `POST /mcp` 会返回 `-32601`）。传 `--allow-root <dir>` 可以把 `/v1/search` 和 MCP 文件工具（`ane_search`、`ane_pack_context`、`ane_find_similar`、`ane_search_images`、`ane_index_path`）限制在指定目录里。stdio MCP（`ane-sidecar mcp`）始终开启；HTTP `POST /mcp` 默认关闭，需要显式传入 `--enable-http-mcp --auth-token <token>` 才会打开。`ane-sidecar pull` 会自动校验 `SHA256SUMS.txt`；自定义 `--url` 如果没传 `--sha256 <hex>`，必须显式加上 `--allow-unverified`。

## 更多文档

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：crate 结构、Mermaid 数据流、锁不变量与 handle pool
- [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md)：M4 ANE 问题与修复记录
- [`docs/MODELS.md`](docs/MODELS.md)：模型预设、FP16 与 W8A16 对比、自定义 HF 转换
- [`plugins/ane-sidecar/`](plugins/ane-sidecar/)：Antigravity 原生 Plugin（MCP 配置、`SessionStart` hook、规则和 Skill）
- [`editors/vscode/README.md`](editors/vscode/README.md)：零依赖 VS Code 扩展说明
- [`examples/`](examples/)：OpenAI Python SDK、LangChain、LlamaIndex、MCP 配置模板（`vscode_mcp.json`、`codex_mcp.toml`、`antigravity_workbuddy_mcp.json`、`cursor_mcp.json`、`claude_code_mcp.json`）和 `curl_demo.sh`
- [`CONTRIBUTING.md`](CONTRIBUTING.md) 和 [`SECURITY.md`](SECURITY.md)

## 开源协议

MIT，详见 [`LICENSE`](LICENSE)。
