<p align="center">
  <img src="assets/hero-banner.svg" alt="ANE-Sidecar：面向编码 Agent 的 Apple 神经引擎本地检索层" width="100%" />
</p>

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <a href="https://github.com/BGBGBGPHD/ane-sidecar/releases/tag/v0.2.0"><img alt="Release" src="https://img.shields.io/badge/release-v0.2.0-0f172a" /></a>
  <a href="https://github.com/BGBGBGPHD/ane-sidecar/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/BGBGBGPHD/ane-sidecar/actions/workflows/ci.yml/badge.svg" /></a>
  <img alt="Works with" src="https://img.shields.io/badge/works%20with-Antigravity%20%C2%B7%20WorkBuddy%20%C2%B7%20Codex%20%C2%B7%20VS%20Code%20%C2%B7%20Claude%20Code%20%C2%B7%20Cursor-7c3aed" />
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon%20(arm64)-0f172a?logo=apple&logoColor=white" />
  <img alt="License" src="https://img.shields.io/badge/license-MIT-10b981" />
  <img alt="CoreML" src="https://img.shields.io/badge/CoreML-公开%20API-38bdf8" />
  <img alt="Xcode" src="https://img.shields.io/badge/Xcode-无需安装-6366f1" />
  <img alt="GPU Ops" src="https://img.shields.io/badge/MLComputePlan-0%20GPU%20算子-059669" />
</p>

`ane-sidecar` 是面向 Apple Silicon 编码 Agent 的本地检索、精排与跨 Agent 记忆层。单个 Rust 守护进程在 Apple Neural Engine（ANE）上同时提供 11 个工具的共享 MCP 服务（支持按 token 预算打包的 `ane_pack_context`、跨 Agent 共享语义记忆和 `0600` Unix Socket 多窗口复用）以及兼容 OpenAI 的 HTTP 接口（`/v1/embeddings`、`/v1/rerank`、`/v1/search`），把 Metal GPU 留给本地大模型、渲染或游戏。

- 运行时不依赖 Xcode 也不依赖 Python，单二进制安装，拉取已校验模型包后可完全离线运行。
- `MLComputePlan` 审计在已发布模型上报告 `0` 个 GPU 算子：默认英文 4D 栈最高达 `99.56%` ANE 算子（`bge-small-en-v1.5-ane4d`），中文与多语言 4D 模型最高达 `99.78%`（`bge-reranker-base-ane4d`、`paraphrase-multilingual-minilm-ane4d`）。
- 可选的免 sudo `libIOReport.dylib` 采样显示 ANE 推理时 GPU 功耗在 `0.12` 到 `0.41 W` 之间（Metal GPU 模式为 `2.4` 到 `5.2 W`），可用 `ANE_SIDECAR_DISABLE_IOREPORT=1` 或 `--no-default-features` 关闭。

<p align="center">
  <img src="assets/dashboard-preview.png" alt="ANE-Sidecar 实时监控面板：MLComputePlan ANE 占比、GPU 功耗与检索遥测" width="100%" />
</p>

> `bge-small-en-v1.5*` 仅支持英文。中文检索请加 `--zh`（`bge-small-zh-v1.5-ane4d` + `bge-reranker-base-ane4d`），追求最高中文精度可选 `qwen3-embedding-0.6b-int8`。

## 30 秒上手

在 Apple Silicon Mac 上运行，不需要装 Rust、Python 或 Xcode。

### 1. 安装

```bash
# Homebrew Tap（预编译 arm64 二进制）
brew tap BGBGBGPHD/ane-sidecar && brew install ane-sidecar

# 或者独立安装脚本（英文 4D ANE 默认模型，约 115 MB）
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh

# 中文 4D 检索组合（bge-small-zh-v1.5-ane4d + bge-reranker-base-ane4d）
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh -s -- --zh
```

安装脚本会自动挑选最新的正式 semver Release（`vX.Y.Z`），也可以通过 `--version v0.2.0` 或 `ANE_SIDECAR_VERSION=v0.2.0` 固定版本。

### 2. 进入项目目录再启动

先 `cd` 到你要检索的项目文件夹，再运行 `up`：

```bash
cd /path/to/your/project

# 自动补齐缺失的 4D 模型、索引并监听当前目录、启动 API 并打开 Dashboard
ane-sidecar up --open

# 中文 4D 检索组合
ane-sidecar up --zh --open

# 轻量 W8A16 INT8 模式（适合 8 GB Mac）
ane-sidecar up --int8 --open
```

如果直接在 `$HOME` 或 `/` 下不带路径参数执行 `ane-sidecar up`，程序会跳过自动建索引以防扫遍整个家目录。

### 3. 接入方式

| 场景 | 命令或代码 |
| :--- | :--- |
| Antigravity、WorkBuddy、Codex、VS Code、Claude Code、Cursor、Trae（MCP） | `ane-sidecar install-mcp --client all --workspace .` |
| Antigravity、WorkBuddy、Codex 共享 Skill（`SKILL.md`） | `ane-sidecar install-skill --client all` |
| Antigravity 原生 Plugin（MCP + Skill + Rules + `SessionStart` Hook） | `ane-sidecar install-plugin --workspace .` |
| VS Code 轻量扩展（零外部依赖） | `code --extensionDevelopmentPath=editors/vscode`（[说明](editors/vscode/README.md)） |
| OpenAI Python SDK | `OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local").embeddings.create(model="bge-small-en-v1.5-ane4d", input="hello")` |
| 命令行检索、监控、审计 | `ane-sidecar search "MLComputePlan" --path .`、`ane-sidecar top`、`ane-sidecar audit` |

`ane-sidecar pull` 和 `ane-sidecar up` 默认从 GitHub Releases 的 `models-v1` 下载预转换模型包并校验 `SHA256SUMS.txt`。需要切换镜像可以设置 `ANE_SIDECAR_MODEL_BASE_URL`，也可以用 `--repo <hf-org/repo>` 或 `--url <tarball> --sha256 <hex>` 指定来源。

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

执行 `ane-sidecar install-skill --client all` 或 `ane-sidecar install-plugin` 会自动安装同类规则。自研 Agent Harness 可以拉起 `ane-sidecar mcp`（走 stdio 共享 `~/.ane-sidecar/daemon.sock`），也可以直连 `~/.ane-sidecar/daemon.sock` 发换行分隔 JSON-RPC（在会话启动时先发 `ane/register_workspace` 预热索引，参考 `plugins/ane-sidecar/scripts/session_register.sh` 和 `editors/vscode/src/udsClient.js`），或者直接请求本地 HTTP 接口 `POST /v1/search`、`POST /v1/rerank`、`POST /v1/embeddings`。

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
| `ane_status` | 返回已加载模型、`MLComputePlan` ANE 占比、实时 GPU 利用率、监听工作区、索引条数、记忆条数及实际 `dashboard_url`。 |
| `ane_audit` | 返回已加载 Embedding 与 Reranker 模型的缓存或实时 `MLComputePlan` JSON。 |

### 跨 Agent 共享本地语义记忆

`ane_remember`、`ane_recall` 和 `ane_forget` 共用本地 SQLite WAL 数据库 `~/.ane-sidecar/memories.db`（可用 `ANE_SIDECAR_MEMORY_DB` 覆盖），内置 FTS5 全文索引和 `f16` 向量存储。Antigravity、WorkBuddy、Codex 和 VS Code 可以读写同一批 `project` 或 `global` 记忆，数据留在本机。内容完全相同的记忆写入时会自动合并标签，高相似度新条目会附带 `near_duplicate` 提示（`>= 0.94`），切换 Embedding 模型后已有记忆会自动原地重嵌入。

### 各客户端配置

```bash
# 为已安装的客户端写入 MCP 配置（antigravity/agy、workbuddy/wb、codex、vscode/vs-code、claude-code、cursor、trae、all）
ane-sidecar install-mcp --client all --workspace . --dry-run
ane-sidecar install-mcp --client all --workspace .

# 安装共享 SKILL.md 到 Antigravity、WorkBuddy 和 Codex
ane-sidecar install-skill --client all

# 安装 Antigravity 原生 Plugin（包含 plugin.json、mcp_config.json、hooks.json、rules/AGENTS.md、skills/ane-sidecar/SKILL.md）
ane-sidecar install-plugin --workspace .
```

`install-mcp` 会把 Antigravity 写到 `~/.gemini/config/mcp_config.json`，把 WorkBuddy 写到 `~/.workbuddy-ai/mcp.json`，向 Codex 的 `~/.codex/config.toml` 合并 `[mcp_servers.ane-sidecar]`，向 VS Code 的 `.vscode/mcp.json` 合并 `"servers"` 与 `"type": "stdio"`。手动配置模板放在 [`examples/`](examples/)。

Antigravity 原生 Plugin 在 [`plugins/ane-sidecar/`](plugins/ane-sidecar/)，其 `SessionStart` hook 直接调用 `ane-sidecar register-workspace`（零 Python）。零依赖 VS Code 扩展在 [`editors/vscode/`](editors/vscode/README.md)，支持多根工作区、状态栏遥测、动态 Dashboard 地址发现以及检索、打包上下文、查重和共享记忆命令。

## Apple M4 实测摘要

![ANE-Sidecar Apple M4 真机实测对比](assets/benchmark-m4.svg)

测试机是 Apple M4（16 GB，macOS 27.2 `26B123`）。完整表格、方法说明、并发抢占、Ollama 对比、排序一致性回归及原始 JSON 链接均已整理到 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

| 场景 | 实测结果 | GPU 功耗 | ANE 算子占比 |
| :--- | :--- | :---: | :---: |
| `bge-small-en-v1.5-ane4d`（默认英文，`b=8, s=128`） | `1,281.6 ± 23.8 emb/s`（单条 P50 `0.770 ms`） | `0.12 W` | `99.56%`（`0` GPU） |
| `ms-marco-minilm-l6-ane4d`（默认英文精排，`b=8, s=128`） | `2,464.6 pairs/s`（批 P50 `3.180 ms`） | `0.24 W` | `99.12%`（`0` GPU） |
| `bge-small-zh-v1.5-ane4d` + `bge-reranker-base-ane4d`（中文栈） | `b8_s64` 约 `5,028 emb/s`；Track B `nDCG@10 = 0.5018` | `0.24-0.36 W` | `98.18%` / `99.78%`（`0` GPU） |
| HTTP `POST /v1/embeddings`（`bge-small-en-v1.5-int8`，`c=16`） | `2,249.7 req/s`（P50 `6.92 ms`） | `0.27 W` | `96.43%`（`0` GPU） |
| 10 万条混合检索（`cblas_sgemv` + FTS5） | P50 `6.25 ms`（纯向量 `2.99 ms`） | - | - |
| 5 万条真实代码 `IVF-Flat + mmap` v2（`nprobe=24`） | P50 `0.30 ms` / P99 `0.48 ms`（`Recall@10 = 0.9990`） | - | - |
| 并发 Metal GPU 矩阵乘掉速（`b=1` ANE 对比 GPU） | `-7.0%` 对比 `-17.3%`（后台吞吐快 `3.49×`） | - | - |

## 与现有项目的关系（Prior art）

静态 shape、4D channels-first `Conv2d`（`ml-ane-transformers`）以及 CPU 查表等手法都是 CoreML 社区的成熟做法，`ANERun`、`eeANE`、`embed-ane` 和 `ANEMLL` 也已经把单个模型搬上了 Apple Neural Engine。`ane-sidecar` 侧重于工程整合：用一个零 Python、零 Xcode 的 Rust 守护进程把 4D ANE Embedding/Rerank、SQLite FTS5 加 Accelerate/`IVF-Flat` v2 混合检索、带 `ane_pack_context` 和跨 Agent 共享记忆的 `0600` UDS MCP 服务、实时 `MLComputePlan` 审计以及免 sudo `libIOReport` 功耗采样收拢在一起。完整对比见 [`docs/ARCHITECTURE.md#3-side-by-side-comparison`](docs/ARCHITECTURE.md#3-side-by-side-comparison)。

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

## 更多文档

- [项目主页](https://bgbgbgphd.github.io/ane-sidecar/)
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)：Apple M4 完整基准表、并发抢占、扩展性与排序一致性
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：crate 结构、Mermaid 数据流、锁不变量、handle pool 与横向对比
- [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md)：M4 ANE 问题与修复记录
- [`docs/MODELS.md`](docs/MODELS.md)：模型预设、FP16 与 W8A16 对比、自定义 HF 转换
- [`plugins/ane-sidecar/`](plugins/ane-sidecar/)：Antigravity 原生 Plugin（MCP 配置、`SessionStart` hook、规则和 Skill）
- [`editors/vscode/README.md`](editors/vscode/README.md)：零依赖 VS Code 扩展说明
- [`examples/`](examples/)：OpenAI Python SDK、LangChain、LlamaIndex、MCP 配置模板（`vscode_mcp.json`、`codex_mcp.toml`、`antigravity_workbuddy_mcp.json`、`cursor_mcp.json`、`claude_code_mcp.json`）和 `curl_demo.sh`
- [`CONTRIBUTING.md`](CONTRIBUTING.md) 和 [`SECURITY.md`](SECURITY.md)

## 开源协议

MIT，详见 [`LICENSE`](LICENSE)。
