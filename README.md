# 超图规则推理专家系统（VDH）

> 这是按**当前代码和命令行**重写的 README。旧 README 里很多描述属于早期版本，只保留在 `报告-NLP后处理与评估.md`、`和GPT对话*.md` 等历史文档里，不要再把那些命令当成现在的入口。

这个项目把 5 份 AHA/ACC 心血管指南（房颤、高血压、心衰、慢性冠心病、急性冠脉综合征）编译成可验证的规则知识，并做两类对比评测：

1. **图谱构建质量评测**：`judge-eval`，看各系统“表示出来的知识”是否可追溯、是否有上下文许可、冲突能否消解、有没有安全出口。
2. **推理性能评测**：`基准推理` + `基准评测`，看各系统回答疑难临床问题时是否正确、可执行、有审计链。

现在参与对比的系统有：

| 系统 id | 含义 |
|---|---|
| `vdh` / `agent` / `agent_base` | 我们的 VDH-Low 及两个 Agent 消融版本 |
| `cpgprompt` | CPGPrompt 决策树遍历 |
| `nice2asp` | NICE2ASP：facts + ASP 规则 + clingo |
| `graphrag_local` | GraphRAG local 检索上下文 |
| `lightrag_local` | LightRAG local 检索上下文 |
| `hypergraphrag` | HyperGraphRAG 官方 hybrid 检索上下文 |
| `naive_rag` | Naive RAG：BGE-M3 向量召回 + BGE Reranker 重排 |

其中 judge-eval 使用 `agent` / `agent_base` 两个 VDH 变体，基准推理使用统一的 `vdh`。

---

## 1. 环境准备

Python 版本建议 3.12+。先安装 `pyproject.toml` 里声明的基础依赖：

```powershell
python -m pip install -e .
```

`pyproject.toml` 目前只声明了 `requests / neo4j / tqdm / hypergraph-db`。如果环境里还没有 LangChain 相关依赖，额外安装：

```powershell
python -m pip install langchain langchain-core langchain-text-splitters networkx tiktoken numpy
```

其中 `langchain` 用于 Naive RAG 的切块和 `InMemoryVectorStore`，`networkx` 用于 graphml 读取与可视化，`tiktoken` 用于切块 token 计数。

密钥和端点都放项目根目录 `.env`。**不要把 `.env` 提交到 git**。下面只列字段名，不列真实值。

### VDH / 本地模型

```dotenv
local_api_base=http://127.0.0.1:8888/v1
local_api_key=...
local_api_model=...
reasoning_effort=low

decision_provider=ollama
ollama_decision_model=d3:9b
local_ollama_base=http://localhost:11434
```

### 远程 Unsloth（可和本地组成双端点池）

```dotenv
remote_api_base=http://127.0.0.1:18888/v1
remote_api_key=...
remote_model_name=...
remote_reasoning_effort=low

local_llm_workers=4
remote_llm_workers=0
```

`local_llm_workers=0` 会关闭本地端点；`remote_llm_workers=0` 会关闭远程端点。显式使用 `dual` 时，如果某一端为 0，代码会至少给它 1 路，避免“假双端”。

### SiliconFlow：BGE-M3 embedding 和 BGE Reranker

```dotenv
siliconflow_api_base=https://api.siliconflow.cn/v1/rerank
siliconflow_api_key=...
siliconflow_model_name=BAAI/bge-reranker-v2-m3
siliconflow_embedding_name=BAAI/bge-m3
```

BGE-M3 的官方限制是 RPM 2000 / TPM 500000。项目默认把本地限流设在 1200 RPM / 420000 TPM，留安全余量，避免 429 退避。

### 讯飞 MaaS：基准推理生成模型

```dotenv
XUNFEI_LLM_API_URL=...
XUNFEI_LLM_API_KEY=...
XUNFEI_LLM_MODEL=spark-x2.6
```

基准推理里**非 VDH 系统**默认用这个模型。VDH 的 Head/Tail 由 `--vdh-provider` 单独控制，当前 CLI 默认值是 `unsloth`；如果要复现“所有系统统一 Spark X2.6”的主表口径，请显式传 `--vdh-provider xunfei`，或把 `.env` 的 `vdh_low_llm_provider` 改成 `xunfei`。HyperGraphRAG 建图脚本当前默认也读取 `spark-x2.6`；早期产物可能由 `spark-x2.6-4b` 生成，以各工作区里的 `构建摘要.json` 为准。

### Neo4j

```dotenv
NEO4J_PASSWORD=...
```

`export` 默认只写本地文件，不会写 Neo4j；只有 `export --upload` 或 `upload` 才写库。

---

## 2. 项目目录怎么理解

```text
parsed_guidelines/          五份指南的 MinerU markdown/json 原始产物
data/                       推荐记录、锚清单、VDH 抽取结果、缓存、断点
kg/                         图谱类基线产物
  lightrag/                 LightRAG 旧产物
  graphrag/                 GraphRAG 旧产物
  hypergraphrag/<book>/     HyperGraphRAG 工作区
  naiverag/<book>/          Naive RAG 向量库
out/                        所有评测输出
  judge_eval.json/md        judge-eval 结果
  judge_report.md           judge-eval 完整报告
  基准200/                  200 题推理与评测
  基准1000/                 1000 题推理与评测
  HyperGraphRAG可视化/       HyperGraphRAG 的 HyperGraphDB 可视化产物
hgx/                        核心 Python 包
  hgx/基准评测/             基准推理与基准评测实现
  hgx/裁判评测.py           图谱构建质量 judge-eval
  hgx/可视化.py             VDH 超图可视化
  hgx/超图库导入.py         Hypergraph-DB 原生超图导入/可视化
```

根目录下几个常用脚本：

```text
构建HyperGraphRAG.py        建 HyperGraphRAG 五本工作区
构建NaiveRAG.py             建 Naive RAG 五本向量库
可视化HyperGraphRAG.py      把 HyperGraphRAG graphml 转成 HyperGraphDB 并可视化
产物备份.py                 备份当前产物并对比指标
```

---

## 3. 最常用命令速查

### 3.1 环境与自检

```powershell
python main.py doctor                  # 检查路径、依赖和接口配置
python main.py status                  # 看各阶段产物是否齐全
python -m unittest discover -s tests   # 单元测试
```

基准推理也有自己的 doctor：

```powershell
python main.py 基准推理 --doctor        # 只检查路径/依赖，不调 API
python main.py 基准推理 --doctor-live   # 额外真实 ping 讯飞与 Unsloth Judge
```

### 3.2 VDH 自己的构建流程

```powershell
python main.py parse                                        # Markdown -> 推荐记录
python main.py extract --source all --章节切分-mode 章节树   # 表格 + 局部抽取 + 全局审计
python main.py build --章节切分-mode 章节树                  # 组装超图、补全、融合、校验
python main.py verify                                       # 四不变量 + 反事实检查
python main.py export                                       # 只生成本地导出文件
python main.py run --patient data/patient.json              # 对患者事实做推理
python main.py hgdb --draw                                  # 用 Hypergraph-DB 看 VDH 原生超图
```

如果你只是想看某个命令支持什么参数：

```powershell
python main.py --help
python main.py extract --help
python main.py build --help
python main.py judge-eval --help
python main.py 基准推理 --help
python main.py 基准评测 --help
```

---

## 4. 图谱构建质量评测：`judge-eval`

这个评测回答的问题是：**每个系统表示出的知识，质量怎么样？**

它使用固定锚清单 `data/eval_anchors.json`，比较：

- I1：证据闭包 / 可追溯性
- I2：上下文许可 / 跨节读取是否合法
- I3：冲突覆盖率与正确消解率
- I4：安全出口完备率

默认包含 7 个系统：

```powershell
python main.py judge-eval run `
  --systems agent agent_base cpgprompt nice2asp graphrag lightrag hypergraphrag `
  --judge-provider dual `
  --no-cache `
  --workers 8
```

### judge-eval 常用参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--systems` | 全部 7 个 | 要比的系统 |
| `--tasks` | `m1t m2x m3 m4` | 评测维度 |
| `--workers` | 8 | 裁判并发 |
| `--smoke N` | 无 | 小样本试跑，结果写 `out/_smoke.*` |
| `--judge-provider` | auto | `auto/local/remote/dual/siliconflow` |
| `--no-cache` | 关 | 禁用 judge 磁盘缓存，强制重判 |
| `--max-calls` | 无 | 限制真实裁判调用次数，省钱/省时 |

### judge 双端点池

`--judge-provider dual` 会把裁判请求同时打到 local 和 remote 两个 Unsloth 端点：

- 每个端点独立并发上限：`local_llm_workers` / `remote_llm_workers`
- 某个端点失败自动切另一个
- 结果 meta 里记录 `judge_endpoint` 和 `judge_endpoint_usage`

小样本验证：

```powershell
python main.py judge-eval run `
  --judge-provider dual `
  --no-cache `
  --smoke 2 `
  --out out/_smoke_dual.json
```

只重画报告、不重新调模型：

```powershell
python main.py judge-eval report
```

---

## 5. 推理性能评测：`基准推理` + `基准评测`

这个评测回答的问题是：**面对具体临床疑难问题，各系统回答得对不对、能不能执行、有没有安全出口和审计链？**

两步走：

```text
基准推理：生成每个系统的回答 JSONL
基准评测：用 LLM Judge 给回答打分，产出报告
```

### 5.1 先建好需要的索引

GraphRAG / LightRAG 的旧索引在 `KG_LightRAG_GraphRAG_完整包_2026-12-16/`，项目会按 `公共.py` 里的路径读取。

HyperGraphRAG 需要先建图：

```powershell
python 构建HyperGraphRAG.py --books all
```

Naive RAG 需要先建向量库：

```powershell
python 构建NaiveRAG.py --books all
```

### 5.2 跑推理

200 题，一次跑全部 7 个系统：

```powershell
python main.py 基准推理 `
  --input data/疑难评测pilot_200题.json `
  --systems all `
  --vdh-provider xunfei `
  --workers 4 `
  --out-dir out/基准200
```

分开跑更稳，支持断点续跑：

```powershell
python main.py 基准推理 --systems vdh --workers 4 --out-dir out/基准200
python main.py 基准推理 --systems cpgprompt --workers 4 --out-dir out/基准200
python main.py 基准推理 --systems nice2asp --workers 4 --out-dir out/基准200
python main.py 基准推理 --systems graphrag_local --workers 4 --out-dir out/基准200
python main.py 基准推理 --systems lightrag_local --workers 4 --out-dir out/基准200
python main.py 基准推理 --systems hypergraphrag --workers 4 --out-dir out/基准200
python main.py 基准推理 --systems naive_rag --workers 4 --out-dir out/基准200
```

1000 题 Medium：

```powershell
python main.py 基准推理 `
  --systems all `
  --workers 4 `
  --input data/疑难评测pilot_1000题.json `
  --out-dir out/基准1000
```

### 5.3 常用推理参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--input` | `data/疑难评测pilot_200题.json` | 题库 |
| `--out-dir` | `out/基准200` | 预测输出目录 |
| `--systems` | all | 系统列表，逗号分隔 |
| `--workers` | 4 | 每个系统并发题数，上限 20 |
| `--limit / --ids` | 无 | 冒烟用，只跑前 N 题或指定题号 |
| `--fresh` | 关 | 忽略已有 JSONL，重跑全部 |
| `--no-cache` | 关 | 禁用缓存并自动启用 `--fresh` |
| `--retry-errors` | 关 | 断点续跑时重跑已有 error 的题 |
| `--xunfei-max-tokens` | 8192 | 讯飞单次生成上限 |
| `--reasoning-effort / --reasoning-budget` | low / 4000 | 讯飞推理强度 |
| `--max-context-chars` | 24000 | RAG 上下文最大字符 |
| `--hypergraphrag-top-k` | 60 | HyperGraphRAG hybrid top_k |
| `--naiverag-recall-top-k` | 32 | Naive RAG 向量召回数 |
| `--naiverag-rerank-top-k` | 8 | Naive RAG 重排后保留 chunk 数 |
| `--vdh-provider` | unsloth | VDH Head/Tail 的 provider |

### 5.5 跑评测并生成报告

200 题：

```powershell
python main.py 基准评测 `
  --input data/疑难评测pilot_200题.json `
  --pred-dir out/基准200 `
  --judge llm `
  --judge-provider dual `
  --judge-workers 8 `
  --out out/基准200/评测报告.json `
  --markdown out/基准200/评测报告.md
```

`基准评测` 的 Judge 现在是 `UnslothJudge`，支持：

```text
--judge-provider auto|local|remote|dual
```

`dual` 会把裁判请求同时打到 local 和 remote 两个 Unsloth 端点，按
`local_llm_workers` / `remote_llm_workers` 限并发，失败自动切换；
调用分布写入 `评测报告.json -> meta.judge.endpoint_calls`。

1000 题：

```powershell
python main.py 基准评测 `
  --input data/疑难评测pilot_1000题.json `
  --pred-dir out/基准1000 `
  --judge llm `
  --judge-provider dual `
  --judge-workers 8 `
  --out out/基准1000/评测报告.json `
  --markdown out/基准1000/评测报告.md
```

输出：

```text
out/基准200/推理_<system>.jsonl
out/基准200/评测报告.json
out/基准200/评测报告.md
out/基准200/运行元信息.json
```

---

## 6. HyperGraphRAG 建图和可视化

### 6.1 建图

```powershell
python 构建HyperGraphRAG.py --books all
```

常用参数：

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--books` | all | `af,htn,hf,cad1,cad2` 或 all |
| `--workers` | 20 | LLM 抽取并发，讯飞上限 20 |
| `--embedding-async` | 16 | embedding 并发 |
| `--embedding-batch-num` | 8 | 每次 embedding 文本数 |
| `--embedding-tpm` | 420000 | 本地 embedding TPM 上限 |
| `--embedding-rpm` | 1200 | 本地 embedding RPM 上限 |
| `--chunk-size / --chunk-overlap` | 1200 / 100 | 与 RAG 基线对齐 |
| `--gleaning` | 0 | 额外抽取轮数，官方默认 2 |
| `--reasoning-effort / --reasoning-budget` | none / 0 | 建图时关闭思考 |
| `--no-cache` | 关 | 禁用 LLM 缓存，并等价 `--fresh` 从头重建 |
| `--limit-chars` | 0 | 冒烟用，只取每本前 N 字符 |

注意：

- `--no-cache` 现在会删除已有 `<book>` 工作区再重建，不是只关 LLM 缓存。
- `spark-x2.6` 开着思考时可能把 token 烧在 reasoning 上导致 `content` 为空，所以建图默认关闭思考。
- HyperGraphRAG 官方没有 reranker，项目也没有给它额外加 reranker。

冒烟：

```powershell
python 构建HyperGraphRAG.py --books htn --limit-chars 2500 --fresh --no-cache
```

### 6.2 可视化

HyperGraphRAG 的 graphml 是二部图，脚本会把它转成真正的超图：实体是顶点，hyperedge 邻接的实体集合是一条超边。

```powershell
python 可视化HyperGraphRAG.py --book htn --draw --port 8087
```

常用参数：

```powershell
python 可视化HyperGraphRAG.py --book all `
  --max-entities 2000 `
  --max-hyperedges 800 `
  --draw --port 8087 --no-browser
```

默认输出：

```text
out/HyperGraphRAG可视化/<book>.hgdb
out/HyperGraphRAG可视化/<book>_可视化统计.json
```

---

## 7. Naive RAG 建库

```powershell
python 构建NaiveRAG.py --books all
```

它会做：

```text
MinerU markdown
  -> LangChain RecursiveCharacterTextSplitter（1200 tokens / overlap 100）
  -> BGE-M3 embedding
  -> InMemoryVectorStore
  -> kg/naiverag/<book>/vector_store.json
```

推理时再由 `NaiveRAG适配.py` 完成：

```text
BGE-M3 向量召回 top_k
  -> BGE-Reranker-v2-m3 重排 top_n
  -> 统一 Spark X2.6 回答器
```

常用参数：

```powershell
python 构建NaiveRAG.py --books all --chunk-size 1200 --chunk-overlap 100
python 构建NaiveRAG.py --books htn --limit-chars 20000 --fresh
```

---

## 8. 备份和对比

每次大改动前建议备份：

```powershell
python 产物备份.py --label baseline
python 产物备份.py --list
python 产物备份.py --diff baseline latest
```

默认只复制，不动当前产物；`--move` 才会清空现场，而且会二次确认。

---

## 9. 结果文件放在哪里

| 文件 | 含义 |
|---|---|
| `data/recommendations.json` | 660 条推荐记录 |
| `data/eval_anchors.json` | judge-eval 固定锚 |
| `data/hyperedges_deep_章节树.json` | VDH 局部抽取 + 全局审计结果 |
| `data/hypergraph.json` | VDH 最终图 |
| `out/judge_eval.json` | judge-eval 原始判定 |
| `out/judge_eval.md` | judge-eval 主表 |
| `out/judge_report.md` | judge-eval 完整解释 |
| `out/基准200/推理_<system>.jsonl` | 某系统 200 题预测 |
| `out/基准200/评测报告.md` | 推理性能报告 |
| `kg/hypergraphrag/<book>/` | HyperGraphRAG 工作区 |
| `kg/naiverag/<book>/vector_store.json` | Naive RAG 向量库 |

---

## 10. 遇到问题时

### “All docs are already in the storage”

这是 HyperGraphRAG 自己的断点缓存。想真正重跑：

```powershell
python 构建HyperGraphRAG.py --books all --no-cache
```

### embedding 很慢

先看是不是 429 退避。当前默认已经按 420000 TPM / 1200 RPM 限流；不要盲目把 `--embedding-async` 拉到很大。要看实时进度：

```powershell
Get-Content out\HyperGraphRAG_构建日志.txt -Tail 10
```

### judge-eval 看不到本地调用

用 `--judge-provider dual` 或 `--judge-provider local`，并在结果 meta 里看：

```text
judge_endpoint
judge_endpoint_usage
```

### 基准评测想用双端点

```powershell
python main.py 基准评测 --pred-dir out/基准200 --judge-provider dual --judge-workers 8
```

这是 Judge 的双端点（local + remote），与生成模型无关；生成侧固定走讯飞 Spark X2.6。

### 单元测试

```powershell
python -m unittest discover -s tests
```

---

## 11. 进一步阅读

- `hgx/基准评测/说明.md`：基准推理/基准评测的完整口径、每个系统的实现细节
- `hgx/基准评测/Prompt汇编.md`：所有 LLM Prompt
- `kg/README.md`：GraphRAG / LightRAG / HyperGraphRAG / Naive RAG 索引说明
- `操作流程.md`：当前推荐的实际执行顺序
- `报告-NLP后处理与评估.md`：VDH 设计思路和历史结果
- `论文初稿.md`：论文表述与实验说明
