# 超图规则推理专家系统（Verifiable Decision Hypergraph, VDH）

把 `parsed_guidelines/` 里的 5 份 AHA/ACC 心血管指南（约 360 万字符）经本地 LLM 编译成**有向超图规则库**：表格推荐走一路，JSON 块级正文和 Markdown 章节正文各走一路、两路并行，覆盖整本指南而不只是表格；再做确定性不变量检查、三值逻辑推理、增量撤回，并导出 Neo4j 与离线 HTML 可视化。

## 0. 一句话说明设计

一条指南推荐的本质是一个 **n 元合取规则**：

```
{房颤, CHA₂DS₂-VASc ≥ 2}  →  口服抗凝推荐
```

普通有向图必须把它拆成若干两两边，联合语义丢失；本系统用**一条超边**保存完整前件集 `T_e`、结论 `h_e`、守卫 `g_e` 和逐槽位证据锚定 `Φ_e`：

```
e = (T_e, h_e, g_e, Φ_e)
```

导师 VeriDG 稿的四条不变量（证据闭包、上下文合法性、冲突可消解、安全退出）现在落成了**可在任意系统上计算的违规集指标**：结构层由确定性代码给出基线，语义层由 embedding/rerank/decision 三件套补证据、许可、裁决与出口。设计说明与通俗讲解见根目录 `报告-NLP后处理与评估.md`。

---

## 1. 环境

- Python 3.12+；本项目直接在已装好依赖的 base 虚拟环境里运行，命令统一用 `python`
- 依赖：`requests`（本地大模型 HTTP）、`neo4j`（自动上传）、`tqdm`（进度条）、
  `hypergraph-db`（原生超图存储与可视化）
- 安装：先激活 base 虚拟环境，再执行
  `python -m pip install requests neo4j tqdm hypergraph-db`
- `.env` 已在项目根目录（注意：`.env` 可能含密钥，必须确保已加入 `.gitignore`，不要提交）：

```dotenv
local_api_base=http://127.0.0.1:8888/v1
local_api_key=...
local_api_model=unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL
reasoning_effort=minimal

# Neo4j 自动上传；密码不要写进代码
NEO4J_URI=bolt://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=...
NEO4J_DATABASE=neo4j
```

`reasoning_effort` 支持 `none/minimal/low/medium/high/max/xhigh`。实测 `minimal` 把单次调用从约 57s 降到约 28s，JSON 输出仍完整。

---

## 2. 快速开始

在 PyCharm 里直接 Run `main.py`，或命令行。先激活 base 虚拟环境，下面所有命令都用 `python` 执行即可：

```powershell
python main.py doctor    # 检查本地 LLM 与指南文件
python main.py parse     # Markdown -> 660 条结构化推荐
python main.py extract --source all --chunk-mode tree   # 推荐 -> 超边（按章节树切块）
python main.py build --chunk-mode tree                  # 组装超图 + 确定性后处理
python main.py build --postprocess none                  # 对照：不做任何语义后处理
python main.py build --postprocess nlp                   # NLP 后处理（embedding/rerank/decision）
python main.py edit-eval                                 # 逐条评判后处理编辑
python main.py verify    # 四条不变量 + 反事实必要性
python main.py export    # Neo4j CSV + HTML + Markdown 报告（只写本地）
python main.py upload    # 把 out/neo4j/*.csv 自动导入 Neo4j
python main.py run       # 在示例患者上做正向链推理
python main.py patient-template  # 生成患者事实 JSON 模板
python main.py status    # 看产物是否齐全
python main.py all --chunk-mode tree   # 全流程；加 --upload 会顺带上传
```

常用参数与用法：

```powershell
python main.py --help                                             # 查看完整命令和示例
python main.py extract --book AF --chunk-mode tree                 # 只抽第一本书：房颤指南
python main.py extract --book Atrial_Fibrillation --chunk-mode tree
python main.py extract --workers 4 --limit 10 --chunk-mode tree    # 先跑前 10 组，确认流程没问题
python main.py extract --reasoning-effort low --chunk-mode tree    # 覆盖 .env 中的推理强度
python main.py extract --source deep --chunk-mode tree             # 按树切块 + 全局校验，抽完即自查
python main.py extract --source all --chunk-mode tree              # 表格 + 树切块/审计，覆盖整本指南
python main.py extract --rebuild-units --chunk-mode tree           # 强制重建章节树切片
python main.py extract --no-cache --chunk-mode tree                # 禁用缓存，强制重新请求模型
python main.py extract --no-resume --chunk-mode tree               # 忽略断点，48 组全部重过新闸门
python main.py extract --retry-errors --chunk-mode tree            # 只重跑仍有问题的批次
python main.py extract --mock --chunk-mode tree                    # 只读缓存；缓存未命中会直接报错
python main.py build --postprocess none --out data/hypergraph.nopost.json   # 对照组
python main.py build --postprocess nlp  --out data/hypergraph.nlppost.json   # 实验组
python main.py build --postprocess nlp --nlp-limit 40 --nlp-workers 4       # 小样本先跑通
python main.py edit-eval --n 40 --workers 4                                  # 编辑级评判（带 95%CI）
python main.py judge-eval plan                                               # 只看锚覆盖率，不调模型
python main.py judge-eval run --workers 4                                    # 三图对照（无后处理/确定性/NLP）
python -m hgx.invariant_eval                                                 # 四不变量违规集口径
python main.py run --explain oac_recommended     # 解释“是否推荐口服抗凝”这个结论
python main.py run --patient data/patient.json   # 用自己的患者事实 JSON
python main.py verify --minimality-limit 100     # 反事实审计只查前 100 条
python main.py export --upload                   # 生成后自动上传 Neo4j
python main.py upload --dry-run                  # 只测连接和待写入数量
python main.py upload --clear-neo4j              # 先删本项目 6 类节点再重导
python main.py hgdb --draw                       # 导入 Hypergraph-DB（原生超边）并可视化
python -m unittest discover -s tests             # 运行单元测试（不写 Neo4j）
```

**抽取一本书的推荐流程：**

```powershell
python main.py parse                                   # 先把 4 本书都解析成推荐（很快）
python main.py extract --book AF --chunk-mode tree     # 只抽房颤这一本，带 tqdm 进度和断点
```

- `--book` 支持简称 `AF/HF/HTN/CAD`，也支持目录名 `Atrial_Fibrillation`。
- 完整抽完一本书后，结果会合并回 `data/hyperedges.json`，保留其他指南的已抽结果。
- 带 `--limit` 的调试抽取会写到 `data/hyperedges_<书>_limit<N>.json`，不覆盖正式文件。
- 抽取中断后，再运行**完全相同的命令**即可续跑；断点在 `data/checkpoints/`。
- 断点身份包含模型、提示词版本、书、`batch_size` 和 `limit`；换模型或改批次大小会自动使用新断点文件。
- 大模型回答缓存仍在 `data/cache/`，和断点是两套东西；断点不会删除或修改缓存。

**关于“断点续传”要准确区分两件事：**

- 有：大模型回答级磁盘缓存，位置在 `data/cache/`。缓存键包含模型名、提示词版本、消息内容和 `max_tokens/temperature`；当前代码**没有把 `reasoning_effort` 纳入缓存键**，所以只改推理强度不会让旧缓存失效。
- 有：批次级断点续传，位置在 `data/checkpoints/`。每完成一个批次就原子写入一次，中断后跳过已完成批次，只补未完成批次。

**抽取出错会自己救：**

早期版本一批 8 条只请求一次，JSON 解析失败就整批放弃，8 条推荐一起掉进 fallback。现在批次内部有三级降级：

```
整批 8 条请求  ──失败──▶  拆成两半各请求  ──还失败──▶  逐条请求  ──仍失败──▶  记为 pending
```

只有“模型确实没给这条规则”才记为 pending，这些批次可以用 `--retry-errors` 单独重跑，不影响其他批次。

**产物备份（每次迭代都要做）：**

```powershell
python 产物备份.py --label baseline          # 归档到 产物备份/<时间戳>_baseline/
python 产物备份.py --list                    # 看已有备份
python 产物备份.py --diff baseline latest    # 对比两次备份的指标涨跌
```

它会自动抽取关键指标（超边数、覆盖率、I1/I3/I4、SCC 等）写进 `manifest.json`，所以不用手工记数字。默认是**复制**，不会清空当前目录；要真正移动才加 `--move`（会二次确认）。连缓存一起备份用 `--with-cache`，连断点一起备份用 `--with-checkpoints`。

---

## 3. 数据流

```
parsed_guidelines/*/  （同一份 PDF 的两种 MinerU 产物）
  ├─ MinerU_*.json        块级结构：preproc_blocks / para_blocks，带页码和 bbox
  └─ MinerU_markdown_*.md 线性文本：章节标题 + 正文 + HTML 表格

        │  tree.py + chunk.py         按章节树切块（264 个局部块，只在节边界切）
        ▼
data/local_units_tree.json         带 chapter / section_path / 页码 / 块编号

        │  corpus.build_groups()      按章分组，每窗口 ≤8 块且 ≤4.8 万字符（48 组）
        ▼
        │  deep_extract.py            串行流水线，48 组
        │   ┌─ 组内 8 个局部块并行抽取 ──► origin="local"
        │   └─ 组后 1 次全局审计 ────────► 删错 / 去重 / 补漏 / 补前件（origin="global_audit"）
        ▼
data/hyperedges_deep_tree.json     局部规则 + 审计补漏 + 完整溯源

        │  parse_guidelines.py        表格路（独立于上面）
        ▼
data/recommendations.json          660 条 {COR, LOE, 正文, 章节, 行号}
        │  extract.py                每 8 条一批，带章节/COR/LOE，整批→二分→单条
        ▼
data/hyperedges.json               表格路超边（origin="guideline"）

        │  build.py  合并两路来源
        ├─ contextualize.py          ┐ 全局上下文补全（Global Contextualization）
        ├─ fusion.py                 ┐ 跨块融合（Cross-chunk Integration / Entity Resolution）
        ├─ validate.py               ┐ 全局一致性校验（Global Validation）
        ├─ linkage.py                  人工跨指南接口层
        ├─ safety.py                   高风险规则安全出口（含局部/审计规则）
        └─ graph.py                    依赖图 + SCC + 变量层 SCC
        ▼
data/hypergraph.json               最终图
        │
        ├─ verify.py  → out/invariants.json / out/validation.json
        ├─ engine.py  → 推理 / 撤回 / why-not
        ├─ export_neo4j.py → out/neo4j/*.csv + import.cypher
        ├─ viz.py     → out/hypergraph.html
        └─ report.py  → out/report.md
```

### 3.0 局部抽取 + 全局校验（不是两路并行）

早期版本是“局部一路、全局一路，两路并行各抽各的”。问题很明显：两路都在抽规则，抽出来的东西互相重复（实测 4109 条去重后只剩 1106 条，去重率 73%），全局路抽的规则还没有局部路的页码溯源。

现在改成**串行流水线**：

```
第 1 组：8 个局部单元并行抽 ──► 1 次全局审计 ──► 落断点
第 2 组：8 个局部单元并行抽 ──► 1 次全局审计 ──► 落断点
...
```

三种来源的 `origin` 标记：

| 来源 | 输入 | 粒度 | origin | 说明 |
|---|---|---|---|---|
| 表格路 | 推荐表格的一行 | 一条推荐 | `guideline` | 保留原有 COR/LOE |
| **局部抽取** | JSON 的一个块组 | 约 3000 字符 | `local` | 带页码/块号，前件更完整 |
| **全局审计** | 8 个局部拼成的窗口 | 约 2.7 万字符 | `global_audit` | 只做删错/去重/补漏，不重抽 |

**全局审计干什么**：把整组原文 + 8 个块的候选规则一起交给模型，让它回答三件事：

- `missing`：原文里有、但候选规则漏掉的（必须带原文引文，找不到引文就拒收）
- `wrong`：候选规则的结论/前件/引文与原文矛盾（直接删除）
- `duplicates`：表达同一条规则的若干 id（保留第一个，其余删除）

这样全局环节和局部环节是**互补**关系，不是竞争关系。

**分块策略**：

- 局部单元：先按标题编号建章节树，只在**节/小节边界**切块（字数只做 4800–12000 的上下界兜底）；跳过图片、图表、参考文献块，以及推荐强度对照表的标题行。实测 **264** 个局部块，p50 约 5,600 字符。
- 全局窗口：按章分组，每窗口 **≤8 个局部块且 ≤4.8 万字符**，实测 **48** 组，字符 p50 约 2.8 万。窗口内每块前面带 `=== BLOCK L-00001 [page 12] ===` 标记，审计时能准确说出漏在哪一块。
- 切分参数记录在单元文件里，改了粒度或模式（`legacy`/`tree`）会自动重建。

实测规模：局部 **264** 个块 → **48** 组；全量干净重跑约 25 分钟（缓存命中时更快）。

**为什么不是两路并行**：并行时两路产出会大量重叠，合并只能靠去重，等于白花钱；串行时全局环节专门做校验，省掉了重复抽取，还多了“删错/补漏”的能力。

四阶段流程：

| 阶段 | 模块 | 解决什么问题 | 是否调用模型 |
|---|---|---|---|
| ① 局部抽取 + 全局校验 | `deep_extract.py` | 覆盖整本指南，且抽完立刻自查 | 是（组内并行） |
| ② 全局上下文补全 | `contextualize.py` | 规则放回章节，记录章内位置 | 否（纯确定性） |
| ③ 跨块融合 | `fusion.py` | 同一概念多个变量名；跨推荐关系丢失 | 默认否，`--fuse-llm` 才调 |
| ④ 全局一致性校验 | `validate.py` | 孤立端点、无引文关系、含否定的环 | 否（纯确定性） |

### 3.0.1 质量修复（路线 C）

第一轮全量跑完后暴露的问题和对应修复：

| 问题 | 原因 | 修复 |
|---|---|---|
| I4 从 100% 掉到 64% | `safety.py` 只给 `guideline`/`fallback` 补出口，跳过了局部规则 | 出口生成覆盖 `local`/`global`/`global_audit`；实测补出口 43 → 142 条，I4 回到 100% |
| I3 从 95.6% 掉到 71.9% | 局部规则没有 COR，优先级全是默认 3，消解路径失效 | `_infer_cor()` 按措辞推断等级（`should not`→3 类有害、`is recommended`→1 类、`is reasonable`→2a、`might be`→2b），并在 `meta.cor_inferred` 标记为推断值 |
| 规则过于泛化（平均前件 1.54） | prompt 没有强调写全条件 | 局部 prompt 要求 tail 写全人群/阈值/合并症，纯背景段落返回 `[]` |
| CSV 1841 条、Neo4j 只有 1763 条 | 单元编号跨文档重复（每本书都从 `L-00001` 开始），超边撞 ID 被 `MERGE` 合并 | `build_all()` 全局重新编号；`dedupe()` 遇 ID 冲突自动加后缀；`save()` 写盘前去重 |

### 3.0.2 与对照基线的输入口径对齐

两个对照基线（`D:\CPGPrompt`、`D:\NICE2ASP`）早期读的是
`data/recommendations.json`，也就是**只有推荐表格里的 660 条推荐句**，
约占全书 16.5% 的字符。而本项目已经从整本指南正文抽取。
两边输入范围不同，横向对比会失真。

修正做法：本项目额外导出 `data/global_windows_tree.json`（48 个窗口，
按章节树分组、每窗口最多 8 个局部块且不超过 4.8 万字符），两个基线改为读这份文件：

| 项目 | 改动前 | 改动后 |
|---|---|---|
| CPGPrompt | 204 个片段（每 12 条推荐一组） | **48 个树窗口**（p50 约 2.8 万字符） |
| NICE2ASP | 207 个单元（每 8 条推荐一组） | **48 个树窗口** |

改动文件：

- 本项目：`hgx/corpus.py` 新增 `save_windows()` / `load_windows()`；
  `hgx/cli.py` 在 `extract --source deep` 时自动导出。
- CPGPrompt：`cardiovascular_data.py` 的 `iter_chunks()` 改读窗口，
  新增 `load_windows()` / `format_window()`。
- NICE2ASP：`nice_data.py` 的 `iter_units()` 改读窗口，
  新增 `load_windows()` / `format_window()`；`main.py` 日志同步。

> 重新生成窗口：`python main.py extract --source deep --chunk-mode tree --rebuild-units`。
> 改了窗口内容后，两个基线的断点键会变（含内容哈希），旧断点不会误用。

产物：

- `data/local_units_tree.json` / `data/global_units_tree.json`：按章节树切出的两路结果
- `data/global_windows_tree.json`：48 个审计窗口，供两个基线对齐输入
- `data/hyperedges_deep_tree.json`：树模式抽取结果 + 章节任务描述
- `data/context_index.json`：章节 → 规则索引
- `data/global_links.json`：规则间关系
- `data/nlp_cache/`：embedding 向量、rerank 结果与 decision 判定的内容寻址缓存
- `out/validation.json`：一致性校验报告
- `out/edits.deterministic.jsonl` / `out/edits.nlp.jsonl`：后处理编辑账本
- `out/edit_eval.md`：编辑级评判（精确率 / 有害率 / 95%CI）
- `out/judge_eval.md`：三图对照（固定锚清单 + LLM 裁判），只作回归检查

```powershell
python main.py extract --source all --chunk-mode tree       # 表格 + 按树切块的局部/全局
python main.py extract --source deep --chunk-mode tree      # 只跑按树切块的两路
python main.py build --chunk-mode tree                      # 默认只做确定性融合，零模型成本
python main.py build --chunk-mode tree --fuse-llm           # 额外做章节级模型关系抽取
```

### 3.1 解析层

AHA 指南把每条推荐放在一个 HTML 表里：

```html
<table><tr><td colspan="3">Recommendations for ...</td></tr>
<tr><td>COR</td><td>LOE</td><td>RECOMMENDATIONS</td></tr>
<tr><td>1</td><td>A</td><td>1. Patients with AF ... should ...</td></tr></table>
```

`parse_guidelines.py` 直接解析这些表，保留字符偏移；证据引文必须能按偏移回查到原文。

### 3.2 抽取层

给本地模型两条 few-shot 和一个受控变量表，让它为每条推荐输出固定 JSON：

```json
{
  "kind": "treatment",
  "tail": [
    {"var":"af_present","op":"eq","value":true,"negated":false,"quote":"patients with AF"},
    {"var":"cha2ds2_vasc","op":"gte","value":2,"negated":false,"quote":"CHA2DS2-VASc >=2"}
  ],
  "head": {"var":"oac_recommended","op":"eq","value":true,"quote":"anticoagulation is recommended"},
  "guard": {"priority":1,"temporality":"none","exception":""},
  "risk_level":"high"
}
```

后处理全是确定性的：变量归一（`registry.py`，如 `af`/`afib`/`atrial_fibrillation` → `af_present`）、正则回补被漏掉的修饰条件（`enrich.py`，116 个原子）、**决策本体归一**（`ontology.py`，把 185 个模型自造的 head 折叠到 23 个共享决策变量上，否则 497/543 个 head 只出现一次、规则之间几乎没有依赖）。校验失败的条目会记录，不会静默丢掉。

#### 3.2.1 按文档树切分（`--chunk-mode tree`，主用方式）

旧切法只看长度：攒够 3000 字符就落一个块。后果是块边界落在论证中间，且
`section` 被最近的小标题覆盖成 `Synopsis`（实测 AF 的 111 个块里只有 12 个的
`section` 是真编号标题），审计窗口 56% 跨章。因此**常规抽取和 build 一律带
`--chunk-mode tree`**；`legacy` 只作为回归基线保留。

`--chunk-mode tree` 先按标题编号建章节树（`hgx/tree.py`），再只在**节/小节边界**
切块（`hgx/chunk.py`），字数只做上下界兜底：

```powershell
python main.py audit-chunking --chunk-mode tree          # 先零成本自检：结构/窗口/引文回归
python main.py extract --source deep --chunk-mode tree   # 按树切块抽取，产物写 *_tree.json
python main.py build --chunk-mode tree                   # 自动读 *_tree.json，不需改配置
python main.py verify                                   # 四条不变量 + 反事实必要性
python main.py export                                   # Neo4j CSV + HTML + 报告
```

- 输入源支持 MinerU JSON 和 Markdown：`--chunk-source auto|json|markdown`，
  `auto` 优先 JSON（有页码、块类型），落单的 Markdown 也会被切；
- 所有新信息只写进 `meta`（`chapter` / `section_path` / `chunk_source`），
  `build.py` 不读这些字段，后处理逻辑完全不变；
- 产物文件名带 `_tree` 后缀，旧文件不被覆盖。但 **`build` 会自动跟着切**：
  `--chunk-mode tree` 抽完后，直接 `python main.py build --chunk-mode tree`
  就会读 `hyperedges_deep_tree.json`，不必手改配置；`build` 会把实际读到的文件名写进
  `meta.deep_source`。如果 tree 文件不存在会直接报错，不会静默按 0 条继续；
- `legacy` 模式只作回归基线，与旧版**逐字节一致**；指纹里带 `mode`，两种模式不会误用对方的切片；
- 审计多了一类结论：`incomplete`（结论对、但漏了某个前件）。补进来的原子必须能
  在**这条规则自己的原文**里找到引文，否则丢弃；
- 审计补漏规则的结论引文如果不在窗口原文里，会先用模糊窗口修正措辞，修不了就整条拒绝；
  模型没填 `block` 时会按引文反查具体块，`source_block` / `source_page` 不再为空；
- 换切法或改了闸门之后，用 `--no-resume` 做一次干净重跑：模型回答仍走缓存，
  但 48 个组会全部重新过闸门。否则旧断点会把修复前的原子带回来。

#### 3.2.2 NLP 后处理层（`build --postprocess nlp`）

确定性后处理（正则补全、别名折叠、复制出口）是占位方法，不是贡献。现在同一批
步骤改由本地三件套完成，产物写到 `data/hypergraph.nlppost.json`，与两张对照图并列：

| 图 | 命令 | 后处理 |
|---|---|---|
| `hypergraph.nopost.json` | `build --postprocess none` | 无（只做接口层、精确去重、覆盖率兜底） |
| `hypergraph.det.json` | `build --postprocess deterministic` | 原来的关键词/正则 |
| `hypergraph.nlppost.json` | `build --postprocess nlp` | 本地三件套 |

三件套分工固定，不能互换：

| 服务 | 只做什么 | 在本项目中的用途 |
|---|---|---|
| Embedding（Ollama） | **召回**：把候选从几千缩到几十 | 结论名/变量名的语义 blocking；条件句、出口句召回 |
| Rerank（SiliconFlow） | **排序**：候选内排前 k | 在召回的句子里挑最可能的候选；分数不是概率 |
| Decision（127.0.0.1:8888） | **判定**：固定选项 + 概率 | 实体是否同概念、条件是否必需、出口动作是哪一种、冲突关系 |

四类编辑，全部进账本：

1. **结论名消解**：blocking → 成对判 `same/broader/narrower/different` → 并查集聚类；
   只接受 `same` 且高置信，代表名取簇内出现最多的。
2. **变量消解**：同一套两阶段消解，只动 `tail`；要求共享结论名或 p≥0.95。
3. **限定条件补全**：正则只触发候选句，decision 判“是否真的是本推荐的条件”；
   数值用正则从被判定的那句里取，证据必须在原文里。
4. **安全出口**：先判有没有出口，再判是哪种动作（hold/reduce/stop/refer/admit/reassess）；
   证据句必须含出口动词且能在原文找到，否则不生成。
5. **冲突分类**：人群关系五选一 + 真矛盾三选一，记作 `classify_conflict`；
   这只是分类，不等于给出可执行消解。编辑评判把“分类正确”和“未给消解”分开报。

规则近重复合并**不自动执行**：decision 判 `same_rule` 的候选只写进账本，
`merged=0`，等人工复核——合并是不可逆操作。

## 3.6 评估协议

主指标是**编辑级**，不是整图率：

```powershell
python main.py edit-eval --n 40 --workers 4     # 逐条判改名/加条件/加出口/合并
python main.py judge-eval plan                  # 只做锚覆盖率，不调模型
python main.py judge-eval run --workers 4       # 三图对照，作回归检查
```

- 账本：`out/edits.<method>.jsonl`，每条带规则、动作、改前改后、证据、模型标签与概率；
- 编辑评判：`out/edit_eval.md`，报精确率、有害率、弃权率和 **95% Wilson 区间**；
- 整图评判：`out/judge_eval.md`，固定锚清单（120 命题 / 16 冲突 / 60 高风险推荐），
  分母与系统无关，三个配置可横向相减；
- 整图指标只做回归，不承担主结论：改名和归一会让整条规则的“忠实度”下降，
  这是指标口径问题，不是编辑错误。
- 参考阈值：字面匹配 0.95、语义判定 0.7；低于阈值的判定进弃权，不硬判。

> 决策模型与抽取模型共用 `127.0.0.1:8888` 时，Unsloth 一次只服务一个已加载模型，
> 换模型可能返回 503。NLP 后处理会先探测服务；decision 不可用时整步跳过并在
> `meta.postprocess_stats` 里记明，不会用相似度凑判定。

### 3.3 接口层（强连通的来源）

从文本抽出的规则只读患者事实、写治疗决策，四个指南天然互不相连。跨指南的真实临床耦合被写成 `origin="interface"` 的超边，每条带 `citation`，**与抽取规则分开统计**：

```
HTN --bp_category--> HF --hf_type--> AF --oac_recommended--> CAD --ascvd--> HTN
bleeding_risk → dapt_duration → dapt → triple_therapy → bleeding_risk
bp_target → bp_controlled → treatment_intensification → bp_target
```

`build.py` 用变量重建规则依赖 `r → r' iff head(r) ∈ tail(r')`，再跑 Tarjan 求 SCC。这不是看 `edges` 字段得来的——GRM 的实测里 8,500 条 gate→gate 边跨规则为 0，但变量层有 5,265 条隐式依赖和 13 个非平凡 SCC。本系统直接建变量层依赖。

---

## 3.5 自己扩大锚、重跑评测（命令速查）

命令行只有 5 个子命令，参数都用 `--size` 一个档位控制，不用记三个数字：

| 档位 `--size` | 命题锚 | 冲突候选 | 高风险出口锚 | 大概耗时 |
|---|---|---|---|---|
| `tiny` | 20 | 10 | 20 | 几十秒 |
| `small` | 120 | 40 | 60 | 几分钟 |
| `medium`（默认） | 300 | 100 | 120 | ~25 分钟 |
| `large` | 500 | 150 | 180 | ~40 分钟 |
| `full` | 660 | 240 | 192 | ~1 小时 |

### 一条命令跑完整流程

```powershell
python main.py judge-eval                       # 默认 medium，五系统，四维度
python main.py judge-eval --size large           # 换规模
python main.py judge-eval --smoke 20            # 小样本，结果写 out/_smoke.*
```

它依次做四件事，并打印每一步在干什么：

| 步骤 | 做什么 | 耗时 | 调模型 |
|---|---|---|---|
| 1/4 | 生成锚清单（默认含裁判挖冲突锚） | ~3 分钟 | 调 |
| 2/4 | 打印各系统对锚的覆盖率 | 10 秒 | 不调 |
| 3/4 | 逐题判定 | 20–45 分钟 | 调 |
| 4/4 | 四不变量违规集口径 | 2 秒 | 不调 |

### 拆成四步跑（想中途检查就用这个）

```powershell
python main.py judge-eval anchors --size medium   # 第 1 步：造锚（会调裁判挖冲突）
python main.py judge-eval plan                    # 第 2 步：看覆盖率，不花钱
python main.py judge-eval run --workers 8         # 第 3 步：正式判定
python -m hgx.invariant_eval                      # 第 4 步：四不变量，2 秒
```

### 想先小样本试跑

```powershell
python main.py judge-eval run --smoke 20          # 写 out/_smoke.json，不覆盖正式结果
python main.py judge-eval run --tasks m1t --systems vhd_nlppost --smoke 20
```

`--smoke N` 会把三类锚各截到 N 条，并把结果写到 `out/_smoke.*`。
要写到别处用 `--out out/xxx.json`。

### 关于速度

| 命令 | 耗时 | 为什么 |
|---|---|---|
| `python -m hgx.invariant_eval` | **2 秒** | 纯读 JSON 算数，不调模型 |
| `python main.py judge-eval plan` | **10 秒** | 只做文本映射，不调模型 |
| `python main.py judge-eval anchors` | ~3 分钟 | 35 次裁判调用 |
| `python main.py judge-eval run` | 每 1000 题约 6 分钟 | 裁判接口是瓶颈 |

提速手段：

1. **`--workers` 调大**：默认 8，实测 8 比 4 快约 30%。硅基流动超过 8 容易 429，代码里已做指数退避。
2. **别加 `--no-cache`**：裁判结果按“题目内容 + 提示词版本 + 思考参数”缓存，重跑是 0 次调用。
3. **`--tasks` 只选要评的维度**：四类全跑 vs 只跑 `m1t`，量差 4 倍。
4. **`--smoke` 先小样本**：确认口径对了再全量。
5. 思考模式默认关闭（`.env` 里 `judge_enable_thinking=0`），开着每题更慢且 JSON 容易截断。

---

## 4. 四条不变量怎么检查（违规集口径）

旧版是“在系统自己的字段上算一个率”，对照组没有这些字段就只能记 N/A。现在四个不变量都改成**在违规集上算闭合率**，任何系统（VDH、CPGPrompt、NICE2ASP、GraphRAG/LightRAG）都能算：

| 不变量 | 违规集（分母） | 闭合条件 |
|---|---|---|
| I1 证据闭包 | 原版里引文为空/引文在原文找不到的原子 | 该原子被补上可回查引文，或被判定不支持后删除 |
| I2 上下文合法性 | 跨块读取的原子（`local` / `global_audit`） | 标为 `in_section` 或 `licensed`；无跨读 = 空真安全 |
| I3 冲突可消解 | 预注册的 16 对冲突 | 图里有该冲突记录，且带 `resolver`（优先级/人群分流/时序） |
| I4 安全退出 | 每张图自己的高风险规则 | 有可回查的出口边，或显式标注 `no_exit`/`monitoring_only` |

I4 必须分两层报，不能混：
- **grounded_exit_rate**：真有原文依据的出口；
- **fail_safe_closure**：有出口 **或** 显式承认没有出口（不允许静默通过）。

统计实现：`hgx/invariant_eval.py` → `out/invariant_eval.md`。当前（本地 zerank-2 reranker）：

| 指标 | 原版 | 确定性 | NLP |
|---|---|---|---|
| I1 证据闭包（283 个违规原子） | 0% | — | **68.5%** |
| I2 上下文许可 | 0% | 0% | **96.4%** |
| I3 冲突可消解 | 0% | 31.2% | **12.5%** |
| I4 fail-safe 闭合 | 0% | 64.3% | **99.1%** |

> I3 仍是弱项：NLP 只覆盖 16 对预注册冲突里的 2 对；确定性靠 2778 对候选覆盖了 5 对。下一步应放开冲突候选，而不是调低判定阈值。

**对照组怎么比**：同一批锚、同一个裁判、同一套选项；没有引文/许可字段的系统用“可恢复支持率”“跨读暴露数”这类与字段无关的口径，详见根目录 `报告-NLP后处理与评估.md`。

额外审计：**反事实必要性**仍保留，给每条规则造见证患者、遮掉一个前件重跑引擎；这是确定性符号计算，不调用 LLM。口径在 `out/invariants.json`。

---

## 5. 推理引擎

`engine.py` 用三值逻辑（T/F/U）：

- 缺失值不是 `false`，而是 `unknown`；规则不会因此静默失败，而是记入 `blocked` 并给出 why-not 原因。
- 正向链到不动点；同变量不同值按 `guard.priority` 裁决，同优先级记为未消解冲突。
- 每条结论带 `support`（支撑规则集）和 `facts`（原始事实），可递归解释。
- `retract()` 去掉一个输入后重算，报告结论变化量、受影响规则和局部性。

示例患者定义在 `hgx/report.py` 的 `DEMO_PATIENT`（78 岁男性，AF+HFrEF+CKD+高血压，出血高风险）。

---

## 6. Neo4j 可视化

### 6.1 自动上传（推荐）

`export` 默认只生成文件；`upload` 或 `export --upload` 才会真正通过 Bolt 写入 Neo4j。上传使用 `MERGE`，可以重复运行。关系带有稳定 `rid`，不会把同一超边的多条 `TAIL`/`EVIDENCED_BY` 合并掉。

```powershell
# 1. 生成文件
python main.py export

# 2. 先 dry-run，确认连接和数量
$env:NEO4J_PASSWORD='<密码>'
python main.py upload --dry-run

# 3. 正式上传
python main.py upload

# 或者一步完成
python main.py export --upload
```

如果你的数据库里还有上次导入的旧节点，建议显式重导：

```powershell
python main.py upload --clear-neo4j
```

`--clear-neo4j` 只删除本项目的 `Guideline/Section/Variable/Hyperedge/Recommendation/Span` 六类节点，不会清空同库其他标签的数据。

### 6.2 手工导入（备用）

如果不使用驱动，也可以把 CSV 复制到 Neo4j 的 import 目录再执行 Cypher。注意：手工导入脚本同样已处理多重 `TAIL`/`EVIDENCED_BY` 关系。

```powershell
python main.py export
Copy-Item out\neo4j\*.csv "$env:NEO4J_HOME\import\"
cypher-shell -u neo4j -p <密码> -f out\neo4j\import.cypher
```

导入完成后，可以用下面的查询确认记录数：

```cypher
MATCH (h:Hyperedge) RETURN count(h) AS hyperedges;
MATCH ()-[r:DEPENDS_ON]->() RETURN count(r) AS dependencies;
MATCH (h:Hyperedge) WHERE h.origin IN ['fallback','safety_exit']
RETURN h.origin, count(*) ORDER BY h.origin;
```

当前本地实例实测已写入：4 个 Guideline、206 个 Section、859 个 Variable、740 个 Hyperedge、660 个 Recommendation、1597 个 Span；关系数量与 `out/neo4j/counts.json` 一致。

节点与关系：

```
(:Hyperedge)-[:TAIL {op,value,negated,quote}]->(:Variable)
(:Hyperedge)-[:HEAD {value}]->(:Variable)
(:Hyperedge)-[:DEPENDS_ON {via}]->(:Hyperedge)     ← 环就在这里
(:Hyperedge)-[:CONFLICTS_WITH {var}]->(:Hyperedge)
(:Hyperedge)-[:EVIDENCED_BY]->(:Span)
(:Hyperedge)-[:FROM]->(:Recommendation)-[:IN_SECTION]->(:Section)-[:PART_OF]->(:Guideline)
```

`out/neo4j/queries.cypher` 里有可直接粘的展示查询：整体图、DEPENDS_ON 环、共享变量 Top25、跨指南变量流、未消解冲突、单规则证据链。

不想装 Neo4j 也可以直接打开 `out/hypergraph.html`：离线单文件，无 CDN，可在“规则依赖 / 超边-变量”两种投影间切换，点击节点看前件、结论、守卫、引文和出处。

### 6.3 Hypergraph-DB（原生超边）

Neo4j 是属性图，超边必须拆成“超边节点 + 若干二元关系”，看的时候看到的是一堆二部图。
[Hypergraph-DB](https://imoonlab.github.io/Hypergraph-DB/zh/) 原生支持超边，
所以这里可以做到**变量是顶点、规则是超边**，一条规则在图上就是完整的一条多元边。

```powershell
python main.py hgdb                      # 生成 out/hypergraph.hgdb 并打印统计
python main.py hgdb --draw               # 生成后启动可视化（默认 8080 端口）
python main.py hgdb --draw --port 9000 --no-browser
python main.py hgdb --mode rule --min-degree 8   # 对偶视图
python main.py hgdb --max-edges 300 --draw       # 大图先看一小部分
python main.py hgdb --hif                # 同时导出 HIF 标准交换格式
python main.py hgdb --no-save            # 只建内存图、看统计
```

两种投影：

| 模式 | 顶点 | 超边 | 适合看什么 |
|---|---|---|---|
| `variable`（默认） | 临床变量 | 规则（前件变量 + 结论） | 哪些变量被大量规则共享；规则的多元素前件 |
| `rule` | 规则 ID | 变量（连所有引用它的规则） | 一个变量被哪些规则争夺；同一结论下的规则簇 |

实测当前图（variable 模式）：

```
顶点 2726 · 超边 2322 · 选中规则 2443 · 同签名合并 99 条
共享最多的变量 referral(255), af_present(252), diagnostic_testing(176), ...
```

几个实现上的注意点：

- Hypergraph-DB 用「顶点 ID 元组」唯一标识超边，而且**顺序无关**，所以超边键统一规范成
  `tuple(sorted(前件变量)) + (结论变量,)`；签名完全相同的规则会合并成一条超边，
  规则 ID 记在超边的 `rule_ids` 属性里，不丢信息。
- 顶点必须先 `add_v` 再加超边，否则库会抛 `AssertionError`。本模块先扫一遍所有变量再建边。
- `rule` 模式的 `--min-degree N` 会砍掉长尾变量，连带只连长尾变量的规则也会被丢弃，
  避免图上出现大量孤立点（实测 `--min-degree 8` 时丢弃 436 条）。
- 产物 `out/hypergraph.hgdb` 可直接 `HypergraphDB(path)` 重新打开。
- `--max-edges N` **不是简单取前 N 条**，而是按指南分层等距采样。原因：Hypergraph-DB 的可视化会把出现在 ≥50% 超边里的顶点判为“枢纽”并淡出，然后丢弃淡出后不足 2 个成员的超边。早期实现取前 300 条全是 AF 规则，`af_present` 占 56%，画布几乎全空。分层采样后它降到约 10%。如果导出统计里出现“⚠ 枢纽风险”，在右侧面板点“全部显示”，或直接去掉 `--max-edges` 导全量。

**画布空白排查（已内置修复）**

Hypergraph-DB 的页面原本从 unpkg 拉 5 个前端文件，其中 `g6.min.js` 有 1.1 MB。国内网络下它很容易加载失败：React 面板能正常显示（左侧实体列表、右侧详情都在），只有中间的 G6 画布是白的，看起来像“没有数据”，其实 API 和数据都没问题。

现在 `hgdb --draw` 会先把这 5 个文件缓存到 `out/hgdb_assets/`（按 unpkg → jsdelivr → npmmirror 顺序尝试），再把模板里的 CDN 地址改成本地 `/assets/...`，服务只读本地文件。全部下载失败时才回退到在线版本并打印警告。

```powershell
python main.py hgdb --draw                    # 首次会自动缓存资源
python main.py hgdb --draw --refresh-assets   # 强制重新下载
```

缓存目录约 1.4 MB，已在 `.gitignore` 里，删掉也会自动重建。

---

## 7. 与导师 VeriDG / 同门 GRM 的关系

- **导师 VeriDG**：`G=(V,E,Φ)` 是二元图，四条不变量和图上的检查都成立。本系统不是给它“加一层超图”，而是**把折进节点 schema 的 k 元合取前件恢复成超边原子**，并把反事实必要性从“遮 span”细化成“遮前件变量”。超图并不使闭包/安全退出从不可判定变可判定——这一点不能写进论文。
- **同门 GRM**：`D:\guideline-dx` 的规则抽取与执行层只作有限参考（变量注册表思想、ICV 思路），代码未复制；本项目的 schema、图算法、验证器、导出器全部独立实现。
- **输出预算**：GRM 的 med recommendation accuracy 低于 GPT-5.4 主要来自 recall 导向的穷举（rec/case 9.67 vs 3.45）。本系统没有把“多输出”当目标，而是把超边用于规则表示、精确撤回和符号—神经桥接。

---

## 8. 已知边界（必须写进论文 Limitations）

1. 接口层是人工整理的 32 条桥接规则，带出处但不是从文本抽出；统计时必须与抽取规则分开。
2. I1 只验证“引文真的在原文偏移处”，不验证“引文语义上支持该规则”；语义支持仍是 audited 而非 verified。
3. 本地小模型会漏抽修饰条件（平均前件长度偏低），变量归一也有误差；需要人工复核。
4. 强连通有两个口径：**指南模块层**由接口层保证单一强连通分量；**规则层**按变量中介依赖求 SCC，报告真实占比；**变量层**语义图（读 u → 写 v）另有独立 SCC 统计。不能把“整图连通”说成“所有规则都在一个大 SCC 里”。
5. 没有任何临床有效性验证；本项目只证明表示与推理管线可用。
6. 规则间关系（`RuleLink`）分两类来源，论文里必须分开统计：**确定性链接**来自“A 的结论变量出现在 B 的前件里”，本质是依赖弧的另一种表示，不构成新知识；**模型链接**才是真正补出的跨推荐关系。模型链接过了“引文能在原文定位”这一关，但引文存在 ≠ 语义正确，仍需人工抽查。
7. 实体对齐目前**只报告不合并**（当前 69 对可疑变量对）。自动合并一旦出错会悄悄改变规则语义，因此这一步交给人工确认。
8. 三路抽取的**文本来源不同**，统计时必须按 `origin` 分开：`guideline`（表格推荐，有 COR/LOE）、`local`（JSON 块级正文）、`global`（Markdown 章节正文）。后两路没有 COR/LOE，优先级由默认值决定，不能当作“指南推荐强度”。
9. 两路抽取会产生**同义规则**（同一句话在 JSON 块和 Markdown 章节里各出现一次）。`build` 会按键值签名去重，但建议保留 `by_origin` 统计，人为核对重复率，而不是只报总数。
10. 全局路的 `section_task` 是模型对“这一节管什么”的概括，属于**辅助信息**，没有引文锚定，不能当作证据使用。
