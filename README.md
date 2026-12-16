# 超图规则推理专家系统（Verifiable Decision Hypergraph, VDH）
> 说明：NLP 后处理层与 `--fuse-llm` 已移除。当前流程是「Tree 切分 → 抽取 → 确定性组装 → 校验/导出」，模块名已中文化。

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

