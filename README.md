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

导师 VeriDG 稿的四条不变量被落成了图上的确定性检查，而不是“再问一次 LLM”。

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
python main.py build --chunk-mode tree                  # 组装超图 + 依赖图 + SCC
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
- `out/validation.json`：一致性校验报告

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

### 3.3 接口层（强连通的来源）

从文本抽出的规则只读患者事实、写治疗决策，四个指南天然互不相连。跨指南的真实临床耦合被写成 `origin="interface"` 的超边，每条带 `citation`，**与抽取规则分开统计**：

```
HTN --bp_category--> HF --hf_type--> AF --oac_recommended--> CAD --ascvd--> HTN
bleeding_risk → dapt_duration → dapt → triple_therapy → bleeding_risk
bp_target → bp_controlled → treatment_intensification → bp_target
```

`build.py` 用变量重建规则依赖 `r → r' iff head(r) ∈ tail(r')`，再跑 Tarjan 求 SCC。这不是看 `edges` 字段得来的——GRM 的实测里 8,500 条 gate→gate 边跨规则为 0，但变量层有 5,265 条隐式依赖和 13 个非平凡 SCC。本系统直接建变量层依赖。

---

## 4. 四条不变量怎么检查

| 不变量 | 检查方式 |
|---|---|
| I1 证据闭包 | 每个 tail 原子和 head 都必须有引文，且 `text[start:end]` 与引文归一后相等 |
| I2 上下文合法性 | 跨域读取派生变量必须有接口层桥接或显式 `license`；患者事实（年龄、eGFR、AF、HF…）不受限 |
| I3 冲突可消解 | 按 head 变量建索引，只在同变量的桶内两两比较；尾不相交或优先级不同即算可消解 |
| I4 安全退出 | 高风险动作要有尾集包含于触发尾的退出超边，或有一条读取该动作本身的退出超边 |

额外审计：**反事实必要性**。给每条规则造一个满足其尾集的“见证患者”，遮掉一个前件变量重跑引擎；结论消失则该原子必要。这是确定性符号计算，不调用 LLM。

统计口径在 `out/invariants.json`，摘要在 `out/report.md`。

## 4.1 本次构建实测

> 这是加入“章节/COR/LOE 上下文 + 文献编号清洗 + 降级重试”之后的一轮结果。
> 提示词已升到 v5，下次重新抽取后数字还会变化，以 `out/invariants.json` 为准。

| 指标 | 数值 |
|---|---|
| 指南推荐 | 660 条；真正抽取覆盖 649 条（98.33%），fallback 11 条（1.67%） |
| 超边 | 658 抽取 + 11 fallback + 32 接口 + 43 自动安全出口 − 9 重复 = 735 |
| 变量 / 依赖弧 | 745 / 2327 |
| 平均前件长度 | 2.490 |
| I1 证据闭包 | 99.15%（697/703 规则；2473 槽位都有引文，2467 个偏移可回查；含 33 条保守引文修复） |
| I2 上下文合法性 | 100%，但本轮真正审计的跨域派生读取为 **0** 条（93 次全是患者事实豁免，`sample_warning=True`，不能当强证据） |
| I3 冲突可消解 | 95.62%（284/297 对；时间性不同已纳入消解，仍有 13 对是不同药物选择） |
| I4 安全退出 | 补全后 100%；**原始抽取覆盖仍为 34.71%**，自动出口 43 条 |
| 反事实必要性 | 87.68%（1496/1781 前件原子） |
| 规则层最大 SCC | 16 / 735（2.18%），5 个非平凡 SCC，29 条规则在环里，**最大 SCC 含否定** |
| 变量层最大 SCC | 7 / 745（0.94%） |
| 指南模块层 | 4 个模块、12 条有向流全部存在 → **强连通** |

**I1 未闭包的是 6 条**：其中 4 条是模型把“溶栓/血管内治疗”脑补成引文 `acute ischemic stroke`（原文没有这句话），另外 2 条是删掉文献编号或改写措辞。这类**语义脑补不能自动修复**，保留为违规并转人工复核，比伪造一个原文位置更诚实。

> 口径说明：`fallback` 是“模型没返回规则、转人工复核”的审计占位，自动安全出口是结构性兜底。两者都不能算作模型抽取得分；因此本表同时给出“原始抽取覆盖”和“补全后覆盖”。

本次已落地的 P0 项：

- 值归一化：`uncertain` 不再和 `True` 制造假冲突；`bp_target` 按收缩压/舒张压分量比较。
- I2 新口径：同时报告总跨域读取、患者事实豁免数、真正审计数，并在样本过小时给出警告。
- fallback：模型未返回规则的推荐保留为 `origin=fallback` 的人工复核节点，不再静默丢失。
- 引文修复：对改写/少空格/缩写展开的引文做保守的原文窗口修复，当前 33 条已回查到原文；4 条模型脑补的引文不伪造修复，保留违规。
- 自动安全出口：按 Algorithm 4 为高风险规则补 `origin=safety_exit` 的转诊出口，并单独报告原始抽取覆盖率。
- 患者适配层：`patient-template` 生成模板，`run --patient` 支持 JSON/单行 CSV，并报告缺失变量。
- Neo4j 自动上传：`upload` / `export --upload`，关系带稳定 `rid`，避免多重 `TAIL`/`EVIDENCED_BY` 被合并。

**注意**：本轮构建的最大 SCC **含有否定前件**（`negation_free_in_giant=false`，如 `AF-R024` 的“非风湿性二尖瓣狭窄/非机械瓣”、`CAD-R216` 的“非高出血风险”），所以**不能无条件声称最小不动点良定义**；这一点必须在论文里如实说明。这个标志会随抽取结果变化，每次构建后都要重新读取，不能引用上一轮的结论。强行让所有规则落在同一个 SCC 需要编造临床依赖，本项目没有这么做。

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
