# 指南知识图谱基线（LightRAG / GraphRAG）

本目录是 2026-12 月「四本 AHA/ACC 指南 → 知识图谱」工作的全部产物，供对照 VeriDG / VDH 使用。

- 数据来源：仓库内 `parsed_guidelines/` 下 5 份 MinerU markdown（四本指南，冠心病含 2023 慢性 + 2025 ACS 两份）
- 构建时间：2026-12-07（LightRAG 94 分钟；GraphRAG 约 24 小时）
- 用途：作为「图谱类方法」的基线，与 VDH 的规则超图做成本 / 结构 / 可执行性对比

---

## 1. 目录内容

```
kg/
├── lightrag/lightrag_graphs.zip    五张 LightRAG 图（GraphML，解压后 ~13 MB）
├── graphrag/<book>/                五份 GraphRAG 索引
│   ├── entities.parquet            实体
│   ├── relationships.parquet       关系
│   ├── communities.parquet         社区划分
│   ├── community_reports.parquet.gz  社区摘要（gzip 压缩，约 26 MB）
│   ├── settings.yaml               该份的完整构建配置
│   └── stats.json                  各阶段耗时与内存
├── tables/
│   ├── final_four_guideline_table.csv   主表（每本指南的实体/关系/规则数）
│   ├── evalA_per_recommendation.csv     660 条推荐逐条对照
│   ├── evalA_summary.json               汇总
│   └── csv_exports.zip             25 个 CSV（图谱导出，Excel 可直接看）
├── scripts/                        复现脚本与配置
│   ├── lightrag_build.py           LightRAG 建图（含节流 embedding、实体类型指引）
│   ├── sf_proxy.py                 SiliconFlow 本地代理（限流 + 关思考）
│   ├── graphrag_settings.yaml      GraphRAG 配置模板
│   ├── clinical_entity_guidance.txt 临床实体类型清单
│   ├── export_csv.py               图谱导出为 CSV
│   └── final_table.py              生成主表
└── logs/run_all_rest.log           构建时间线（每份文档的开始/结束时间）
```

`<book>` 取值：`htn`（高血压 2025）、`af`（房颤 2023）、`hf`（心衰 2022）、`cad1`（冠心病 2023）、`cad2`（ACS 2025）。

---

## 2. 配置

两边在**切块、温度、思考开关、实体类型**四项上严格一致；生成模型与 embedding 因配额限制不同。

| 配置项 | LightRAG | GraphRAG |
|---|---|---|
| 生成模型 | `nvidia/nemotron-3.5-lightning-30b-a3b` | `XingChenAGI/Xing4.1-Preview` |
| 向量模型 | `nvidia/nemotron-3.5-embed-8b`（4096 维） | `BAAI/bge-m3`（1024 维） |
| 切块 | 1200 tokens / 重叠 100 | 1200 tokens / 重叠 100（`o200k_base`） |
| 温度 | 0 | 0 |
| 思考 | 关闭（`reasoning_effort=none`） | 关闭（`enable_thinking=false`） |
| 实体类型 | 临床清单（guidance 文本） | 同一份清单（强制枚举） |
| 抽取轮数 | **0（gleaning=0）** | **1（max_gleanings=1，框架默认）** |
| 单次最大生成 | 4096 tokens | 4000 tokens |
| 社区层 | 无 | 有（589–893 个社区摘要） |

> 生成模型不同是因为 NVIDIA 免费端点配额耗尽后改用 SiliconFlow（免费）通道；这一差异只影响具体实体数量，不影响成本量级（11 倍）与关系密度（2 倍）的结论。

---

## 3. 结果

### 主表

| 指南 | VDH 规则 | LightRAG 实体 | LightRAG 关系 | 关系/实体 | 书目噪声 | GraphRAG 实体 | GraphRAG 关系 | 社区 |
|---|---|---|---|---|---|---|---|---|
| 高血压 2025 | 96 / 101 | 2,636 | 1,960 | 0.74 | 1.1% | 2,827 | 5,400 | 589 |
| 房颤 2023 | 176 / 178 | 3,263 | 2,859 | 0.88 | 0.0% | 4,102 | 9,169 | 869 |
| 心衰 2022 | 149 / 157 | 3,887 | 3,418 | 0.88 | 1.1% | 4,429 | 8,305 | 893 |
| 冠心病 2023 | 130 / 133 | 3,222 | 2,332 | 0.72 | 0.0% | 3,748 | 7,516 | 791 |
| ACS 2025 | 90 / 91 | 2,226 | 1,743 | 0.78 | 1.2% | 2,730 | 5,476 | 540 |
| **合计** | **641 / 660** | **15,234** | **12,312** | — | **≈0.7%** | **17,836** | **35,866** | **3,682** |

### 成本

| 系统 | 模型调用 | 墙钟时间 | 说明 |
|---|---|---|---|
| VDH | 约 100 次 | 约 10 分钟 | 660 条推荐 → 743 条超边 |
| LightRAG | 约 1,000 次 | 94 分钟（5 份） | 5 张图 |
| GraphRAG | 11,348 次对话 + 1,591 次 embedding | 约 24 小时 | 另有 3,682 份社区报告 |

### 三条观察

1. **关系密度**：GraphRAG 每个实体 1.88–2.24 条关系，LightRAG 0.72–0.88。GraphRAG 的图更稠密，并额外产出社区摘要层，代价是约 11 倍调用量。
2. **书目噪声是配置问题，不是方法问题**：给临床实体类型约束后，LightRAG 的「作者/学会」类实体从 25.7% 降到 0.7%；GraphRAG 为 0.35%。不约束时开放图谱会把编写委员会名单当成实体。
3. **可执行性无法对比**：两个图谱系统都不具备执行机制，只有 VDH 能输出可执行决策 + 字符级证据 + 缺值时阻塞。对比表里这一栏应写「不适用」，不能写 0 分。

---

## 4. 如何使用

### LightRAG 图（GraphML）

```python
import zipfile, networkx as nx, io
with zipfile.ZipFile("kg/lightrag/lightrag_graphs.zip") as z:
    with z.open("kg2_htn.graphml") as f:
        g = nx.read_graphml(f)
print(g.number_of_nodes(), g.number_of_edges())
for node, data in list(g.nodes(data=True))[:3]:
    print(node, data.get("entity_type"), (data.get("description") or "")[:80])
```

节点属性：`entity_type`、`description`、`source_id`（来源 chunk）、`file_path`。

### GraphRAG 索引（Parquet）

```python
import pandas as pd
ent = pd.read_parquet("kg/graphrag/htn/entities.parquet")
rel = pd.read_parquet("kg/graphrag/htn/relationships.parquet")
com = pd.read_parquet("kg/graphrag/htn/communities.parquet")
print(len(ent), len(rel), len(com))
print(ent[["title", "type", "description"]].head())
```

### 纯文本查看

`scripts/export_csv.py` 可把上述两类产物导出为 UTF-8 BOM 的 CSV（Excel 可直接打开）。

---

## 5. 复现

```powershell
# LightRAG（单份文档）
python scripts/lightrag_build.py <指南.md> --out kg2_htn --concurrency 6 \
    --guidance-file scripts/clinical_entity_guidance.txt

# GraphRAG：以 scripts/graphrag_settings.yaml 为模板建项目，
# 把指南 markdown 放到 input/ 下，然后
python -m graphrag index --root <项目目录>
```

工程注意事项（不写清楚会踩坑）：

1. **SiliconFlow 免费端点约 19 次/分钟**，需用 `scripts/sf_proxy.py` 节流，否则大量 429。
2. **推理模型必须关思考**，否则 token 全烧在 reasoning 上、`content` 返回空。
3. **本机有系统代理**，访问本地端口会被劫持导致卡死，必须设 `NO_PROXY=127.0.0.1,localhost`。
4. LightRAG 的实体类型必须通过 `addon_params={"entity_types_guidance": ...}` 传，传 `entity_types` 列表在 1.5.8 会被静默忽略。

---

## 6. 已知限制

- 两套系统使用了不同的生成模型（见第 2 节说明），因此不是严格的「控制变量」对比。
- 未做人工评估：没有条件级保真度、没有临床正确性标注、没有 κ。
- 没有临床有效性验证；本目录只证明「文本 → 图谱」管线可用与成本量级。
- GraphRAG 的 `community_reports.parquet`（约 27 MB 全文）未纳入版本库，需要时可在本地重新生成。

---

## 7. 相关文档

仓库外的分析文档（本目录只放数据与脚本）：

- 四本指南最终结果：`四本指南_最终结果_2026-12-08.md`
- 三方对比（含结论修正）：`三方对比_2026-12-05.md`
- arity 口径实验：`arity口径实验_2026-12-03.md`
- VDH 仓库核对：`VDH仓库核对与NVIDIA实测.md`
