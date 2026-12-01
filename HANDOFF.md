# 交接说明：超图规则推理专家系统（VDH）

> 状态：**端到端管线可运行，一次完整实验已跑完，结果可复现**。
> 还差三层：①语义正确性收尾 ②评测实验 ③论文级形式化与主张。
> 接手前先读本文 + `README.md`，不要重跑抽取（缓存已有 143 条）。

---

## 1. 现在已经做了什么

### 1.1 管线（全部在 `D:\hypergraph专家系统`）

| 阶段 | 文件 | 做了什么 |
|---|---|---|
| 解析 | `hgx/parse_guidelines.py` | 解析 5 份 MinerU 指南的 HTML 推荐表 → 660 条 `{COR, LOE, 正文, 章节, 行号, 支持文本}`，保留字符偏移 |
| 抽取 | `hgx/llm.py`、`hgx/extract.py` | 本地 OpenAI-compatible 端点，few-shot + 受控词表，内容寻址缓存，JSON 修复，并发；630 条超边 |
| 归一 | `hgx/registry.py`、`hgx/enrich.py`、`hgx/ontology.py` | 变量别名归一；正则回补 119 个漏抽条件；把 196 个自造 head 折叠到 23 个共享决策变量 |
| 接口层 | `hgx/linkage.py` | 32 条人工跨指南桥接超边，每条带 citation，`origin=interface`，与抽取规则分开统计 |
| 图算法 | `hgx/graph.py` | 变量中介依赖 `r→r' iff head(r)∈tail(r')`；迭代 Tarjan SCC（规则层 + 变量层） |
| 验证 | `hgx/verify.py` | I1–I4 确定性检查 + 反事实必要性（遮前件变量重跑引擎） |
| 推理 | `hgx/engine.py` | 三值逻辑 T/F/U、COR 优先级冲突裁决、provenance、why-not、撤回 |
| 导出 | `hgx/export_neo4j.py`、`hgx/viz.py`、`hgx/report.py` | Neo4j CSV + Cypher、离线 HTML、Markdown 报告 |
| 入口 | `main.py`、`hgx/cli.py` | `doctor/parse/extract/build/verify/export/run/status/all` |
| 测试 | `tests/test_core.py` | 10 个单测，当前全过 |

用户刚改过各文件注释，**没有功能改动**：我重建后 `graph_id` 仍是 `3fc0baaa26f74ec0`，指标完全一致。

### 1.2 最终实测（`out/invariants.json`，`out/report.md`）

| 指标 | 数值 | 解读 |
|---|---|---|
| 推荐覆盖 | 626/660（94.8%） | 30 条模型没返回规则 |
| 超边 | 630 抽取 + 32 接口 = 658（去重后） | |
| 变量 / 依赖弧 | 895 / 3127 | |
| 平均前件长度 | 2.65 | 比 GRM 的 3.10 略低 |
| I1 证据闭包 | 98.7%（618/626） | 8 条有未锚定槽位 |
| I2 上下文合法性 | 100%（2/2） | **指标过弱**：把多域共享变量视为 patient fact 后几乎不触发 |
| I3 冲突可消解 | 86.3%（416/482） | head 索引把 216,153 对剪到 482 对（448×） |
| I4 安全退出 | 34.4%（45/131） | 最大真实短板 |
| 反事实必要性 | 87.9%（1480/1683） | |
| 规则层 SCC | 616 个，最大 35/658（5.3%），48 条在环里 | 不是强连通 |
| 变量层 SCC | 最大 10/895（1.1%） | |
| 指南模块层 | 4 模块 × 12 有向流全存在 | **强连通成立** |
| 示例推理 | 97 条规则触发、96 个结论、1 冲突、416 条因缺值阻塞 | |
| 撤回 | 去掉 `af_present`：96→69 结论，27 条规则受影响，局部性=True | |

### 1.3 复现命令

```powershell
cd D:\hypergraph专家系统
python -m unittest discover -s tests -q
python main.py build
python main.py verify
python main.py export
python main.py run --explain oac_recommended
```

`reasoning_effort=minimal` 已在 `.env`（实测 56.7s → 28.3s，JSON 仍完整）。缓存 143 条在 `data/cache/`，不要删。

---

## 2. 结果诊断：哪些是真实问题，哪些是指标假象

1. **I3 的 66 个未消解冲突里，26 个是 `True` vs 字符串 `"uncertain"`**，不是临床冲突。头部取值里只有 8 个 `"uncertain"`，却制造了 26 对冲突。另有 `bp_target` 的 `<130 mm Hg` / `<130/80` / `<80 mm Hg` 三种写法。这是**值归一化 bug**，修完 I3 可到约 98%。
2. **I2 100% 是假象**。修正口径时把“出现在两个以上指南的变量”全部当成共享患者事实，导致只检查了 2 处。需要重新定义：区分“患者事实”与“派生的决策变量”，后者跨域必须桥接。
3. **416 条被阻塞不是引擎 bug**。规则尾集共 521 个变量，示例患者只给了 20 个；缺 `known_af_history`、`intracardiac_rhythm_device` 等。这是**患者状态模式/EHR 适配器缺失**。
4. **I4 34.4% 是真实阴性结果**，与 GRM 图里 0 个 `has_fallback`、12 个 arbiter 未接线一致。不能靠放宽指标掩盖。
5. **规则层不强连通**。5.3% 高于 GRM 实测的 57/1632≈3.5%，但远非用户“最好强连通”的期待。只有模块层强连通成立。
6. **最大 SCC 内含否定前件**（全图 27 个 negated atom），所以**不能声称最小不动点良定义**；这是与 GRM 稿不同的边界。
7. **接口层 32 条是人工的**，带 citation，不是文本抽取；统计必须分开。

---

## 3. 还差什么（按优先级，带验收标准）

### P0 — 不修不能对外说“完成”

| # | 任务 | 具体位置 | 验收 |
|---|---|---|---|
| 1 | 值归一化：`uncertain/maybe` → 三值 `unknown` 并从冲突对里排除；`bp_target` 归一化到单一 `<130/80` | `hgx/registry.py::normalize_value`、`hgx/build.py::head_conflicts` | I3 ≥ 98%，且没有 `True vs uncertain` 类型的冲突 |
| 2 | 重定义 I2：显式维护“患者事实白名单”，派生决策变量跨域才检查 | `hgx/verify.py::check_context`、`hgx/registry.py::PATIENT_FACTS` | 检查数从 2 升到几十，比例仍需可解释 |
| 3 | 补 30 条未抽取推荐的 fallback（规则化兜底或重试不同 batch） | `hgx/extract.py::extract_all` | 覆盖率 ≥ 99% |
| 4 | 修 8 条 I1 未闭合：ontology/enrichment 改变量后要保留可回查的 quote | `hgx/ontology.py::apply`、`hgx/enrich.py::enrich`、`hgx/verify.py::check_evidence` | I1 = 100% |
| 5 | 患者状态模式 + EHR 适配器：521 个尾集变量的类型/单位/缺失策略/时间戳 | 新模块 `hgx/patient.py` | 示例患者能覆盖高频变量，阻塞数从 416 降到可解释范围 |
| 6 | 安全退出系统化：为所有高风险 head 生成带出处或带 policy 的出口 | `hgx/linkage.py`、`hgx/verify.py::check_safe_exit` | I4 ≥ 80%，或明确报告为阴性结果并写进 Limitations |
| 7 | 安全：`.env` 已被 staged（含 API key），`git rm --cached .env`；`.gitignore` 已写 | git | `git status` 里不再出现 `.env` |
| 8 | Neo4j 实际导入并验证（7687 已在监听） | `out/neo4j/import.cypher`、`queries.cypher` | 浏览器能跑通查询，节点数对上 658 |

### P1 — 决定能不能写成论文

| # | 任务 | 理由 |
|---|---|---|
| 9 | 三表示消融：树 / 二元图 / 超图，同规则同数据 | 文档 9.3 的 P0 实验，目前完全没做 |
| 10 | 等预算药物推荐评测（top-k 对齐） | GRM 里 med rec acc 0.779 vs GPT 0.969、rec/case 9.67 vs 3.45；必须证明负资产来自输出预算而非知识失败 |
| 11 | ICV 评测协议：注入冲突，测撤回正确率 / 最小性 / 解释长度 | `out/invariants.json` 只有结构性数字，没有评测 |
| 12 | 时间截断实验 | 2609.13454 指出的 hindsight bias，审稿人最容易一击致命 |
| 13 | 规则级依从性与医生盲评 | DECIDE-AI / 组件级依从；解释忠实性 |

### P2 — 主张层面的收尾

| # | 任务 |
|---|---|
| 14 | 如果用户坚持“强连通”：用**临床监测反馈**（用药→复查→再评估→调药）构造有出处的环，不要造边；并如实报告最终 SCC 占比 |
| 15 | 否定分层分析（27 个 negated atom），明确 least fixpoint 的适用边界 |
| 16 | 论文形式化：VDH 定义、四条不变量的形式化、复杂度主张（448× 剪枝）、Prop 1 修正为“无锚定出口的环不可编译” |
| 17 | Limitations 五条：接口层人工、I1 只查形式不查语义、I4 低、最大 SCC 含否定、无临床验证 |

---

## 4. 接手注意事项

- **不要重跑 `extract`**：143 条缓存已覆盖全部 132 个 batch，重跑是秒级；删缓存会再花约 42 分钟。
- **不要复制 `D:\guideline-dx` 的代码**：那只是有限参考（变量注册表、ICV 思路），本项目的 schema/图算法/验证器/导出器都是独立实现。
- **不要编数字**：所有指标来自 `verify.py` / `report.py`。导师 VeriDG 稿的数字和 GRM 的占位符不能当证据。
- **不要把“超图使不变量从不可判定变可判定”写进论文**：二元图上闭包与安全退出本就可查；真正的增量是 n 元前件的原子表示和遮前件的确定性反事实审计。
- **产物位置**：项目内 `data/`、`out/`；耐久副本 `D:\openresearch\files\experiment\hypergraph-vdh\`。
