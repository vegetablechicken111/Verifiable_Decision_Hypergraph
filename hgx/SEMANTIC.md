# 语义校验层（semantic layer）

把 build 阶段的「查字面」升级成「查意思」，**符号检查全部保留**，语义分单独落盘。

- 只用**判别式模型**（NLI），推理阶段依旧零模型调用
- 默认关闭，`python -m hgx.semantic` 手动触发
- 不改 `build.py` 主流程、不改 `engine.py`

---

## 1. 快速开始

```powershell
# ① 不装模型，先跑通链路（词面近似，仅用于接线测试）
python -m hgx.semantic --backend fake --limit 20 --out out/semantic_scores_fake.json

# ② 真实 NLI（模型可用本地目录，避免联网）
python -m hgx.semantic --backend real --nli-model "C:\...\nli-MiniLM2-L6-H768" `
                        --out out/semantic_scores.json

# ③ 校准（需要人工标注 CSV：rule_id,task,label；task ∈ entail/contradiction/necessity）
python -m hgx.calibrate --scores out/semantic_scores.json --labels labels.csv --out out/calibration.json
```

测试：`python -m unittest tests.test_semantic`

---

## 2. 输出

`out/semantic_scores.json`

```json
{
 "graph_id": "58fed67eeae7f000",
 "config": {"nli_model": "...", "backend": "real", "tau_entail": 0.75},
 "calls": 4520,
 "rules": {
   "AF-R001-0": {
     "anchor": [
       {"var":"af_present","offset_hit":true,"concept":null,
        "entail":0.41,"neutral":0.52,"contradiction":0.07}
     ],
     "necessity": {"af_present":{"full":0.41,"masked":0.23,"delta":0.18}},
     "coref": [],
     "meta": {"guideline":"AF","origin":"guideline"}
   }
 }
}
```

| 字段 | 含义 |
|---|---|
| `offset_hit` | 引文能否按字符偏移在原文里找到（原有检查） |
| `concept` | 归一后的概念名（别名表 + 可选 UMLS 后端） |
| `entail/neutral/contradiction` | NLI 三分类概率 |
| `necessity.delta` | 遮掉该原子对应的原文片段后，蕴含下降多少 |
| `coref` | 代词 → 先行词（启发式，可换专用模型） |

---

## 3. 设计要点

**为什么前提用 `text` 而不是 `support_text`？**
`quote_start/quote_end` 是相对推荐原句的偏移；旧数据里的 `support_text` 常是上一段背景文字，拿错前提会让所有分数塌到 0。`semantic._premise_for()` 已处理这个优先级。

**为什么保留 `backend=fake`？**
没装模型时也能跑通端到端链路（README、CI、测试），真实分数再切换。fake 用词面重叠 + 否定词估计，只能验证接线，不能作为指标。

**阈值怎么来的？**
`SemanticConfig` 里的 `tau_*` 只是占位。必须用 300 条人工标注跑 `hgx.calibrate`，得到等渗回归 + ECE + 阈值；未校准的分数不能写进论文。

---

## 3.1 阈值与状态（章节级新图 a62f5b6，人工复核 120 条校准）

在章节级新图（1,981 条超边）上标注 120 条（**人工复核**：支持 88 / 部分 20 / 不支持 12），5 折校准后：

| 量 | 值 |
|---|---|
| AUC（支持 vs 其余，人工标签） | **0.617** |
| ECE（原始分） | **0.281** |
| ECE（等渗，out-of-fold） | 0.147 |
| 工作点·balanced（漏检=误报） | **0.16**（P=0.7872 / R=0.8409） |
| 工作点·safety（误报 3 倍代价） | **0.32**（P=0.8125 / R=0.7386） |

> 标注说明：120 条由 1 名标注员独立复核；与 AI 预标注一致 99/120（82.5%）、κ(human vs AI)=0.562，
> 推翻/修改 21 条。**只有一名标注员，还不能报 human-human κ**（需要第二人独立标注）。

> 阈值随图与标注重校：旧图（推荐表格提取、150 条 AI 预标注）得到 0.50；**本图人工标签得到 0.16**。
> 图从章节提取后原文变长、原始分被压低，不同标注集之间阈值差异也很大。

`out/calibration.json` 存了完整的等渗曲线、工作点与 ECE，可直接复查。

```python
SemanticConfig.from_calibration("out/calibration.json")                       # balanced
SemanticConfig.from_calibration("out/calibration.json", operating_point="safety")  # safety
SemanticConfig()                                                              # 默认 0.16（= 当前 balanced）
```

选哪个取决于"漏掉一条不支持的规则"和"多送一条去人工复核"哪个更贵。论文里报数时必须写明用的是哪个口径。

`SemanticConfig.tau_entail` 默认值为 **0.16**，与当前产物一致；换图后需重标并重校。
每个原子落一个状态：

| 状态 | 条件 |
|---|---|
| pass | 偏移命中 且 entail ≥ τ |
| pass_paraphrase | 偏移未命中，但 entail ≥ τ 且有概念链接 |
| (短引文) | 1–2 个词的引文（AF / HFrEF / LVEF, 41%-49%）按**上下文窗口的蕴含分**判：达标 pass，不达标 review；不再单列 short_quote |
| review | entail ≥ 0.6·τ，进人工队列 |
| reject | entail 太低，或 contradiction ≥ 0.9 |

在章节级新图（1,981 条规则 / 6,041 个原子）上的分布：**pass 4,825 / pass_paraphrase 67 / review 412 / reject 737**。
（短引文 <3 词共 677 条：pass 496 / pass_paraphrase 29 / review 129 / reject 23；把短引文按窗口蕴含分判定后，I1b 47.1% → **58.8%**。）

不改阈值重跑状态（不重新推理）：

```powershell
python -m hgx.semantic --rethreshold out/semantic_scores.json --out out/semantic_scores.json
```


---

## 3.2 接入 verify.py（I1b）


verify() 现在会在存在 out/semantic_scores.json 时自动追加一段 I1b_semantic_support：

| 字段 | 含义 |
|---|---|
| `rules_closed` / `closure_rate` | 所有原子都通过（pass / pass_paraphrase）的规则数 |
| `atom_status` | 各状态计数 |
| `atom_basis` | semantic / lexical 各多少 |
| `rejected_rules` | 含 reject 原子的规则（前 60 条） |

summary_line() 也会带上 I1b。

**旧版图（740 条规则）上的结果：**

```
I1 100.0% (708/708)  ...  I1b 51.5% (365/708)
```

字符级证据闭包 100%，语义支持只有 51.5%。差距说明：**引文能按字符搜到，不等于它支持这条规则**——
这正是论文 §4.6 里 A2 假设被违反的量化形式。

> 注意：I1b 要求规则内每个原子都通过，因此 12% 的原子级 reject 会放大成 ~48% 的规则级不通过。
> 报告时要区分原子级与规则级两个口径。


---

## 3.3 冲突判定改版（2026-12-09）

整句 NLI 判矛盾在本数据上是假阳性机器：跨指南 2,714 对候选里，NLI 打 1.00 的 top-10
全部不是真冲突（不应单用抗血小板 vs 应长期抗凝 在决策上完全一致）。

改成三步判定：

| 步 | 检查 | 不通过时的 reason |
|---|---|---|
| 1 | head.var 相同 | different_head |
| 2 | 布尔取值相反（True vs False） | same_polarity |
| 3 | 前件交集 / 并集 ≥ min_population_overlap（默认 0.5） | disjoint_population / weak_population_overlap |

数值前件互斥（eGFR≥30 vs <30）归为 mutually_exclusive_numeric——**互斥不是冲突**，
两条规则不可能同时触发。

跨指南 2,714 对的判定分布：

| reason | 数量 |
|---|---|
| same_polarity | 2,615 |
| disjoint_population | 62 |
| weak_population_overlap | 33 |
| mutually_exclusive_numeric | 4 |
| **真冲突** | **0** |

结论：AHA/ACC 这一族指南在决策层**互相不冲突**。冲突检测的价值主要在跨版本，
不在跨指南——这也解释了为什么单本指南的 100 对候选里一个正例都没有。

## 3.4 产物

| 文件 | 内容 |
|---|---|
| out/semantic_scores.json | 每条规则的锚定/必要性/共指分数与状态 |
| out/needs_review.jsonl | 待复核原子（284 条） |
| out/rejected.jsonl | 被拒绝原子（267 条） |
| out/invariants.json → I1b_semantic_support | 语义支持率与原子状态分布 |
| out/report.md → §3.1 | 报告里的语义小节 |

实体链接已接项目自带的 
registry 别名表（438 行归一逻辑），UMLS 后端与神经共指模型
仍是 TODO——两者都需要额外下载 0.5–1.5 GB 模型，且不影响当前结论。


## 3.5 神经共指（可选后端）

代词消解现在有两级：

| 级别 | 实现 | 覆盖 |
|---|---|---|
| 默认 | `resolve_coref_heuristic()`：同一段上一句的介词短语 | 零依赖，覆盖 50 条规则 |
| 可选 | `out/coref.json`（fastcoref `biu-nlp/f-coref`，347 MB，CPU 可跑） | 覆盖 61 条规则 |

神经共指放在独立 venv 里跑（主环境不装 fastcoref），产物是纯数据：

```powershell
.venv-coref\Scripts\python.exe tools/coref_annotate.py      # 生成 out/coref.json
python -m hgx.semantic --coref-cache out/coref.json ...        # 语义层读取缓存
```

实测：明确写出人群的段落（"Adults with hypertension and CKD ... These patients"）能正确指回；
"Such patients" 偶尔漏检。指南正文里代词本身不多——250 段里只有 12 段含可消解代词，
因此这一项对整体指标影响很小，它的价值在于把人群条件挂回去供 I2 使用。


## 3.6 概念合并：embedding 不能用来自动合并（负结果）

UMLS（scispacy）的模型源 S3 在本网络不可达，所以试了替代方案：用 PubMedBERT
sentence encoder 对 859 个变量做相似度聚类。结果是**不能自动化**：

| 阈值 | 候选对 | 问题 |
|---|---|---|
| 0.90 | 2,411 | 传递闭包会把 859 个变量并成 1 类 |
| 0.85 | 45,706 | 同上 |
| **0.95** | **200** | 仍混入反义/异单位对 |

典型错误（相似度极高但语义相反或不可合并）：

| 相似度 | A | B | 问题 |
|---|---|---|---|
| 0.998 | `cabg_over_pci` | `pci_over_cabg` | **语序决定方向**，两者相反 |
| 0.983 | `ahre_duration_hours` | `ahre_duration_minutes` | 单位不同 |
| 0.974 | `left_main_stenosis` | `no_left_main_stenosis` | 极性相反 |

加三道守卫（极性词、单位词、`X_over_Y` 反向）后：

- **可自动合并：4 对**（词元相同、仅语序不同的真同义）
- 需人工确认的候选：171 对
- 被守卫拦下：25 对

**结论**：概念归一继续以 `registry` 别名表为主（确定性、可审计）；
embedding 相似度只产出"建议清单"（`out/concept_merges.json`），不参与自动合并。
这条负结果同样适用于任何"用向量聚类做本体归一"的方案。

工具：`tools/merge_analysis.py`（离线，不参与主流程）。


## 3.7 I3b：决策级冲突需要"具体"的结论变量（负结果）

把冲突判定收紧到「同结论变量 + 取值相反 + 人群交集 ≥0.5」后，全图 250,278 对里还剩 6 对候选。
逐条看，6 对**全是假阳性**，原因不是判定逻辑，而是**结论变量太粗**：

| 变量 | A | B | 问题 |
|---|---|---|---|
| `lifestyle` | 推荐 DASH 饮食 | 不建议为护心而饮酒 | 同一"生活方式"口袋里的不同主题 |
| `monitoring` | 4–12 周复查血脂 | 不常规复查 LV 功能 | 不同监测对象 |
| `rhythm_control` | 节律控制可改善症状 | 决奈达隆在 NYHA III–IV 禁用 | 一个是策略、一个是具体药 |

根因在 `ontology.py`：它把 185 个 head 折叠到 23 个共享决策变量，方便跨指南对齐，
但代价是"同一决策"变成了很粗的口袋。

加一条 **generic head 守卫**（把 lifestyle / monitoring / rhythm_control 等 13 个通用变量排除在冲突判定外）后：

| 口径 | 数值 |
|---|---|
| 候选对 | 250,278 |
| 因 generic_head 排除 | 2,359 |
| same_polarity | 1,975 |
| 人群不相交 / 重叠不足 | 113 |
| 数值互斥（不是冲突） | 19 |
| **真冲突** | **0** |

**结论**：要让冲突检测有意义，结论变量必须够具体（`diet_recommended` / `alcohol_advice` 分开），
而不是折叠成 `lifestyle`。这条对图谱本体设计的影响，比语义模型本身更大。


## 3.8 UMLS 实体链接（已接通，覆盖面有限）

之前判断"UMLS 做不了"是**错的**——S3 一直可达，是 PowerShell 的 HEAD 请求失败让我误判。
重做后的链路：

1. `scispacy` 0.6.2 + `en_core_sci_sm`（装在 Python 3.12 的独立 venv，主环境不动）
2. 下载 UMLS 知识库 `umls_2022_ab_cat0129.jsonl`（**628 MB**，8 分钟）
3. **不用** scispacy 的 TF-IDF ANN 索引（要建 360 万概念的索引，实测 7.8 GB 内存、半小时以上，已中止）
4. 改用 `tools/build_umls_map.py`：流式扫 KB，只保留与本项目变量名/引文 n-gram 匹配的别名 → `out/umls_links.json`（610 条别名 / 759 个概念，30 秒）

匹配策略做过一次修正：

| 版本 | 覆盖率 | 精度 |
|---|---|---|
| 任意 2–4 元窗口匹配 | 40.0% | 差（`referral` → NYHA Class II） |
| **整串匹配 + 去后缀** | **11.5%** | 好（`ckd_stage_3` → C2316787、`fibrinolytic_therapy` → C0040044） |


### 为什么没上 ANN 索引（内存不够）

真正的实体链接需要 scispacy 的 TF-IDF ANN 候选生成器（360 万概念）。实测：

| 指标 | 实测值 |
|---|---|
| 进程常驻内存 | 8.9 GB 且仍在增长 |
| 累计 CPU 时间 | 124 秒（20 分钟里大部分时间在交换） |
| 本机内存 | 总量 15.3 GB，构建时空闲仅 1.6 GB |

进程进入交换后无法完成，已中止。**这是内存限制，不是网络或依赖问题**——
换一台 32 GB 以上的机器，`tools/umls_ann_link.py` 可直接跑。

### 2026-12-17：不用 ANN 把覆盖率从 9.3% 提到 38.8%

旧匹配只查「整串原名」，而变量名是 `af_present`、`lvef`、`hypertension` 这类速记，
九成原子拿不到 CUI。做了四处改动（都不需要 ANN 索引）：

| 改动 | 说明 |
|---|---|
| 缩写展开 | `tools/build_umls_abbr.py` 从指南正文的 "全称 (缩写)" 抽 216 条缩写表并手工补常见项（AF→atrial fibrillation、LVEF→left ventricular ejection fraction…）。缩写**只查展开后的全称**——不能查缩写本身：UMLS 里 CCD=颅骨锁骨发育不全、HF=胎儿水肿 |
| 允许单词别名 | 重建 `out/umls_links.json`（933 条别名），之前只保留多词短语，`hypertension`/`diabetes` 全漏 |
| 停用词 | 泛词（setting / condition / plan / timing / procedure / community…）不查，避免指向无关概念 |
| 仍然不做 | 任意 n-gram 窗口匹配（试过，会出 `referral`→NYHA Class II 这种假链接） |

结果：**596 → 2375** 个原子拿到 CUI；`verify` 的 `cui_rate` **9.3% → 38.8%**（2309/5949）。
抽 25 条人工看，大部分合理（hypertension→C0020538、af_present→C0004238、lvef→C0428772），
少数泛词仍会指向通用概念（hospitalization→Hospitalization、contraindication→Contraindication）。
CUI 只用于报告口径与 `pass_paraphrase` 判定的辅助，不影响 I1b 的 pass/reject 状态。

## 3.9 I5：语义必要性（遮原文片段）

`check_minimality` 遮的是**变量**（删掉这个前件，结论还成立吗）；I5 遮的是**原文片段**
（删掉这段依据，蕴含还成立吗）。两者互补：

| 口径 | 指标 | 值 |
|---|---|---|
| 符号（counterfactual_necessity） | 必要 | **88.4%** |
| 语义（I5，新图） | 必要 | **27.2%**（658/2,421 原子，阈值 0.18） |

符号版明显偏高——它只看变量层，删掉一个前件往往还能从别的路径推出结论；
语义版直接看证据，更接近"这条依据是否真的承重"。

**2026-12-17 重新标注**：在新图上按 delta 分层抽了 100 条（高 40 / 中 30 / 低 30），
人工标注 **71 条必要 / 29 条冗余**（单标注员）；label=1 的 delta 均值 0.293，label=0 为 0.077。
校准阈值 **0.18**（P=0.927 / R=0.535，漏检=误报同价口径），已写进 `SemanticConfig.delta_necessity`
默认值，`calibration.json` 的 `tasks.necessity` 也有记录。

> 注意：抽样是**按 delta 分层**的（不是随机样本），所以阈值的代价曲线有偏；
> 且只有一名标注员，还没有 human-human κ。旧图的 50 条（45:5）标注已被这次替换。

## 3.10 模型选型：更大的模型反而更差（负结果）

试了 `cross-encoder/nli-deberta-v3-base`（703 MB，CPU 跑 894 秒）与现有的 MiniLM（313 MB，264 秒）：

| 模型 | AUC（150 条标注） | 最佳 F1 | 原子 pass / reject |
|---|---|---|---|
| **MiniLM** | **0.754** | **0.862** | 1,975 / 267 |
| DeBERTa-v3-base | 0.634 | 0.428 | 648 / 1,856 |

原因很清楚——DeBERTa 把 **126/150** 个样本判成 neutral：

| 模型 | entail 均值 | top-label 分布 |
|---|---|---|
| MiniLM | 0.621 | entail 113 / neutral 28 |
| DeBERTa | 0.133 | **neutral 126** / entail 17 |

验证：在 40 条样本上把假设从 `af_present is present` 换成原文引句，DeBERTa 的蕴含均值从
**0.178 升到 0.609**。所以**瓶颈在假设的措辞，不在模型大小**。

结论：继续用 MiniLM。要真正提升，需要按变量类型做模板化 verbalization（或引入改写模型，
但那违背"验证链里不放生成式模型"的设计），不是换更大的 NLI。

---

## 4. 扩展到 UMLS / 共指模型

| 组件 | 现状 | 替换方式 |
|---|---|---|
| 实体链接 | `SimpleLinker`：内置 30 个临床同义词 + 上下位表 | 实现同名 `link()` / `related()`，内部接 scispacy UMLS 或 SapBERT |
| 共指 | `resolve_coref_heuristic()`：上一句介词短语 | 换成 maverick-coref / coreferee，保持返回 `{pronoun, antecedent}` |
| NLI | `NliScorer`：transformers 三分类 | 换模型只需改 `--nli-model` |

---

## 5. 已知限制

- 目前只在**旧版图**（740 条超边）上验证；新版 `deep_extract` 产物的规则形如 `L-000xx`，`text` 字段可能是块文本，需要复核 `_premise_for` 的取值。
- 实体链接只覆盖内置词典，没有接 UMLS；概念覆盖率低是当前最大短板。
- 必要性只对 `quote_start >= 0` 的原子生效；引文未定位的原子会被跳过（应在报告里单列）。
- 未接入 `verify.py`：目前是**旁路打分**，`invariants.json` 不受影响。
