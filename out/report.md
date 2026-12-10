# 可验证决策超图（VDH）构建报告

图 id `58fed67eeae7f000`  ·  740 条超边  ·  859 个变量  ·  2769 条规则依赖  ·  巨 SCC 40 条（5.4%）

## 1. 规模与覆盖

| 指标 | 数值 |
|---|---|
| 指南推荐条目 | 660 |
| 被至少一条超边覆盖 | 660（100.0%） |
| 真正抽取覆盖 | 612（92.7%） |
| fallback 兜底 | 48（7.3%） |
| 抽取超边 | 620 |
| fallback 超边 | 48 |
| 接口层超边（人工，带出处） | 32 |
| 自动补全安全出口 | 48 |
| 去重后总数 | 740 |
| 变量 | 859 |
| 前件原子总数 | 1841 |
| 平均前件长度 | 2.488 |

| 指南 | 抽取覆盖 | fallback | 条目 | 总覆盖率 |
|---|---|---|---|---|
| AF | 176 | 2 | 178 | 100.0% |
| CAD | 220 | 4 | 224 | 100.0% |
| HF | 149 | 8 | 157 | 100.0% |
| HTN | 67 | 34 | 101 | 100.0% |

## 2. 结构

### 2.1 前件长度分布

| 前件数 k | 超边数 |
|---|---|
| 1 | 172 |
| 2 | 238 |
| 3 | 185 |
| 4 | 102 |
| 5 | 29 |
| 6 | 13 |
| 7 | 1 |

### 2.2 被读取最多的变量（超图的“共享状态”）

| 变量 | 被读取次数 |
|---|---|
| af_present | 192 |
| ccd_present | 132 |
| hf_present | 106 |
| acs_present | 83 |
| hypertension | 74 |
| clinical_recommendation_pending | 48 |
| hf_type | 45 |
| lvef | 42 |
| age | 41 |
| revascularization | 28 |
| oac_recommended | 24 |
| rhythm_control | 22 |
| nyha_class | 20 |
| diabetes | 17 |
| adult | 17 |

### 2.3 强连通分量

| 指标 | 数值 |
|---|---|
| 节点（规则） | 740 |
| 依赖弧 | 2769 |
| SCC 总数 | 697 |
| 非平凡 SCC（>1） | 3 |
| 落在环里的规则 | 46 |
| 最大 SCC | 40 |
| 最大 SCC 占比 | 5.4% |
| 最大 SCC 内无否定 | True |
| 最大的几个 SCC | [40, 3, 3] |

### 2.3b 变量层语义递归

| 指标 | 数值 |
|---|---|
| 变量节点 | 859 |
| 语义弧（读 u → 写 v） | 1409 |
| 非平凡 SCC | 2 |
| 落在环里的变量 | 13 |
| 最大 SCC | 10 |
| 最大 SCC 占比 | 1.2% |

### 2.4 指南间的变量流（跨指南耦合）

| 方向 | 共享变量（前 8 个） |
|---|---|
| AF->CAD | bleeding_risk, contraindication, diagnostic_testing, gdmt, lifestyle, oac_recommended, triple_therapy |
| AF->HF | bleeding_risk, diagnostic_testing, gdmt, rhythm_control |
| AF->HTN | contraindication, diagnostic_testing, lifestyle |
| CAD->AF | antiplatelet_therapy, contraindication, dapt, diagnostic_testing, gdmt, hospitalization, lifestyle, monitoring |
| CAD->HF | bp_target, diagnostic_testing, gdmt, hospitalization, revascularization |
| CAD->HTN | ascvd, contraindication, diagnostic_testing, lifestyle |
| HF->AF | contraindication, diagnostic_testing, gdmt, hf_type, lifestyle, monitoring, oac_recommended, renal_dose_review |
| HF->CAD | contraindication, diagnostic_testing, gdmt, lifestyle, oac_recommended, revascularization, statin |
| HF->HTN | bp_controlled, contraindication, diagnostic_testing, lifestyle |
| HTN->AF | diagnostic_testing, hospitalization, lifestyle, monitoring, revascularization |
| HTN->CAD | bp_category, diagnostic_testing, lifestyle, revascularization |
| HTN->HF | bp_target, diagnostic_testing, hospitalization, revascularization |

## 3. 四条不变量（确定性检查，无 LLM 参与）

| 不变量 | 通过 | 比例 | 口径 |
|---|---|---|---|
| I1 证据闭包 | 708/708 | 100.0% | 槽位锚定 100.0%；偏移校验 2489/2489 |
| I2 上下文合法性 | 1/1 | 100.0% | 总跨域读取 71，患者事实豁免 70，接口桥接 1 |
| I3 冲突可消解 | 260/261 | 99.6% | head 索引把 273,430 对剪到 261 对（1047.6×） |
| I4 安全退出 | 122/122 | 100.0% | 原始抽取覆盖 47/122（38.5%）；自动补 48 条出口 |
| 反事实必要性 | 1496/1781 | 84.0% | 遮掉一个前件变量后重算，结论是否仍成立 |

接口层超边 32 条，带出处 32 条（100.0%）。

### 3.1 语义支持（I1b，冻结 NLI 模型）

| 指标 | 数值 | 比例 | 口径 |
|---|---|---|---|
| I1b 语义支持 | 365/708 | 51.5% | 规则内每个原子都需通过（pass / pass_paraphrase） |
| 原子状态 | pass 1975 / review 262 / reject 252 |  | 共 2489 个原子 |
| 判断依据 | semantic 2091 / lexical 398 |  | lexical 只判引文是否在原文里，不计入语义支持 |
> 对比：字符级证据闭包 **100.0%**，语义支持 **51.5%**。
> 模型 C:\zhuangji\GRM\12月工作\work\models\nli-MiniLM2-L6-H768，阈值 {'tau_entail': 0.5, 'delta_necessity': 0.1}。

**语义 reject 规则样例**

- AF-R001-0: decision_aids_useful
- AF-R002-0: initial_workup_recommended
- AF-R003-0: additional_signs_or_symptoms
- AF-R004-0: af_present
- AF-R006-0: maximum_sensitivity_sought, af_present
- AF-R019-0: oac_recommended

### 3.3 语义必要性（I5：遮原文片段）

| 指标 | 数值 | 比例 | 口径 |
|---|---|---|---|
| I5 必要原子 | 855/1764 | 48.5% | 遮掉原文 span 后蕴含下降 ≥ 0.1 |
> 与 I1b 的区别：I1b 问"原文是否支持这个原子"，I5 问"删掉这段原文依据后还成立吗"。


### 3.2 冲突口径对比（I3b：决策对象）

| 指标 | 数值 | 比例 | 口径 |
|---|---|---|---|
| I3b 真冲突 | 0 | 0.0000% | 候选对 250278，要求人群交集 ≥ 0.5 |
| 判定分布 | different_head 245812, generic_head 2359, same_polarity 1975, weak_population_overlap 64 |  | same_polarity 占绝大多数说明结构检测是召回导向 |

> **I2 样本警告**：真正进入合法性审计的跨域派生读取不足 10 条，100% 不能当作强证据，只能说明当前图中未发现违规。

## 4. 冲突

候选冲突对 261，可消解 260，冲突变量 16 个。

| 结论变量 | 冲突对 | 可消解 |
|---|---|---|
| oac_recommended | 105 | 105 |
| monitoring | 34 | 34 |
| antiplatelet_therapy | 30 | 30 |
| rhythm_control | 23 | 23 |
| revascularization | 20 | 20 |
| lifestyle | 12 | 12 |
| statin | 9 | 9 |
| risk_assessment | 8 | 8 |
| gdmt | 7 | 7 |
| oac_class | 5 | 5 |

## 5. 执行示例

输入患者状态：

```json
{
  "age": 78,
  "sex": "male",
  "af_present": true,
  "hf_present": true,
  "lvef": 35,
  "hypertension": true,
  "sbp": 152,
  "dbp": 88,
  "diabetes": true,
  "ckd": true,
  "egfr": 28,
  "cha2ds2_vasc": 4,
  "has_bled": 3,
  "bleeding_risk": "high",
  "acs_present": false,
  "ccd_present": true,
  "pci_status": "prior",
  "potassium": 4.2,
  "creatinine": 1.8,
  "heart_rate": 96
}
```

触发 106 条超边，推出 105 个结论，冲突 3 个，因缺值被阻塞 434 条。

| 结论 | 取值 | 规则 | 指南 | 深度 | 支撑规则数 |
|---|---|---|---|---|---|
| ppi_use | True | CAD-R080-0 | CAD | 3 | 4 |
| stroke_risk_modifier_consideration | True | AF-R019-0 | AF | 3 | 5 |
| target_inr_2_to_3 | True | AF-R029-0 | AF | 3 | 4 |
| triple_therapy | True | LNK-AFCAD-02 | AF | 3 | 7 |
| biphasic_energy_initial_j | 200 | AF-R099-0 | AF | 2 | 3 |
| dapt | True | LNK-AFCAD-05 | CAD | 2 | 3 |
| energy_synchronized_to_qrs | True | AF-R098-0 | AF | 2 | 3 |
| longer_term_oac_dictated_by_stroke_risk | True | AF-R123-0 | AF | 2 | 3 |
| oac_continued_at_least_3_months | True | AF-R122-0 | AF | 2 | 3 |
| oac_recommended | True | AF-R090-0 | AF | 2 | 3 |
| add_niacin_fenofibrate_omega3 | False | CAD-R047-0 | CAD | 1 | 2 |
| class_ic_antiarrhythmic_dronedarone_mortality_risk | True | HF-R068-0 | HF | 1 | 2 |
| colchicine_addition | True | CAD-R087-0 | CAD | 1 | 2 |
| consumer_accessible_ecg_device_reasonable | True | AF-R008-0 | AF | 1 | 2 |
| dapt_duration | short | LNK-CADHTN-04 | CAD | 1 | 2 |
| dihydropyridine_ccb_recommended | False | HF-R065-0 | HF | 1 | 2 |
| endomyocardial_biopsy_useful | True | HF-R022-0 | HF | 1 | 2 |
| gdmt_titrated_to_target | True | HF-R072-0 | HF | 1 | 2 |
| gdmt_titration_every_1_to_2_weeks | True | HF-R073-0 | HF | 1 | 2 |
| gdmt_uptitration | True | HF-R137-0 | HF | 1 | 2 |
| initial_workup_recommended | True | AF-R002-0 | AF | 1 | 2 |
| iv_procainamide_considered | True | AF-R106-0 | AF | 1 | 2 |
| multidisciplinary_team_based_approach | True | CAD-R013-0 | CAD | 1 | 2 |
| nicotine_e_cigarette_short_term | True | CAD-R031-0 | CAD | 1 | 2 |
| nondihydropyridine_ccb_recommended | False | HF-R067-0 | HF | 1 | 2 |

**冲突**

- `risk_assessment`: False → True，priority 5>2
- `bp_target`: <130 (SBP) → <130/80，unresolved_equal_priority
- `bp_target`: __conflict__ → <130/80，unresolved_equal_priority

**因缺值被阻塞（why-not 的一部分）**

- `AF-R002-0` → `initial_workup_recommended` 需要未知变量：diagnostic_testing
- `AF-R004-0` → `clinician_visual_interpretation_recommended` 需要未知变量：known_af_history
- `AF-R005-0` → `visual_confirmation_required` 需要未知变量：intracardiac_rhythm_device
- `AF-R006-0` → `monitoring` 需要未知变量：systemic_thromboembolic_event, known_af_history, maximum_sensitivity_sought
- `AF-R008-0` → `consumer_accessible_ecg_device_reasonable` 需要未知变量：monitoring
- `AF-R009-0` → `lrfm_recommended` 需要未知变量：af_risk
- `AF-R012-0` → `lifestyle` 需要未知变量：rhythm_control
- `AF-R018-0` → `bleeding_risk_factor_evaluation` 需要未知变量：bleeding_history

**撤回实验（去掉 `af_present`）**

- 撤回前推出 105 个结论，撤回后 77 个
- 受影响规则 28 条，局部性=True
- 直接使用该事实的规则 36 条

  - `decision_aids_useful` withdrawn（原 True）
  - `automated_algorithms_reasonable` withdrawn（原 True）
  - `tobacco_cessation_recommended` withdrawn（原 True）
  - `bp_control_optimal` withdrawn（原 True）
  - `comprehensive_care_recommended` withdrawn（原 True）
  - `clinical_care_pathways_reasonable` withdrawn（原 True）
  - `stroke_risk` withdrawn（原 True）
  - `periodic_reevaluation_of_stroke_risk_reduction_therapy` withdrawn（原 True）

## 6. Neo4j 导入

项目支持两种导入方式。推荐直接用驱动自动上传：

```powershell
$env:NEO4J_PASSWORD='<password>'
python main.py upload --dry-run
python main.py upload
# 或者：python main.py export --upload
```

如果坚持手工导入，则：

```powershell
Copy-Item out\neo4j\*.csv  "$env:NEO4J_HOME\import\"
cypher-shell -u neo4j -p <password> -f out\neo4j\import.cypher
```

浏览器里先看整体：

```cypher
MATCH p=(h:Hyperedge)-[:TAIL|HEAD]->(v:Variable) RETURN p LIMIT 300;
```

## 7. 边界（必须诚实标注）

1. **接口层是人工的。** 跨指南的桥接超边来自指南正文的交叉引用，共 32 条，`origin=interface`、带 `citation`，与抽取规则分开统计。它们不是从文本里抽出来的。

2. **抽取有噪声。** 本地模型按推荐条目逐条编译，变量命名经注册表归一，但语义错误仍需人工复核；I1 只保证“引文真的在原文里”，不保证“引文支持该规则”。

3. **“可验证”是分层的。** 结构不变量（闭包、安全退出、SCC）是确定性检查；语义支持仍是审计（audited），不是证明（verified）。

4. **fallback 和自动安全出口不是抽取知识。** fallback 只表示“模型未返回、转人工复核”，自动安全出口是结构性兜底。报告同时给出原始抽取覆盖率，不能把它们算成模型得分。

5. **I1 的 100% 包含保守引文修复。** 修复只把引文替换成原文真实子串，不判断语义支持；仍有少量规则需要人工复核。

6. **I2 样本很小。** 当前真正进入跨域派生读取审计的只有个位数条目，100% 只能说明未发现违规，不能作为强统计证据。

7. **没有临床验证。** 本报告只说明表示与推理管线可用，不构成任何临床有效性声明。
