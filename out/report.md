# 可验证决策超图（VDH）构建报告

图 id `99851675d21c25c0`  ·  1981 条超边  ·  2151 个变量  ·  26018 条规则依赖  ·  巨 SCC 401 条（20.2%）

## 1. 规模与覆盖

| 指标 | 数值 |
|---|---|
| 指南推荐条目 | 660 |
| 被至少一条超边覆盖 | 660（100.0%） |
| 真正抽取覆盖 | 649（98.3%） |
| fallback 兜底 | 11（1.7%） |
| 抽取超边 | 658 |
| fallback 超边 | 11 |
| 接口层超边（人工，带出处） | 32 |
| 自动补全安全出口 | 182 |
| 去重后总数 | 1981 |
| 变量 | 2151 |
| 前件原子总数 | 4060 |
| 平均前件长度 | 2.049 |

| 指南 | 抽取覆盖 | fallback | 条目 | 总覆盖率 |
|---|---|---|---|---|
| AF | 176 | 2 | 178 | 100.0% |
| CAD | 217 | 7 | 224 | 100.0% |
| HF | 156 | 1 | 157 | 100.0% |
| HTN | 100 | 1 | 101 | 100.0% |

## 2. 结构

### 2.1 前件长度分布

| 前件数 k | 超边数 |
|---|---|
| 1 | 693 |
| 2 | 781 |
| 3 | 322 |
| 4 | 107 |
| 5 | 59 |
| 6 | 17 |
| 7 | 2 |

### 2.2 被读取最多的变量（超图的“共享状态”）

| 变量 | 被读取次数 |
|---|---|
| af_present | 232 |
| ccd_present | 151 |
| hf_present | 150 |
| lvef | 128 |
| hypertension | 126 |
| diagnostic_testing | 125 |
| acs_present | 100 |
| has_ccd | 57 |
| oac_recommended | 56 |
| hf_type | 53 |
| contraindication | 43 |
| revascularization | 43 |
| hospitalization | 43 |
| gdmt | 42 |
| sbp | 41 |

### 2.3 强连通分量

| 指标 | 数值 |
|---|---|
| 节点（规则） | 1981 |
| 依赖弧 | 26018 |
| SCC 总数 | 1575 |
| 非平凡 SCC（>1） | 5 |
| 落在环里的规则 | 411 |
| 最大 SCC | 401 |
| 最大 SCC 占比 | 20.2% |
| 最大 SCC 内无否定 | False |
| 最大的几个 SCC | [401, 4, 2, 2, 2] |

> **注意**：最大 SCC 内含有否定前件，因此不能无条件声称最小不动点良定义。递归部分的语义需要按分块 / 分层处理，或在论文中如实说明这一边界。

### 2.3b 变量层语义递归

| 指标 | 数值 |
|---|---|
| 变量节点 | 2151 |
| 语义弧（读 u → 写 v） | 3131 |
| 非平凡 SCC | 5 |
| 落在环里的变量 | 56 |
| 最大 SCC | 47 |
| 最大 SCC 占比 | 2.2% |

### 2.4 指南间的变量流（跨指南耦合）

| 方向 | 共享变量（前 8 个） |
|---|---|
| AF->CAD | af_present, antiplatelet_therapy, bleeding_risk, contraindication, diagnostic_testing, gdmt, hfrf, lifestyle |
| AF->HF | af_present, beta_blocker, bleeding_risk, contraindication, diagnostic_testing, gdmt, has_af, hfrf |
| AF->HTN | contraindication, diagnostic_testing, follow_up_interval, gdmt, lifestyle, medication, monitoring, pregnant |
| CAD->AF | acs_present, antiplatelet_therapy, ascvd, ccd_present, contraindication, dapt, diagnostic_testing, gdmt |
| CAD->HF | acs_present, ascvd, beta_blocker, bp_medication, bp_target, ccd_present, contraindication, diagnostic_testing |
| CAD->HTN | ascvd, bp_medication, bp_target, ccd_present, contraindication, diagnostic_testing, gdmt, hospitalization |
| HF->AF | ablation_recommended, contraindication, device_therapy, diagnostic_testing, follow_up_interval, gdmt, hf_present, hf_type |
| HF->CAD | contraindication, diagnostic_testing, gdmt, hf_present, hf_stage, hfpef, hospitalization, lifestyle |
| HF->HTN | bp_controlled, bp_medication, bp_target, contraindication, diagnostic_testing, follow_up_interval, gdmt, hf_present |
| HTN->AF | af_present, bariatric_surgery, condition, diagnostic_testing, follow_up_interval, gdmt, hospitalization, lifestyle |
| HTN->CAD | af_present, condition, diagnostic_testing, gdmt, hospitalization, lifestyle, monitoring, revascularization |
| HTN->HF | af_present, bp_medication, bp_target, diagnostic_testing, diuretic, gdmt, hospitalization, lifestyle |

### 2.5 知识融合与全局一致性校验

这一节对应“局部抽取 → 全局上下文补全 → 跨块融合 → 全局校验”的后三步。链接描述的是“规则到规则”的关系，和超边的“变量到变量”分开统计。

| 指标 | 数值 |
|---|---|
| 章节（全局上下文分组） | 241 |
| 进入章节的规则 | 1981 |
| 最大章节规则数 | 326 |
| 规则间链接（去重后） | 26018 |
|   确定性链接（图结构推导，不调模型） | 26469 |
|   模型链接（章节级抽取，带引文） | 0 |
| 实体对齐：可疑变量对 | 287 |
| 校验：合法链接 / 总数 | 26018 / 26018 |
| 校验：丢弃链接 | 0 |
| 校验：链接图环数 | 5 |
| 校验：含否定的环（最小不动点风险） | 1 |
| 校验：互相矛盾的关系对 | 0 |
| 总体是否通过 | 未通过 |

| 关系类型 | 条数 |
|---|---|
| enables | 26018 |

> 说明：确定性链接来自“A 的结论变量出现在 B 的前件里”这一图结构，零模型成本；模型链接必须同时通过三道闸门（两端规则存在、关系类型合法、引文能在原文定位），过不了就丢弃并计入“丢弃链接”。

## 3. 四条不变量（确定性检查，无 LLM 参与）

| 不变量 | 通过 | 比例 | 口径 |
|---|---|---|---|
| I1 证据闭包 | 1919/1949 | 98.5% | 槽位锚定 100.0%；偏移校验 5908/5949 |
| I2 上下文合法性 | 2/2 | 100.0% | 总跨域读取 128，患者事实豁免 126，接口桥接 0 |
| I3 冲突可消解 | 2352/2778 | 84.7% | head 索引把 1,961,190 对剪到 2778 对（706.0×） |
| I4 安全退出 | 461/461 | 100.0% | 原始抽取覆盖 148/461（32.1%）；自动补 182 条出口 |
| 反事实必要性 | 3537/4000 | 88.4% | 遮掉一个前件变量后重算，结论是否仍成立 |

接口层超边 32 条，带出处 32 条（100.0%）。

### 3.1 语义支持（I1b，冻结 NLI 模型）

| 指标 | 数值 | 比例 | 口径 |
|---|---|---|---|
| I1b 语义支持 | 776/1949 | 39.8% | 规则内每个原子都需通过（pass / pass_paraphrase） |
| 原子状态 | pass 4071 / review 360 / reject 955 |  | 共 5949 个原子 |
| 判断依据 | semantic 4938 / lexical 1011 |  | lexical 只判引文是否在原文里，不计入语义支持 |
> 对比：字符级证据闭包 **98.5%**，语义支持 **39.8%**。
> 模型 C:\zhuangji\GRM\12月工作\work\models\nli-MiniLM2-L6-H768，阈值 {'tau_entail': 0.25, 'delta_necessity': 0.1}。

**语义 reject 规则样例**

- AF-R004-0: af_present
- AF-R020-0: risk_assessment
- AF-R024-0: rheumatic_mitral_stenosis, mechanical_valve
- AF-R026-0: oac_recommended, aspirin_as_oac_alternative
- AF-R027-0: stroke_risk
- AF-R030-0: nonevidence_based_dose

### 3.3 语义必要性（I5：遮原文片段）

| 指标 | 数值 | 比例 | 口径 |
|---|---|---|---|
| I5 必要原子 | 864/2421 | 35.7% | 遮掉原文 span 后蕴含下降 ≥ 0.1 |
> 与 I1b 的区别：I1b 问"原文是否支持这个原子"，I5 问"删掉这段原文依据后还成立吗"。


### 3.2 冲突口径对比（I3b：决策对象）

| 指标 | 数值 | 比例 | 口径 |
|---|---|---|---|
| I3b 真冲突 | 0 | 0.0000% | 候选对 1898326，要求人群交集 ≥ 0.5 |
| 判定分布 | different_head 1863881, generic_head 27470, same_polarity 5444, disjoint_population 649 |  | same_polarity 占绝大多数说明结构检测是召回导向 |

> **I2 样本警告**：真正进入合法性审计的跨域派生读取不足 10 条，100% 不能当作强证据，只能说明当前图中未发现违规。

**I1 未闭合样例**

- `CAD-R050-0`: gdmt(quote_not_in_source)
- `HTN-R062-0`: acute_ischemic_stroke_present(quote_not_in_source)
- `HTN-R063-0`: acute_ischemic_stroke_present(quote_not_in_source)
- `HTN-R064-0`: acute_ischemic_stroke_present(quote_not_in_source)
- `HTN-R077-0`: telehealth_recommended(quote_not_in_source)
- `L-00021-4`: subclinical_af_duration(quote_not_in_source); risk_assessment(quote_not_in_source)
- `G-0005-900`: brief_doac_interruption_or_uninterrupted_doac(quote_not_in_source)
- `L-00034-3`: rhythm_control(quote_not_in_source)

## 4. 冲突

候选冲突对 2778，可消解 2352，冲突变量 56 个。

| 结论变量 | 冲突对 | 可消解 |
|---|---|---|
| oac_recommended | 827 | 742 |
| lifestyle | 301 | 248 |
| bp_medication | 215 | 198 |
| gdmt | 213 | 179 |
| referral | 212 | 211 |
| diagnostic_testing | 155 | 127 |
| monitoring | 153 | 134 |
| revascularization | 114 | 93 |
| population | 78 | 0 |
| antiplatelet_therapy | 76 | 68 |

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

触发 198 条超边，推出 193 个结论，冲突 32 个，因缺值被阻塞 1444 条。

| 结论 | 取值 | 规则 | 指南 | 深度 | 支撑规则数 |
|---|---|---|---|---|---|
| class_ic_or_dronedarone_recommended | False | HF-R068-0 | HF | 4 | 5 |
| dhp_ccb_recommended | False | HF-R065-0 | HF | 4 | 5 |
| gdmt_titration_recommended | True | HF-R072-0 | HF | 4 | 5 |
| gdmt_uptitration_recommended | True | HF-R137-0 | HF | 4 | 5 |
| ndhp_ccb_recommended | False | HF-R067-0 | HF | 4 | 5 |
| nsaid_therapy | False | HF-R071-0 | HF | 4 | 5 |
| supplements_recommended | False | HF-R066-0 | HF | 4 | 5 |
| thiazolidinedione_recommended | False | HF-R069-0 | HF | 4 | 5 |
| titration_frequency_1to2_weeks | True | HF-R073-0 | HF | 4 | 5 |
| use_electronic_point_of_care_reminders_for_gdmt_prescription | True | L-00210-5 | HF | 4 | 5 |
| hf_type | HFrEF | LNK-HFAF-01 | HF | 3 | 4 |
| antioxidant_therapy_for_cvd_reduction | False | L-00078-8 | CAD | 2 | 3 |
| clearly_identify_that_some_therapies_improve_symptoms_while_others_reduce_ischemic_event_risk | True | L-00075-8 | CAD | 2 | 4 |
| clinical_congestion_assessment | should be performed via history and physical examination including JVD, orthopnea, bendopnea, square-wave Valsalva response, and leg edema | L-00176-0 | HF | 2 | 3 |
| consumer_ecg_device_recommended | True | AF-R008-0 | AF | 2 | 3 |
| counsel_against_binge_drinking | True | L-00081-1 | CAD | 2 | 3 |
| daily_sodium_intake_mg | 2300 | L-00078-2 | CAD | 2 | 3 |
| digoxin_target_level | 1.2 | AF-R074-0 | AF | 2 | 3 |
| discuss_out_of_pocket_costs_regularly | True | L-00113-0 | CAD | 2 | 3 |
| hf_present_stage_c | True | G-0036-904 | HF | 2 | 3 |
| hiit_effective_and_safe | True | L-00087-5 | CAD | 2 | 3 |
| inform_cost_saving_approaches | True | L-00113-4 | CAD | 2 | 3 |
| lvef | 30 | G-0040-900 | HF | 2 | 3 |
| nondihydropyridine_ccb_use | False | L-00189-2 | HF | 2 | 3 |
| nsaid_use_recommended | False | L-00189-9 | HF | 2 | 3 |

**冲突**

- `bp_target`: <130 (SBP) → <80 (DBP)，unresolved_equal_priority
- `bp_target`: __conflict__ → 130，unresolved_equal_priority
- `bp_target`: __conflict__ → 80，unresolved_equal_priority
- `bp_target`: __conflict__ → <130 (SBP)，unresolved_equal_priority
- `lifestyle`: True → False，priority 7>5
- `risk_assessment`: True → False，unresolved_equal_priority
- `oac_recommended`: True → False，priority 7>5
- `rhythm_control`: True → False，priority 5>4

**因缺值被阻塞（why-not 的一部分）**

- `AF-R002-0` → `basic_clinical_evaluation_recommended` 需要未知变量：diagnostic_testing
- `AF-R004-0` → `clinician_visual_ecg_interpretation_required` 需要未知变量：known_af_history
- `AF-R005-0` → `visual_confirmation_of_intracardiac_tracings_required` 需要未知变量：intracardiac_device_present
- `AF-R006-0` → `monitoring` 需要未知变量：thromboembolic_event, known_af_history, maximum_sensitivity_sought
- `AF-R008-0` → `consumer_ecg_device_recommended` 需要未知变量：monitoring
- `AF-R009-0` → `lrfm_recommended` 需要未知变量：af_risk
- `AF-R012-0` → `lifestyle` 需要未知变量：rhythm_control
- `AF-R018-0` → `risk_assessment` 需要未知变量：bleeding_history

**撤回实验（去掉 `af_present`）**

- 撤回前推出 193 个结论，撤回后 168 个
- 受影响规则 27 条，局部性=True
- 直接使用该事实的规则 80 条

  - `decision_aids_recommended` withdrawn（原 True）
  - `automated_algorithm_af_burden_assessment_reasonable` withdrawn（原 True）
  - `optimal_bp_control_recommended` withdrawn（原 True）
  - `comprehensive_care_recommended` withdrawn（原 True）
  - `clinical_care_pathways_recommended` withdrawn（原 True）
  - `oac_recommended` value_changed（原 False）
  - `non_dhp_ccb_recommended` withdrawn（原 False）
  - `iv_amiodarone_recommended` withdrawn（原 True）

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
