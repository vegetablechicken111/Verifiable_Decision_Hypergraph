# 可验证决策超图（VDH）构建报告

图 id `fe70a615c90d935a`  ·  2454 条超边  ·  2728 个变量  ·  34546 条规则依赖  ·  巨 SCC 462 条（18.8%）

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
| 自动补全安全出口 | 218 |
| 去重后总数 | 2454 |
| 变量 | 2728 |
| 前件原子总数 | 4921 |
| 平均前件长度 | 2.005 |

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
| 1 | 881 |
| 2 | 988 |
| 3 | 383 |
| 4 | 116 |
| 5 | 65 |
| 6 | 21 |

### 2.2 被读取最多的变量（超图的“共享状态”）

| 变量 | 被读取次数 |
|---|---|
| af_present | 253 |
| ccd_present | 168 |
| hf_present | 154 |
| hypertension | 128 |
| lvef | 128 |
| diagnostic_testing | 120 |
| acs_present | 113 |
| oac_recommended | 65 |
| has_ccd | 65 |
| lifestyle | 63 |
| hf_type | 62 |
| condition | 61 |
| revascularization | 51 |
| pregnant | 51 |
| sbp | 47 |

### 2.3 强连通分量

| 指标 | 数值 |
|---|---|
| 节点（规则） | 2454 |
| 依赖弧 | 34546 |
| SCC 总数 | 1989 |
| 非平凡 SCC（>1） | 4 |
| 落在环里的规则 | 469 |
| 最大 SCC | 462 |
| 最大 SCC 占比 | 18.8% |
| 最大 SCC 内无否定 | False |
| 最大的几个 SCC | [462, 3, 2, 2] |

> **注意**：最大 SCC 内含有否定前件，因此不能无条件声称最小不动点良定义。递归部分的语义需要按分块 / 分层处理，或在论文中如实说明这一边界。

### 2.3b 变量层语义递归

| 指标 | 数值 |
|---|---|
| 变量节点 | 2728 |
| 语义弧（读 u → 写 v） | 3854 |
| 非平凡 SCC | 3 |
| 落在环里的变量 | 56 |
| 最大 SCC | 52 |
| 最大 SCC 占比 | 1.9% |

### 2.4 指南间的变量流（跨指南耦合）

| 方向 | 共享变量（前 8 个） |
|---|---|
| AF->CAD | af_present, antiplatelet_therapy, bleeding_risk, condition, contraindication, diagnostic_testing, gdmt, hospitalization |
| AF->HF | af_present, beta_blocker, bleeding_risk, bp_medication, cha2ds2_vasc, condition, contraindication, diagnostic_testing |
| AF->HTN | af_present, bp_medication, condition, contraindication, diagnostic_testing, gdmt, hospitalization, lifestyle |
| CAD->AF | action, antiplatelet_therapy, ascvd, bleeding_risk, ccd_present, contraindication, dapt, diabetes_control |
| CAD->HF | ascvd, beta_blocker, bleeding_risk, bp_target, ccd_present, contraindication, diagnostic_testing, gdmt |
| CAD->HTN | ascvd, bp_target, contraindication, diabetes_control, diagnostic_testing, gdmt, has_ccd, hospitalization |
| HF->AF | ablation_recommended, contraindication, device_therapy, diagnostic_testing, dose, gdmt, hf_type, hospitalization |
| HF->CAD | bp_controlled, contraindication, diagnostic_testing, gdmt, hf_type, hospitalization, lifestyle, lvef |
| HF->HTN | bp_controlled, bp_medication, bp_target, contraindication, diagnostic_testing, diuretic, gdmt, hfpef |
| HTN->AF | antiplatelet_therapy, bariatric_surgery, contraindication, device_type, diagnostic_testing, gdmt, hospitalization, lifestyle |
| HTN->CAD | antiplatelet_therapy, contraindication, diagnostic_testing, gdmt, has_hypertension, hospitalization, intervention, lifestyle |
| HTN->HF | beta_blocker, bp_medication, bp_target, contraindication, diagnostic_testing, diuretic, gdmt, hfpef |

### 2.5 知识融合与全局一致性校验

这一节对应“局部抽取 → 全局上下文补全 → 跨块融合 → 全局校验”的后三步。链接描述的是“规则到规则”的关系，和超边的“变量到变量”分开统计。

| 指标 | 数值 |
|---|---|
| 章节（全局上下文分组） | 267 |
| 进入章节的规则 | 2454 |
| 最大章节规则数 | 388 |
| 规则间链接（去重后） | 34546 |
|   确定性链接（图结构推导，不调模型） | 35186 |
|   模型链接（章节级抽取，带引文） | 0 |
| 实体对齐：可疑变量对 | 372 |
| 校验：合法链接 / 总数 | 34546 / 34546 |
| 校验：丢弃链接 | 0 |
| 校验：链接图环数 | 4 |
| 校验：含否定的环（最小不动点风险） | 2 |
| 校验：互相矛盾的关系对 | 0 |
| 总体是否通过 | 未通过 |

| 关系类型 | 条数 |
|---|---|
| enables | 34546 |

> 说明：确定性链接来自“A 的结论变量出现在 B 的前件里”这一图结构，零模型成本；模型链接必须同时通过三道闸门（两端规则存在、关系类型合法、引文能在原文定位），过不了就丢弃并计入“丢弃链接”。

## 3. 四条不变量（确定性检查，无 LLM 参与）

| 不变量 | 通过 | 比例 | 口径 |
|---|---|---|---|
| I1 证据闭包 | 2372/2422 | 97.9% | 槽位锚定 100.0%；偏移校验 7216/7283 |
| I2 上下文合法性 | 1/1 | 100.0% | 总跨域读取 130，患者事实豁免 129，接口桥接 1 |
| I3 冲突可消解 | 3521/3949 | 89.2% | head 索引把 3,009,831 对剪到 3949 对（762.2×） |
| I4 安全退出 | 607/607 | 100.0% | 原始抽取覆盖 203/607（33.4%）；自动补 218 条出口 |
| 反事实必要性 | 4414/4861 | 90.8% | 遮掉一个前件变量后重算，结论是否仍成立 |

接口层超边 32 条，带出处 32 条（100.0%）。

> **I2 样本警告**：真正进入合法性审计的跨域派生读取不足 10 条，100% 不能当作强证据，只能说明当前图中未发现违规。

**I1 未闭合样例**

- `CAD-R050-0`: gdmt(quote_not_in_source)
- `HTN-R062-0`: acute_ischemic_stroke_present(quote_not_in_source)
- `HTN-R063-0`: acute_ischemic_stroke_present(quote_not_in_source)
- `HTN-R064-0`: acute_ischemic_stroke_present(quote_not_in_source)
- `HTN-R077-0`: telehealth_recommended(quote_not_in_source)
- `L-00020-1`: daily_duration_hours(quote_not_in_source); caution_recommended(quote_not_in_source)
- `L-00032-4`: time_in_therapeutic_range_percent(quote_not_in_source)
- `L-00037-0`: cha2ds2_vasc(quote_not_in_source)

## 4. 冲突

候选冲突对 3949，可消解 3521，冲突变量 62 个。

| 结论变量 | 冲突对 | 可消解 |
|---|---|---|
| oac_recommended | 860 | 793 |
| gdmt | 435 | 371 |
| lifestyle | 396 | 346 |
| diagnostic_testing | 372 | 317 |
| referral | 261 | 258 |
| revascularization | 258 | 228 |
| antiplatelet_therapy | 255 | 234 |
| bp_medication | 235 | 227 |
| monitoring | 218 | 198 |
| bp_target | 169 | 154 |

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

触发 199 条超边，推出 195 个结论，冲突 26 个，因缺值被阻塞 1889 条。

| 结论 | 取值 | 规则 | 指南 | 深度 | 支撑规则数 |
|---|---|---|---|---|---|
| cardiac_amyloidosis | True | G-0041-903 | HF | 3 | 4 |
| doac_preferred_over_vka | True | L-00253-1 | CAD | 3 | 4 |
| procedure | catheter_ablation | G-0011-900 | AF | 3 | 4 |
| triple_therapy | True | LNK-AFCAD-02 | AF | 3 | 6 |
| apt_first_line_therapy | True | L-00046-0 | AF | 2 | 3 |
| baseline_anemia_evaluation | True | L-00336-0 | HF | 2 | 3 |
| cr_and_beta_blockade | suggested_beneficial | L-00173-3 | CAD | 2 | 3 |
| determine_cause_of_hf | True | L-00273-0 | HF | 2 | 3 |
| endomyocardial_biopsy | True | L-00280-7 | HF | 2 | 3 |
| evaluate_for_non_adherence_to_medications | True | L-00322-0 | HF | 2 | 3 |
| initial_lipid_therapy | high_intensity_statin_target_ldlc_reduction_gte_50_percent | L-00141-0 | CAD | 2 | 3 |
| oac_recommended | 60 | L-00097-5 | AF | 2 | 3 |
| palliative_care_integrated | True | L-00346-0 | HF | 2 | 3 |
| ppi_recommended | True | CAD-R080-0 | CAD | 2 | 3 |
| raas_inhibition_significant_benefit | False | L-00317-3 | HF | 2 | 3 |
| referral | False | L-00346-5 | HF | 2 | 3 |
| review_medical_management_for_all_therapies | True | L-00322-1 | HF | 2 | 3 |
| rhythm_control | True | L-00097-10 | AF | 2 | 3 |
| routine_bmi_measurement | True | L-00150-0 | CAD | 2 | 3 |
| routine_nitrate_use | False | L-00318-0 | HF | 2 | 3 |
| routinely_assess_risk_for_adverse_outcome | True | L-00284-2 | HF | 2 | 3 |
| use_raasi_for_hfpef | True | L-00393-1 | HTN | 2 | 3 |
| vaccinated_against_covid19 | True | L-00290-0 | HF | 2 | 3 |
| acs_undergoing_pci | True | G-0032-901 | CAD | 1 | 2 |
| advance_care_planning_includes_values_documentation_surrogate_and_revisiting | True | L-00347-3 | HF | 1 | 2 |

**冲突**

- `bp_target`: <130 (SBP) → <80 (DBP)，unresolved_equal_priority
- `bp_target`: __conflict__ → 130，unresolved_equal_priority
- `bp_target`: __conflict__ → 80，unresolved_equal_priority
- `bp_target`: __conflict__ → <130 (SBP)，unresolved_equal_priority
- `oac_recommended`: True → False，unresolved_equal_priority
- `rhythm_control`: True → False，priority 5>4
- `cha2ds2_vasc`: 4 → False，priority 7>0
- `oac_recommended`: __conflict__ → 60，priority 7>5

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

- 撤回前推出 195 个结论，撤回后 172 个
- 受影响规则 24 条，局部性=True
- 直接使用该事实的规则 84 条

  - `decision_aids_recommended` withdrawn（原 True）
  - `automated_algorithm_af_burden_assessment_reasonable` withdrawn（原 True）
  - `optimal_bp_control_recommended` withdrawn（原 True）
  - `comprehensive_care_recommended` withdrawn（原 True）
  - `clinical_care_pathways_recommended` withdrawn（原 True）
  - `digoxin_recommended` withdrawn（原 True）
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
