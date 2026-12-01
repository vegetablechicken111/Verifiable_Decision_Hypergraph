# -*- coding: utf-8 -*-
"""变量注册表：让同一个临床概念只用一个标准变量名。

大模型可能自由发挥变量名。例如“房颤”可能被写成 ``af``、``af_present`` 或
``atrial_fibrillation``。如果不归一，这些规则看起来就没有共享变量，跨指南的
依赖关系也就消失了。

本模块做两件事：

1. 把常见别名映射到 ``CORE`` 中定义的标准变量名；
2. 对不在标准表里的变量，保留清洗后的小写下划线名字，作为该指南内部的局部变量。

这里没有独立命令；通常在下面两个阶段被调用：

    python main.py extract   # 抽取时即时归一变量名
    python main.py build     # 组装图时再统一检查一次
"""
from __future__ import annotations

import re

from .schema import Variable

# 标准变量名 -> (类型, 单位, 允许取值, 所属领域, 说明, 别名列表)
CORE: dict[str, dict] = {
    # -------------------------------- 人口学基本信息 --------------------------------
    "age": dict(vtype="numeric", unit="years", domain="shared",
                description="Patient age", aliases=["patient_age", "years", "age_years"]),
    "sex": dict(vtype="categorical", values=["male", "female"], domain="shared",
                description="Sex category", aliases=["gender", "sex_category", "female", "male"]),
    "pregnant": dict(vtype="boolean", domain="shared", description="Pregnancy status",
                     aliases=["pregnancy", "gestation"]),
    # -------------------------------- 疾病与临床状态 --------------------------------
    "af_present": dict(vtype="boolean", domain="AF", description="Atrial fibrillation or flutter diagnosed",
                       aliases=["af", "afib", "a_fib", "atrial_fibrillation", "af_diagnosis",
                                "af_patient", "patients_with_af", "af_or_afl", "atrial_flutter"]),
    "hf_present": dict(vtype="boolean", domain="HF", description="Heart failure diagnosed",
                       aliases=["hf", "chf", "heart_failure", "congestive_heart_failure",
                                "hf_diagnosis", "patients_with_hf", "heart_failure_present"]),
    "hf_type": dict(vtype="categorical", values=["HFrEF", "HFmrEF", "HFpEF", "HFimpEF"], domain="HF",
                    description="HF phenotype by ejection fraction",
                    aliases=["hf_phenotype", "heart_failure_type", "hf_category"]),
    "hf_stage": dict(vtype="categorical", values=["A", "B", "C", "D"], domain="HF",
                     description="ACC/AHA HF stage", aliases=["heart_failure_stage", "acc_aha_stage"]),
    "lvef": dict(vtype="numeric", unit="%", domain="HF", description="Left ventricular ejection fraction",
                 aliases=["ef", "ejection_fraction", "left_ventricular_ejection_fraction", "lv_ef",
                          "lvef_percent"]),
    "nyha_class": dict(vtype="ordinal", values=["I", "II", "III", "IV"], domain="HF",
                       description="NYHA functional class",
                       aliases=["nyha", "nyha_functional_class", "functional_class"]),
    "hypertension": dict(vtype="boolean", domain="HTN", description="Hypertension diagnosed",
                         aliases=["htn", "hypertension_present", "high_blood_pressure",
                                  "elevated_blood_pressure", "patients_with_hypertension"]),
    "bp_category": dict(vtype="categorical",
                        values=["normal", "elevated", "stage1", "stage2", "crisis"], domain="HTN",
                        description="ACC/AHA blood pressure category",
                        aliases=["blood_pressure_category", "bp_class", "bp_stage", "hypertension_stage"]),
    "sbp": dict(vtype="numeric", unit="mmHg", domain="shared", description="Systolic blood pressure",
                aliases=["systolic_bp", "systolic_blood_pressure", "systolic_pressure"]),
    "dbp": dict(vtype="numeric", unit="mmHg", domain="shared", description="Diastolic blood pressure",
                aliases=["diastolic_bp", "diastolic_blood_pressure", "diastolic_pressure"]),
    "bp_controlled": dict(vtype="boolean", domain="HTN", description="BP at target",
                          aliases=["controlled_bp", "bp_at_target", "blood_pressure_controlled"]),
    "bp_target": dict(vtype="text", domain="HTN", description="Individualised BP target",
                      aliases=["target_bp", "blood_pressure_target", "bp_goal"]),
    "ascvd": dict(vtype="boolean", domain="CAD", description="Atherosclerotic cardiovascular disease",
                  aliases=["ascvd_present", "atherosclerotic_disease", "established_ascvd",
                           "clinical_ascvd"]),
    "acs_present": dict(vtype="boolean", domain="CAD", description="Acute coronary syndrome",
                        aliases=["acs", "acute_coronary_syndrome", "acute_mi", "stemi", "nstemi"]),
    "ccd_present": dict(vtype="boolean", domain="CAD", description="Chronic coronary disease",
                        aliases=["ccd", "cad", "coronary_artery_disease", "chronic_coronary_disease",
                                 "stable_cad", "coronary_disease"]),
    "pci_status": dict(vtype="categorical", values=["none", "prior", "recent"], domain="CAD",
                       description="Percutaneous coronary intervention status",
                       aliases=["pci", "prior_pci", "stent", "pci_history"]),
    "cabg_status": dict(vtype="categorical", values=["none", "prior", "recent"], domain="CAD",
                        description="CABG status", aliases=["cabg", "prior_cabg", "bypass_surgery"]),
    "diabetes": dict(vtype="boolean", domain="shared", description="Diabetes mellitus",
                     aliases=["dm", "diabetes_mellitus", "diabetic", "t2dm", "type_2_diabetes"]),
    "ckd": dict(vtype="boolean", domain="shared", description="Chronic kidney disease",
                aliases=["ckd_present", "chronic_kidney_disease", "renal_impairment", "kidney_disease"]),
    "egfr": dict(vtype="numeric", unit="mL/min/1.73m2", domain="shared",
                 description="Estimated glomerular filtration rate",
                 aliases=["gfr", "egfr_value", "creatinine_clearance", "crcl", "renal_function"]),
    "stroke_history": dict(vtype="boolean", domain="shared", description="Prior stroke or TIA",
                           aliases=["prior_stroke", "tia", "stroke_tia", "cerebrovascular_disease",
                                    "prior_tia"]),
    "bleeding_history": dict(vtype="boolean", domain="shared", description="Prior major bleeding",
                             aliases=["prior_bleeding", "bleeding_history_present", "prior_major_bleeding"]),
    "heart_rate": dict(vtype="numeric", unit="bpm", domain="shared", description="Heart rate",
                       aliases=["hr", "ventricular_rate", "resting_heart_rate"]),
    "lvedd": dict(vtype="numeric", unit="mm", domain="HF", description="LV end-diastolic dimension",
                  aliases=["lv_end_diastolic_dimension"]),
    "bnp": dict(vtype="numeric", unit="pg/mL", domain="HF", description="BNP or NT-proBNP",
                aliases=["nt_probnp", "probnp", "natriuretic_peptide"]),
    "potassium": dict(vtype="numeric", unit="mmol/L", domain="shared", description="Serum potassium",
                      aliases=["k", "serum_potassium"]),
    "creatinine": dict(vtype="numeric", unit="mg/dL", domain="shared", description="Serum creatinine",
                       aliases=["scr", "serum_creatinine"]),
    "ldl": dict(vtype="numeric", unit="mg/dL", domain="CAD", description="LDL cholesterol",
                aliases=["ldl_c", "ldl_cholesterol", "low_density_lipoprotein"]),
    "hba1c": dict(vtype="numeric", unit="%", domain="shared", description="HbA1c",
                  aliases=["a1c", "glycated_hemoglobin"]),
    # -------------------------------- 风险评分变量 --------------------------------
    "cha2ds2_vasc": dict(vtype="numeric", unit="points", domain="AF",
                         description="CHA2DS2-VASc stroke risk score",
                         aliases=["cha2ds2vasc", "cha2ds2_vasc_score", "chads_vasc"]),
    "has_bled": dict(vtype="numeric", unit="points", domain="AF",
                     description="HAS-BLED bleeding risk score", aliases=["hasbled", "has_bled_score"]),
    "stroke_risk": dict(vtype="categorical", values=["low", "intermediate", "high"], domain="AF",
                        description="Annual thromboembolic risk category",
                        aliases=["thromboembolic_risk", "annual_thromboembolic_risk",
                                 "thromboembolic_event_risk", "stroke_risk_level", "te_risk"]),
    "bleeding_risk": dict(vtype="categorical", values=["low", "moderate", "high"], domain="shared",
                          description="Bleeding risk category",
                          aliases=["bleeding_risk_level", "high_bleeding_risk", "hemorrhagic_risk"]),
    # -------------------------------- 治疗与随访决策 --------------------------------
    "oac_recommended": dict(vtype="boolean", domain="AF",
                            description="Oral anticoagulation indicated",
                            aliases=["oac", "anticoagulation_recommended", "oral_anticoagulation",
                                     "anticoagulation_indicated", "doac_anticoagulation",
                                     "anticoagulation_with_doac", "oac_indicated"]),
    "oac_class": dict(vtype="categorical", values=["DOAC", "warfarin", "none"], domain="AF",
                      description="Anticoagulant class selected",
                      aliases=["anticoagulant_class", "oac_type", "doac_or_warfarin"]),
    "antiplatelet_therapy": dict(vtype="boolean", domain="CAD",
                                 description="Antiplatelet therapy in use",
                                 aliases=["antiplatelet", "aspirin", "sapd", "single_antiplatelet_therapy",
                                          "antiplatelet_recommended"]),
    "dapt": dict(vtype="boolean", domain="CAD", description="Dual antiplatelet therapy indicated",
                 aliases=["dapt_recommended", "dual_antiplatelet_therapy", "dapt_indicated"]),
    "dapt_duration": dict(vtype="categorical", values=["short", "standard", "extended"], domain="CAD",
                          description="Planned DAPT duration",
                          aliases=["dapt_duration_months", "duration_of_dapt", "dual_antiplatelet_duration"]),
    "triple_therapy": dict(vtype="boolean", domain="AF",
                           description="Triple antithrombotic therapy (OAC + DAPT)",
                           aliases=["triple_antithrombotic_therapy", "triple_therapy_indicated"]),
    "rate_control": dict(vtype="boolean", domain="AF", description="Rate control strategy",
                         aliases=["rate_control_strategy", "rate_control_recommended"]),
    "rhythm_control": dict(vtype="boolean", domain="AF", description="Rhythm control strategy",
                           aliases=["rhythm_control_strategy", "rhythm_control_recommended"]),
    "ablation_recommended": dict(vtype="boolean", domain="AF", description="Catheter ablation indicated",
                                 aliases=["catheter_ablation", "ablation", "ablation_indicated",
                                          "pvi_recommended"]),
    "cardioversion": dict(vtype="boolean", domain="AF", description="Cardioversion indicated",
                          aliases=["electrical_cardioversion", "dccv"]),
    "gdmt": dict(vtype="boolean", domain="HF", description="Guideline-directed medical therapy",
                 aliases=["gdmt_recommended", "guideline_directed_medical_therapy",
                          "four_pillar_therapy"]),
    "arni_recommended": dict(vtype="boolean", domain="HF", description="ARNI indicated",
                             aliases=["arni", "sacubitril_valsartan", "arni_indicated"]),
    "beta_blocker": dict(vtype="boolean", domain="HF", description="Beta blocker indicated",
                         aliases=["beta_blocker_recommended", "bb", "beta_blockade"]),
    "mra": dict(vtype="boolean", domain="HF", description="Mineralocorticoid receptor antagonist indicated",
                aliases=["mra_recommended", "spironolactone", "eplerenone"]),
    "sglt2i": dict(vtype="boolean", domain="HF", description="SGLT2 inhibitor indicated",
                   aliases=["sglt2_inhibitor", "sglt2i_recommended", "dapagliflozin", "empagliflozin"]),
    "statin": dict(vtype="boolean", domain="CAD", description="Statin therapy indicated",
                   aliases=["statin_recommended", "high_intensity_statin", "lipid_lowering"]),
    "revascularization": dict(vtype="boolean", domain="CAD", description="Revascularisation indicated",
                              aliases=["revascularization_recommended", "pci_or_cabg", "coronary_revascularization"]),
    "diuretic": dict(vtype="boolean", domain="HF", description="Diuretic indicated",
                     aliases=["loop_diuretic", "diuretic_recommended"]),
    "device_therapy": dict(vtype="boolean", domain="HF", description="ICD/CRT indicated",
                           aliases=["icd", "crt", "device_recommended", "icd_crt"]),
    "laao": dict(vtype="boolean", domain="AF", description="Left atrial appendage occlusion",
                 aliases=["laao_recommended", "left_atrial_appendage_occlusion", "watchman"]),
    "follow_up_interval": dict(vtype="categorical", values=["1_month", "3_months", "6_months", "12_months"],
                               domain="shared", description="Scheduled follow-up interval",
                               aliases=["follow_up", "reassessment_interval", "monitoring_interval"]),
    "referral": dict(vtype="boolean", domain="shared", description="Specialist referral indicated",
                     aliases=["refer", "referral_recommended", "specialist_referral"]),
    "hospitalization": dict(vtype="boolean", domain="shared", description="Hospital admission indicated",
                            aliases=["admit", "admission", "inpatient_management"]),
    "lifestyle": dict(vtype="boolean", domain="shared", description="Lifestyle modification indicated",
                      aliases=["lifestyle_modification", "diet_exercise", "risk_factor_modification"]),
}

ALIAS_INDEX: dict[str, str] = {}
for _name, _meta in CORE.items():
    ALIAS_INDEX[_name] = _name
    for _a in _meta.get("aliases", []):
        ALIAS_INDEX[_a] = _name

STOP_TOKENS = {"the", "a", "an", "of", "for", "with", "and", "or", "to", "in", "on", "patient",
               "patients", "level", "status", "value", "result"}

# 这些变量描述的是“患者本身的情况”，而不是某份指南给出的决策。
# 任何指南都可以直接读取患者事实；但如果是跨指南读取“派生变量”，就必须有接口层桥接。
PATIENT_FACTS = {
    "age", "sex", "pregnant", "af_present", "hf_present", "hf_stage", "hypertension",
    "diabetes", "ckd", "egfr", "lvef", "nyha_class", "sbp", "dbp", "heart_rate",
    "stroke_history", "bleeding_history", "cha2ds2_vasc", "has_bled", "ascvd",
    "acs_present", "ccd_present", "pci_status", "cabg_status", "bnp", "potassium",
    "creatinine", "ldl", "hba1c", "lvedd", "hf_type",
}


def clean_name(name: str) -> str:
    s = str(name or "").strip().lower()
    s = s.replace("&", " and ").replace("/", "_").replace("-", "_").replace("%", "percent")
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _tokens(name: str) -> set[str]:
    return {t for t in name.split("_") if t and t not in STOP_TOKENS}


def normalize_var(name: str) -> tuple[str, bool]:
    """把模型给出的变量名归一，并返回 ``(标准名, 是否命中核心变量表)``。

    匹配顺序从严格到宽松：

    1. 清洗大小写、空格和标点；
    2. 直接查别名索引；
    3. 去掉 ``_present``、``patients_with_`` 等常见修饰后再查；
    4. 最后用词级别相似度（Jaccard）做保守的模糊匹配。

    ``matched_core=True`` 表示它命中了人工维护的 ``CORE`` 表；
    ``False`` 表示这是模型自造的变量，只做了名字清洗。
    """
    raw = clean_name(name)
    if not raw:
        return "unnamed", False
    if raw in ALIAS_INDEX:
        return ALIAS_INDEX[raw], True

    # 先去掉常见修饰后缀再查表，例如 _present、_status、_level 等。
    stripped = re.sub(r"_(present|status|level|value|flag|indicator)$", "", raw)
    if stripped in ALIAS_INDEX:
        return ALIAS_INDEX[stripped], True
    stripped2 = re.sub(r"^patients?_with_", "", stripped)
    if stripped2 in ALIAS_INDEX:
        return ALIAS_INDEX[stripped2], True

    # 词级别模糊匹配：取 Jaccard 相似度最高且达到 0.75 的候选，避免乱归一。
    toks = _tokens(stripped2)
    if toks:
        best, best_score = None, 0.0
        for alias, canon in ALIAS_INDEX.items():
            at = _tokens(alias)
            if not at:
                continue
            inter = len(toks & at)
            if not inter:
                continue
            score = inter / len(toks | at)
            if score > best_score:
                best, best_score = canon, score
        if best and best_score >= 0.75:
            return best, True
    return raw, False


def normalize_value(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        v = value.strip()
        low = v.lower()
        if low in {"true", "yes", "y"}:
            return True
        if low in {"false", "no", "n"}:
            return False
        if low in {"", "null", "none", "n/a", "na"}:
            return None
        m = re.fullmatch(r"-?\d+", v)
        if m:
            return int(v)
        m = re.fullmatch(r"-?\d+\.\d+", v)
        if m:
            return float(v)
    return value


# 这些字符串表示“值不确定”，不能拿来和 True/False/具体分级比较。
# 典型来源是小模型对模糊推荐输出 `"uncertain"`。
UNCERTAIN_VALUES = {
    "", "uncertain", "unknown", "indeterminate", "unclear", "maybe", "tbd",
    "null", "none", "n/a", "na", "nan",
}

_BP_RE = re.compile(r"(?<!\d)(\d{2,3})(?:\s*/\s*(\d{2,3}))?(?!\d)")


def is_uncertain(value) -> bool:
    """判断一个取值是否表示“未知/不确定”，而不是一个可用结论。"""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in UNCERTAIN_VALUES
    return False


def bp_target_parts(value) -> dict[str, int]:
    """把血压目标拆成 ``{"sbp": ..., "dbp": ...}``（能拆多少拆多少）。

    支持 ``<130/80``、``<130/<80 mm Hg``、``<130 mm Hg``、``<80 mm Hg`` 等写法。
    只有一个数字时，数值 >=110 视为收缩压目标，否则视为舒张压目标。
    """
    if not isinstance(value, str):
        return {}
    m = _BP_RE.search(value)
    if not m:
        return {}
    first = int(m.group(1))
    second = int(m.group(2)) if m.group(2) else None
    if second is not None:
        return {"sbp": first, "dbp": second}
    return {"sbp": first} if first >= 110 else {"dbp": first}


def canonical_value(var: str, value):
    """把同一个变量的不同写法折叠成可比较的规范值。

    目前处理三类历史问题：

    * ``"uncertain"`` 等模糊值 -> ``None``，后续冲突检测会跳过；
    * ``bp_target`` 的 ``<130/<80 mm Hg``、``<130/80`` -> ``<130/80``；
    * 字符串形式的 ``"true"/"false"`` 和数字字符串继续按原逻辑转换。
    """
    if is_uncertain(value):
        return None
    if var == "bp_target" and isinstance(value, str):
        parts = bp_target_parts(value)
        if "sbp" in parts and "dbp" in parts:
            return f"<{parts['sbp']}/{parts['dbp']}"
        if "sbp" in parts:
            return f"<{parts['sbp']} (SBP)"
        if "dbp" in parts:
            return f"<{parts['dbp']} (DBP)"
    return normalize_value(value)


def values_conflict(var: str, a, b) -> bool:
    """判断两个结论值是否构成真正的取值冲突。

    关键点：``uncertain`` 不是冲突；布尔值和字符串分级之间也不强行比较。
    血压目标按收缩压/舒张压分量比较，``<130/80`` 与 ``<130`` 在收缩压上相同，
    不应算作冲突。
    """
    if is_uncertain(a) or is_uncertain(b):
        return False

    if var == "bp_target":
        pa, pb = bp_target_parts(a), bp_target_parts(b)
        common = set(pa) & set(pb)
        return any(pa[k] != pb[k] for k in common)

    a_bool, b_bool = isinstance(a, bool), isinstance(b, bool)
    if a_bool or b_bool:
        return a_bool and b_bool and a != b

    a_num = isinstance(a, (int, float))
    b_num = isinstance(b, (int, float))
    if a_num and b_num:
        return abs(float(a) - float(b)) > 1e-9
    if a_num != b_num:
        # 一个数字、一个分级字符串：不是同一语义空间，交给人工审计，
        # 不在这里制造假冲突。
        return False

    return str(a).strip().lower() != str(b).strip().lower()


def normalize_edge_values(edges) -> dict:
    """就地把超边里所有原子取值规范化，并保留原值到 ``atom.meta``。"""
    changed = 0
    uncertain = 0
    for e in edges:
        for atom in list(e.tail) + [e.head]:
            raw = atom.value
            new = canonical_value(atom.var, raw)
            if new != raw:
                atom.meta = dict(atom.meta or {})
                atom.meta["raw_value"] = raw
                atom.value = new
                changed += 1
            if is_uncertain(new):
                uncertain += 1
    return {"atoms_changed": changed, "uncertain_atoms": uncertain}


def core_variable(name: str) -> Variable | None:
    meta = CORE.get(name)
    if not meta:
        return None
    return Variable(
        name=name,
        label=name.replace("_", " "),
        vtype=meta.get("vtype", "boolean"),
        unit=meta.get("unit", ""),
        values=list(meta.get("values", [])),
        domain=meta.get("domain", "shared"),
        description=meta.get("description", ""),
        aliases=list(meta.get("aliases", [])),
    )


def build_variable_table(edges) -> list[Variable]:
    """Collect every variable used by the hyperedges, with observed values."""
    seen: dict[str, dict] = {}
    for e in edges:
        for atom in list(e.tail) + [e.head]:
            name = atom.var
            slot = seen.setdefault(
                name, {"values": set(), "domain": set(), "count": 0, "quotes": []}
            )
            slot["count"] += 1
            slot["domain"].add(e.guideline)
            if atom.value is not None and not isinstance(atom.value, bool):
                slot["values"].add(str(atom.value)[:40])
            if atom.quote:
                slot["quotes"].append(atom.quote)

    out: list[Variable] = []
    for name, slot in sorted(seen.items()):
        core = core_variable(name)
        if core:
            core.values = sorted(set(core.values) | slot["values"])[:12]
            out.append(core)
        else:
            out.append(
                Variable(
                    name=name,
                    label=name.replace("_", " "),
                    vtype="boolean" if not slot["values"] else "categorical",
                    values=sorted(slot["values"])[:8],
                    domain="+".join(sorted(slot["domain"])) if len(slot["domain"]) <= 2 else "shared",
                    description=(slot["quotes"][0][:120] if slot["quotes"] else ""),
                )
            )
    return out
