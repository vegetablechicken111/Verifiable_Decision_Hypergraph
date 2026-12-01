# -*- coding: utf-8 -*-
"""受控决策本体：把模型自造的结论名折叠到少量共享决策变量上。

原始抽取结果中，561 个结论名里有 524 个只出现一次。也就是说，规则之间几乎
没有共享变量，依赖图自然也就不存在有意义的环。这主要是命名问题，不是临床事实：
“阿哌沙班被推荐”“DOAC 适用”“应开始抗凝治疗”其实是同一个决策。

本模块把前件和结论都映射到一个受控决策词表。映射是确定性的、可逐条检查的；
原名会保存在 ``atom.meta`` 里，不会丢失。和变量注册表一样，这是一种**表示决策**，
不是新增临床知识。

没有独立命令；它在 build 阶段被调用：

    python main.py build
"""
from __future__ import annotations

import re

from . import registry

# 规则按优先级排列，前面的模式一旦匹配成功就不再往后找。
# 每一项是 (正则模式, 标准决策变量名)。
DECISION_RULES: list[tuple[str, str]] = [
    (r"contraindic|should_not|not_recommended|avoid|harmful|do_not", "contraindication"),
    (r"dose_reduction|reduced_dose|dose_adjust|lower_dose|dose_recommendation", "oac_dose_reduced"),
    (r"triple_therap|triple_antithrombotic", "triple_therapy"),
    (r"dapt_duration|duration_of_dapt|duration_of_dual", "dapt_duration"),
    (r"anticoagul|\boac\b|\bdoac\b|warfarin|apixaban|rivaroxaban|dabigatran|edoxaban", "oac_recommended"),
    (r"antiplatelet|\baspirin\b|p2y12|clopidogrel|ticagrelor|prasugrel|\bdapt\b|dual_antiplatelet", "antiplatelet_therapy"),
    (r"left_atrial_appendage|\blaao\b|watchman|appendage_occlusion|appendage_exclusion", "laao"),
    (r"catheter_ablati|\bablation\b|\bpvi\b|cardioversion|rhythm_control|sinus_rhythm|maze", "rhythm_control"),
    (r"rate_control|ventricular_rate_control|heart_rate_control|rate_target", "rate_control"),
    (r"\bicd\b|implantable_cardioverter|\bcrt\b|cardiac_resynchronization|device_therap", "device_therapy"),
    (r"\barni\b|sacubitril|beta_blocker|mineralocorticoid|\bmra\b|spironolactone|eplerenone|sglt2|dapagliflozin|empagliflozin|\bgdmt\b|guideline_directed_medical|four_pillar", "gdmt"),
    (r"diuretic|furosemide|volume_management", "diuretic"),
    (r"statin|lipid_lowering|\bldl\b|cholesterol", "statin"),
    (r"revasculariz|\bpci\b|\bcabg\b|coronary_intervention|stent|angiograph", "revascularization"),
    (r"bp_target|sbp_goal|dbp_target|target_bp|blood_pressure_target|bp_goal", "bp_target"),
    (r"blood_pressure|antihypertensive|bp_medication|bp_lowering|start_bp|\bsbp\b|\bdbp\b", "bp_medication"),
    (r"risk_assess|risk_stratif|risk_score|cha2ds2|has_bled|calculat.*score", "risk_assessment"),
    (r"monitor|surveillance|reassess|follow_up|recheck|screening_interval", "monitoring"),
    (r"imaging|echocardio|\becho\b|stress_test|\bccta\b|ctangio|\bmpi\b|catheterization|diagnos|screening|\btest\b", "diagnostic_testing"),
    (r"referral|consult|specialist", "referral"),
    (r"hospital|admit|urgent_care|emergency", "hospitalization"),
    (r"lifestyle|diet|exercise|smoking|weight|alcohol|risk_factor_modification|patient_education|shared_decision", "lifestyle"),
    (r"hba1c|glycemic|diabetes_management", "diabetes_control"),
]

CANONICAL = {canon for _, canon in DECISION_RULES}
DRUGS = {
    "apixaban": "apixaban", "rivaroxaban": "rivaroxaban", "dabigatran": "dabigatran",
    "edoxaban": "edoxaban", "warfarin": "warfarin", "aspirin": "aspirin",
    "clopidogrel": "clopidogrel", "ticagrelor": "ticagrelor", "prasugrel": "prasugrel",
    "sacubitril": "ARNI", "spironolactone": "MRA", "eplerenone": "MRA",
    "dapagliflozin": "SGLT2i", "empagliflozin": "SGLT2i",
}


def map_var(name: str) -> tuple[str, bool]:
    """Return (canonical_name, changed)."""
    raw, _ = registry.normalize_var(name)
    if raw in registry.PATIENT_FACTS or raw in registry.CORE:
        return raw, False
    for pattern, canon in DECISION_RULES:
        if re.search(pattern, raw):
            return canon, True
    return raw, False


def _drug_from(name: str) -> str | None:
    low = name.lower()
    for key, value in DRUGS.items():
        if key in low:
            return value
    return None


def apply(edges, *, tails: bool = True) -> dict:
    """就地把前件和结论的变量名折叠到受控决策词表，并报告修改数量。

    ``tails=False`` 时只改结论。被改名的结论会把原名写入 ``meta['original_head']``；
    被改名的前件会把原名写入 ``atom.meta['original_var']``，方便追溯。
    """
    changed_heads = 0
    changed_tails = 0
    for e in edges:
        original_head = e.head.var
        mapped, did = map_var(original_head)
        if did:
            e.head.var = mapped
            changed_heads += 1
            if mapped == "contraindication":
                e.head.value = True
            e.meta["original_head"] = original_head
        if tails:
            for atom in e.tail:
                original = atom.var
                mapped, did = map_var(original)
                if did:
                    atom.var = mapped
                    atom.meta = {"original_var": original}
                    changed_tails += 1
    return {
        "changed_heads": changed_heads,
        "changed_tails": changed_tails,
        "canonical_decisions": sorted(CANONICAL),
    }
