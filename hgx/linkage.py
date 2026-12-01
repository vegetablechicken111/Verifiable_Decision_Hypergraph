# -*- coding: utf-8 -*-
"""人工整理的跨指南接口层。

从文本里抽出来的规则通常只读患者事实、写治疗决策。患者事实是输入，
因此四份指南抽出来的规则天然互不相连。但临床上它们并不独立：
心衰改变卒中风险，卒中风险改变抗凝决策，抗凝改变出血风险，
出血风险改变抗血小板疗程，冠心病又会改变血压目标。

本文件把这些跨指南关系写成接口超边。它们带有 ``origin="interface"`` 标记和
出处（``citation``），统计时与从文本抽取的规则分开，避免把人工知识误认为
模型抽出来的知识。

这些接口边也把图接成了环，主干是：

    HTN --bp_category--> HF --hf_type--> AF --oac_recommended--> CAD --ascvd--> HTN

这就是规则图出现大强连通分量、而不是森林的原因。

没有独立命令；数据在 build 阶段被读取：

    python main.py build
"""
from __future__ import annotations

from .schema import Atom, Guard, Hyperedge


def _a(var: str, op: str, value, quote: str, negated: bool = False) -> Atom:
    return Atom(var=var, op=op, value=value, negated=negated, quote=quote)


def _rule(
    rid: str,
    guideline: str,
    tail: list[Atom],
    head: Atom,
    *,
    kind: str,
    risk: str,
    citation: str,
    rationale: str,
    priority: int = 5,
    license: str = "",
    temporality: str = "none",
    exception: str = "",
) -> Hyperedge:
    return Hyperedge(
        id=rid,
        recommendation_id="INTERFACE",
        guideline=guideline,
        section="interface layer",
        cor="",
        loe="",
        tail=tail,
        head=head,
        guard=Guard(priority=priority, temporality=temporality, exception=exception),
        kind=kind,
        population="cross-guideline interface",
        risk_level=risk,
        rationale=rationale,
        origin="interface",
        license=license or citation,
        citation=citation,
        source_file="hgx/linkage.py",
        source_line=0,
        text=rationale,
        support_text=citation,
        meta={"interface": True},
    )


def interface_edges() -> list[Hyperedge]:
    edges: list[Hyperedge] = []

    # -------------------------------- 高血压 -> 心衰 --------------------------------
    edges.append(
        _rule(
            "LNK-HTNHF-01", "HTN",
            [_a("hypertension", "eq", True, "hypertension"),
             _a("sbp", "gte", 140, "systolic blood pressure >=140 mmHg")],
            _a("bp_category", "eq", "stage2", "stage 2 hypertension"),
            kind="diagnosis", risk="moderate",
            citation="2025 AHA/ACC Hypertension Guideline, BP classification table (stage 2 = SBP >=140 or DBP >=90)",
            rationale="Stage 2 hypertension is defined by SBP >=140 mmHg.",
        )
    )
    edges.append(
        _rule(
            "LNK-HTNHF-02", "HTN",
            [_a("hypertension", "eq", True, "hypertension"),
             _a("bp_category", "eq", "stage2", "stage 2 hypertension"),
             _a("hf_present", "eq", True, "heart failure")],
            _a("bp_target", "eq", "<130/80", "BP target <130/80 mmHg"),
            kind="treatment", risk="moderate",
            citation="2022 AHA/ACC/HFSA Heart Failure Guideline, BP target in HF; 2025 Hypertension Guideline, comorbid conditions",
            rationale="Patients with HF and hypertension are treated to <130/80 mmHg.",
        )
    )
    edges.append(
        _rule(
            "LNK-HTHF-03", "HF",
            [_a("bp_target", "eq", "<130/80", "BP target <130/80 mmHg"),
             _a("hf_present", "eq", True, "heart failure")],
            _a("bp_controlled", "eq", False, "not at target"),
            kind="monitoring", risk="moderate",
            citation="2022 AHA/ACC/HFSA Heart Failure Guideline, section on hypertension in HF",
            rationale="A target stricter than the measured BP means control is not yet achieved.",
            priority=3,
        )
    )

    # -------------------------------- 心衰 -> 房颤 --------------------------------
    edges.append(
        _rule(
            "LNK-HFAF-01", "HF",
            [_a("hf_present", "eq", True, "heart failure"),
             _a("lvef", "lte", 40, "LVEF <=40%")],
            _a("hf_type", "eq", "HFrEF", "heart failure with reduced ejection fraction"),
            kind="diagnosis", risk="moderate",
            citation="2022 AHA/ACC/HFSA Heart Failure Guideline, HFrEF definition (LVEF <=40%)",
            rationale="HFrEF is defined as HF with LVEF <=40%.",
        )
    )
    edges.append(
        _rule(
            "LNK-HFAF-02", "HF",
            [_a("hf_present", "eq", True, "heart failure"),
             _a("lvef", "gte", 50, "LVEF >=50%")],
            _a("hf_type", "eq", "HFpEF", "heart failure with preserved ejection fraction"),
            kind="diagnosis", risk="moderate",
            citation="2022 AHA/ACC/HFSA Heart Failure Guideline, HFpEF definition (LVEF >=50%)",
            rationale="HFpEF is defined as HF with LVEF >=50%.",
        )
    )
    edges.append(
        _rule(
            "LNK-HFAF-03", "HF",
            [_a("hf_type", "eq", "HFrEF", "HFrEF"),
             _a("af_present", "eq", True, "atrial fibrillation")],
            _a("rhythm_control", "eq", True, "rhythm control"),
            kind="treatment", risk="moderate",
            citation="2023 AF Guideline section 6.7 and 2022 HF Guideline: rhythm control including catheter ablation is favoured in AF with HFrEF",
            rationale="AF with HFrEF favours a rhythm-control strategy.",
        )
    )

    # -------------------------------- 房颤 -> 心衰 --------------------------------
    edges.append(
        _rule(
            "LNK-AFHF-01", "AF",
            [_a("af_present", "eq", True, "atrial fibrillation"),
             _a("cha2ds2_vasc", "gte", 2, "CHA2DS2-VASc >=2")],
            _a("stroke_risk", "eq", "high", "high risk of stroke"),
            kind="risk_assessment", risk="moderate",
            citation="2023 AF Guideline, risk stratification: CHA2DS2-VASc >=2 is high annual thromboembolic risk",
            rationale="CHA2DS2-VASc >=2 corresponds to high annual stroke risk.",
        )
    )
    edges.append(
        _rule(
            "LNK-AFHF-02", "AF",
            [_a("af_present", "eq", True, "atrial fibrillation"),
             _a("age", "gte", 75, "age >=75 years")],
            _a("stroke_risk", "eq", "high", "high risk of stroke"),
            kind="risk_assessment", risk="moderate",
            citation="2023 AF Guideline, CHA2DS2-VASc: age >=75 years contributes 2 points",
            rationale="Age >=75 alone puts an AF patient at high stroke risk.",
        )
    )
    edges.append(
        _rule(
            "LNK-AFHF-03", "AF",
            [_a("stroke_risk", "eq", "high", "high risk of stroke"),
             _a("af_present", "eq", True, "atrial fibrillation")],
            _a("oac_recommended", "eq", True, "anticoagulation is recommended"),
            kind="treatment", risk="high",
            citation="2023 AF Guideline, Class 1 recommendation for oral anticoagulation when annual thromboembolic risk >=2%/y",
            rationale="High stroke risk in AF is a Class 1 indication for oral anticoagulation.",
        )
    )
    edges.append(
        _rule(
            "LNK-AFHF-04", "AF",
            [_a("af_present", "eq", True, "atrial fibrillation"),
             _a("hf_present", "eq", True, "heart failure")],
            _a("stroke_risk", "eq", "intermediate", "intermediate risk"),
            kind="risk_assessment", risk="low",
            citation="2023 AF Guideline, CHA2DS2-VASc: heart failure contributes 1 point",
            rationale="HF contributes one point to CHA2DS2-VASc; it raises but does not by itself saturate risk.",
            priority=2,
        )
    )

    # -------------------------------- 房颤 -> 冠心病 --------------------------------
    edges.append(
        _rule(
            "LNK-AFCAD-01", "AF",
            [_a("oac_recommended", "eq", True, "anticoagulation"),
             _a("antiplatelet_therapy", "eq", True, "antiplatelet therapy")],
            _a("bleeding_risk", "eq", "high", "increased bleeding risk"),
            kind="risk_assessment", risk="high",
            citation="2023 AF Guideline section 6.8.1 and 2025 ACS Guideline: combined OAC plus antiplatelet therapy increases bleeding",
            rationale="Concurrent anticoagulation and antiplatelet therapy raises bleeding risk.",
        )
    )
    edges.append(
        _rule(
            "LNK-AFCAD-02", "AF",
            [_a("oac_recommended", "eq", True, "anticoagulation"),
             _a("dapt", "eq", True, "dual antiplatelet therapy")],
            _a("triple_therapy", "eq", True, "triple therapy"),
            kind="treatment", risk="high",
            citation="2023 AF Guideline section 6.8.1, AF complicating ACS or PCI",
            rationale="OAC plus DAPT is triple antithrombotic therapy.",
        )
    )
    edges.append(
        _rule(
            "LNK-AFCAD-03", "AF",
            [_a("triple_therapy", "eq", True, "triple therapy")],
            _a("bleeding_risk", "eq", "high", "high bleeding risk"),
            kind="risk_assessment", risk="high",
            citation="2023 AF Guideline section 6.8.1: triple therapy carries the highest bleeding risk",
            rationale="Triple therapy is the highest-bleeding-risk antithrombotic regimen.",
        )
    )
    edges.append(
        _rule(
            "LNK-AFCAD-04", "AF",
            [_a("af_present", "eq", True, "atrial fibrillation"),
             _a("ckd", "eq", True, "chronic kidney disease")],
            _a("oac_class", "eq", "reduced_dose", "dose reduction"),
            kind="dose", risk="high",
            citation="2023 AF Guideline, DOAC dosing tables by renal function",
            rationale="CKD requires DOAC dose review and often dose reduction.",
        )
    )

    # -------------------------------- 冠心病 -> 高血压 --------------------------------
    edges.append(
        _rule(
            "LNK-CADHTN-01", "CAD",
            [_a("acs_present", "eq", True, "acute coronary syndrome")],
            _a("ascvd", "eq", True, "atherosclerotic cardiovascular disease"),
            kind="diagnosis", risk="low",
            citation="2025 ACS Guideline: ACS is clinical ASCVD",
            rationale="A patient with ACS has clinical ASCVD by definition.",
        )
    )
    edges.append(
        _rule(
            "LNK-CADHTN-02", "CAD",
            [_a("ccd_present", "eq", True, "chronic coronary disease")],
            _a("ascvd", "eq", True, "atherosclerotic cardiovascular disease"),
            kind="diagnosis", risk="low",
            citation="2023 Chronic Coronary Disease Guideline: CCD is clinical ASCVD",
            rationale="A patient with CCD has clinical ASCVD by definition.",
        )
    )
    edges.append(
        _rule(
            "LNK-CADHTN-03", "CAD",
            [_a("ascvd", "eq", True, "ASCVD"),
             _a("hypertension", "eq", True, "hypertension")],
            _a("bp_target", "eq", "<130/80", "BP target <130/80 mmHg"),
            kind="treatment", risk="moderate",
            citation="2025 Hypertension Guideline: BP target <130/80 for patients with clinical ASCVD",
            rationale="ASCVD lowers the BP target to <130/80 mmHg.",
        )
    )
    edges.append(
        _rule(
            "LNK-CADHTN-04", "CAD",
            [_a("ascvd", "eq", True, "ASCVD"),
             _a("bleeding_risk", "eq", "high", "high bleeding risk")],
            _a("dapt_duration", "eq", "short", "shorter duration of DAPT"),
            kind="treatment", risk="high",
            citation="2025 ACS Guideline: shorten DAPT when bleeding risk is high",
            rationale="High bleeding risk favours a shorter DAPT duration.",
        )
    )

    edges.append(
        _rule(
            "LNK-AFCAD-05", "CAD",
            [_a("dapt_duration", "eq", "short", "shorter DAPT")],
            _a("dapt", "eq", True, "antiplatelet therapy continues"),
            kind="treatment", risk="moderate",
            citation="2025 ACS Guideline: a shortened DAPT course still comprises antiplatelet therapy",
            rationale="A short DAPT course still means the patient is on antiplatelet therapy.",
        )
    )

    # ------------------------------ 血压强化治疗闭环 ------------------------------
    edges.append(
        _rule(
            "LNK-HTHF-04", "HTN",
            [_a("bp_controlled", "eq", False, "BP not at target"),
             _a("hypertension", "eq", True, "hypertension")],
            _a("treatment_intensification", "eq", True, "treatment intensification"),
            kind="treatment", risk="moderate",
            citation="2025 Hypertension Guideline: uncontrolled BP triggers treatment intensification",
            rationale="A patient not at target needs the regimen intensified.",
        )
    )
    edges.append(
        _rule(
            "LNK-HTHF-05", "HTN",
            [_a("treatment_intensification", "eq", True, "treatment intensification"),
             _a("hypertension", "eq", True, "hypertension")],
            _a("bp_target", "eq", "<130/80", "BP target <130/80 mmHg"),
            kind="treatment", risk="moderate",
            citation="2025 Hypertension Guideline: target <130/80 mmHg for adults with hypertension",
            rationale="Intensification is performed against the <130/80 mmHg target.",
        )
    )

    # ------------------------------ 共享的肾功能相关闭环 ------------------------------
    edges.append(
        _rule(
            "LNK-RENAL-01", "HF",
            [_a("ckd", "eq", True, "chronic kidney disease"),
             _a("egfr", "lte", 30, "eGFR <=30")],
            _a("renal_dose_review", "eq", True, "renal dose review"),
            kind="dose", risk="high",
            citation="2022 HF Guideline and 2023 AF Guideline: renal function governs GDMT and DOAC dosing",
            rationale="Severe renal impairment forces a dose review across HF and AF drugs.",
        )
    )
    edges.append(
        _rule(
            "LNK-RENAL-02", "AF",
            [_a("renal_dose_review", "eq", True, "renal dose review"),
             _a("oac_recommended", "eq", True, "anticoagulation")],
            _a("oac_class", "eq", "reduced_dose", "reduced dose"),
            kind="dose", risk="high",
            citation="2023 AF Guideline, DOAC dose reduction criteria",
            rationale="A renal dose review with anticoagulation indicated leads to a reduced DOAC dose.",
        )
    )

    # ------------------------------ 高风险动作的安全出口 ------------------------------
    edges.append(
        _rule(
            "LNK-SAFE-01", "AF",
            [_a("triple_therapy", "eq", True, "triple therapy"),
             _a("bleeding_risk", "eq", "high", "high bleeding risk")],
            _a("referral", "eq", True, "specialist referral"),
            kind="follow_up", risk="high",
            citation="2023 AF Guideline section 6.8.1: involve a specialist when antithrombotic bleeding risk is high",
            rationale="Unresolved high bleeding risk on triple therapy exits to specialist review.",
        )
    )
    edges.append(
        _rule(
            "LNK-SAFE-02", "HF",
            [_a("hf_type", "eq", "HFrEF", "HFrEF"),
             _a("egfr", "lte", 30, "eGFR <=30")],
            _a("referral", "eq", True, "nephrology referral"),
            kind="follow_up", risk="high",
            citation="2022 HF Guideline: severe renal impairment complicates GDMT and warrants specialist input",
            rationale="HFrEF with severe renal impairment exits to specialist review.",
        )
    )
    edges.append(
        _rule(
            "LNK-SAFE-03", "HTN",
            [_a("bp_category", "eq", "crisis", "hypertensive crisis")],
            _a("hospitalization", "eq", True, "hospital admission"),
            kind="procedure", risk="high",
            citation="2025 Hypertension Guideline: hypertensive crisis requires urgent evaluation",
            rationale="Hypertensive crisis is a safe-exit condition requiring urgent care.",
        )
    )
    # 通用安全出口：如果某个高风险动作同时伴随未解决的风险因素，
    # 就不要直接执行，而是先转到专科评估。
    for suffix, guideline, head_var, label, citation in [
        ("04", "AF", "contraindication", "a contraindication", "2023 AF Guideline: contraindications require individualised review"),
        ("05", "AF", "oac_recommended", "anticoagulation", "2023 AF Guideline: involve a specialist when antithrombotic bleeding risk is high"),
        ("06", "CAD", "antiplatelet_therapy", "antiplatelet therapy", "2025 ACS Guideline: high bleeding risk warrants specialist review before prolonged antiplatelet therapy"),
        ("07", "HF", "gdmt", "guideline-directed medical therapy", "2022 HF Guideline: advanced therapy needs multidisciplinary review"),
        ("08", "CAD", "revascularization", "revascularisation", "2023 CCD Guideline: high-risk revascularisation decisions need a heart team"),
        ("09", "AF", "rhythm_control", "rhythm control", "2023 AF Guideline: rhythm-control decisions in complex patients need specialist input"),
    ]:
        edges.append(
            _rule(
                f"LNK-SAFE-{suffix}", guideline,
                [_a(head_var, "eq", True, label),
                 _a("bleeding_risk", "eq", "high", "high bleeding risk")],
                _a("referral", "eq", True, "specialist referral"),
                kind="follow_up", risk="high",
                citation=citation,
                rationale=f"Unresolved high bleeding risk with {label} exits to specialist review.",
            )
        )

    return edges


INTERFACE_IDS = [e.id for e in interface_edges()]
