# -*- coding: utf-8 -*-
"""患者状态适配层：把外部 JSON/EHR 字段归一成引擎可吃的患者事实。

当前项目的推理引擎要求输入一个 ``{变量名: 取值}`` 的字典。真实病历不会长这样：
字段名可能是 ``AF``、``eGFR``、``性别``；还可能缺很多规则需要的变量。

本模块提供三个能力：

* ``normalize_patient``：字段名和取值都走变量注册表；
* ``missing_requirements``：列出规则需要但患者记录没有的变量；
* ``make_template``：从当前超图生成一个可填写的患者 JSON 模板。

命令行用法：

    python main.py patient-template
    python main.py run --patient data/patient.json
    python main.py run --patient data/patient.json --explain oac_recommended
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from . import registry


def normalize_patient(raw: dict) -> tuple[dict, list[str]]:
    """归一患者字段，返回 ``(规范化后的字典, 无法识别的字段名列表)``。"""
    out: dict = {}
    unrecognized: list[str] = []
    for key, value in (raw or {}).items():
        name, _matched = registry.normalize_var(key)
        if not name or name == "unnamed":
            unrecognized.append(str(key))
            continue
        out[name] = registry.canonical_value(name, value)
    return out, unrecognized


def load_patient(path: str | Path) -> tuple[dict, list[str]]:
    """读取患者 JSON 或单行 CSV，并归一化字段名/取值。

    CSV 适合从 EHR 导出单条患者记录；表头就是变量名，第一行是患者取值。
    多行 CSV 目前只取第一行，避免误把人群表当成单个患者。
    """
    p = Path(path)
    if p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            raise ValueError("患者 CSV 没有数据行")
        payload = rows[0]
    else:
        payload = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("患者 JSON 顶层必须是对象，例如 {\"af_present\": true}")
    return normalize_patient(payload)


def required_variables(edges) -> dict[str, dict]:
    """统计图中每个前件变量被多少条规则需要，以及它是不是患者事实。"""
    info: dict[str, dict] = defaultdict(
        lambda: {"rules": 0, "guidelines": set(), "domain": "", "vtype": "", "unit": ""}
    )
    for e in edges:
        # fallback 是审计占位节点，不需要患者提供对应事实。
        if getattr(e, "origin", "") == "fallback":
            continue
        for atom in e.tail:
            slot = info[atom.var]
            slot["rules"] += 1
            slot["guidelines"].add(e.guideline)
    for var in list(info):
        core = registry.core_variable(var)
        if core:
            info[var]["domain"] = core.domain
            info[var]["vtype"] = core.vtype
            info[var]["unit"] = core.unit
        else:
            info[var]["vtype"] = "unknown"
        info[var]["patient_fact"] = var in registry.PATIENT_FACTS
        info[var]["guidelines"] = sorted(info[var]["guidelines"])
    return dict(info)


def missing_requirements(edges, patient: dict) -> list[dict]:
    """列出规则需要但患者状态里没有（或为 None）的变量，按被需要次数降序。"""
    req = required_variables(edges)
    out = []
    for var, slot in req.items():
        if var not in patient or registry.is_uncertain(patient.get(var)):
            out.append({"var": var, **slot})
    return sorted(out, key=lambda x: (-x["rules"], x["var"]))


def coverage(edges, patient: dict) -> dict:
    """计算患者事实对规则前件变量的覆盖情况，供 CLI 显示。"""
    req = required_variables(edges)
    have = {v for v in req if v in patient and not registry.is_uncertain(patient.get(v))}
    return {
        "required_variables": len(req),
        "provided_variables": len(have),
        "coverage_rate": round(len(have) / max(1, len(req)), 4),
        "missing": missing_requirements(edges, patient)[:40],
    }


def make_template(edges) -> dict:
    """生成一个空值患者模板，键是引擎需要的标准变量名。"""
    template = {}
    for var, slot in required_variables(edges).items():
        template[var] = None
    return dict(sorted(template.items()))
