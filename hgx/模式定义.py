# -*- coding: utf-8 -*-
"""决策超图的核心数据模型。

一条超边是本系统最小的规则单位，写成：

    e = (T_e, h_e, g_e, Phi_e)

各字段含义：

* ``T_e``：合取前件（tail）。里面每个原子都必须成立，这条规则才会触发。
* ``h_e``：唯一结论（head）。规则只写一个决策变量。
* ``g_e``：守卫条件（guard）。包含优先级、时间性和例外情况。
* ``Phi_e``：证据锚点。每个原子都保留原文引文和字符起止位置。

为什么不用普通二元边：像“房颤 + 射血分数降低 + eGFR<30 => 减少抗凝药剂量”
这种规则，本质上是一个 n 元关系。如果拆成若干两两相连的边，就会额外声明
一些原文并不存在的二元关系。超边把整个前件集合作为一个对象保存。

本模块只定义数据结构，不执行任何命令。数据通常由以下命令间接产生：

    python main.py extract   # 生成 Hyperedge 列表
    python main.py build     # 把 Hyperedge 组装成最终图
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

# 允许的比较运算符：等于/不等于/大小比较/集合包含/存在性判断。
OPS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "exists", "not_exists"}

# 规则类型：用于统计和报告，不参与推理逻辑。
KINDS = {
    "treatment",           # 治疗建议
    "diagnosis",           # 诊断判断
    "risk_assessment",     # 风险评估
    "monitoring",          # 随访或监测
    "dose",                # 剂量调整
    "lifestyle",           # 生活方式干预
    "procedure",           # 操作或手术
    "follow_up",           # 转诊/再评估
    "other",               # 无法归类
}

# 风险等级：high 表示用错时可能带来伤害。
RISKS = {"high", "moderate", "low"}

# 时间性： none 表示没有特殊时间要求；before/after/ongoing 表示时机约束。
TEMPORALITY = {"none", "before", "after", "ongoing"}


@dataclass
class Atom:
    var: str
    op: str = "eq"
    value: Any = True
    negated: bool = False
    quote: str = ""
    quote_start: int = -1
    quote_end: int = -1
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Atom":
        return cls(
            var=str(d.get("var") or "").strip(),
            op=str(d.get("op") or "eq").strip().lower(),
            value=d.get("value", True),
            negated=bool(d.get("negated", False)),
            quote=str(d.get("quote") or ""),
            quote_start=int(d.get("quote_start", -1)),
            quote_end=int(d.get("quote_end", -1)),
            meta=d.get("meta", {}) or {},
        )

    def text(self) -> str:
        neg = "NOT " if self.negated else ""
        return f"{neg}{self.var} {self.op} {self.value}"


@dataclass
class Guard:
    priority: int = 1
    temporality: str = "none"
    exception: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Guard":
        d = d or {}
        try:
            pr = int(d.get("priority", 1))
        except (TypeError, ValueError):
            pr = 1
        temporality = str(d.get("temporality") or "none").lower()
        if temporality not in TEMPORALITY:
            temporality = "none"
        return cls(priority=pr, temporality=temporality, exception=str(d.get("exception") or ""))


@dataclass
class Hyperedge:
    id: str
    recommendation_id: str
    guideline: str
    section: str
    cor: str
    loe: str
    tail: list[Atom] = field(default_factory=list)
    head: Atom = field(default_factory=lambda: Atom("undefined"))
    guard: Guard = field(default_factory=Guard)
    kind: str = "other"
    population: str = ""
    risk_level: str = "moderate"
    rationale: str = ""
    origin: str = "guideline"  # guideline | interface | manual
    license: str = ""  # why a cross-domain variable may be read here
    citation: str = ""
    source_file: str = ""
    source_line: int = 0
    text: str = ""
    support_text: str = ""
    meta: dict = field(default_factory=dict)

    # -------------------------------- 便捷属性与序列化辅助方法 --------------------------------
    @property
    def head_var(self) -> str:
        return self.head.var

    @property
    def tail_vars(self) -> set[str]:
        return {a.var for a in self.tail}

    @property
    def all_vars(self) -> set[str]:
        return self.tail_vars | {self.head.var}

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Hyperedge":
        return cls(
            id=d["id"],
            recommendation_id=d.get("recommendation_id", ""),
            guideline=d.get("guideline", ""),
            section=d.get("section", ""),
            cor=d.get("cor", ""),
            loe=d.get("loe", ""),
            tail=[Atom.from_dict(a) for a in d.get("tail", [])],
            head=Atom.from_dict(d.get("head", {"var": "undefined"})),
            guard=Guard.from_dict(d.get("guard")),
            kind=d.get("kind", "other"),
            population=d.get("population", ""),
            risk_level=d.get("risk_level", "moderate"),
            rationale=d.get("rationale", ""),
            origin=d.get("origin", "guideline"),
            license=d.get("license", ""),
            citation=d.get("citation", ""),
            source_file=d.get("source_file", ""),
            source_line=int(d.get("source_line", 0) or 0),
            text=d.get("text", ""),
            support_text=d.get("support_text", ""),
            meta=d.get("meta", {}) or {},
        )


# 规则之间的关系类型。注意它描述的是“两条规则”的关系，而不是变量关系：
#
#   enables       A 的结论是 B 的前件（链式推导）
#   exception     B 是 A 的例外或排除条件
#   requires      A 要求先满足 B 的结论
#   conflicts     A 与 B 对同一决策给出相反取值
#   same_decision A 与 B 其实在讲同一个决策，只是措辞不同
LINK_TYPES = {"enables", "exception", "requires", "conflicts", "same_decision"}


@dataclass
class RuleLink:
    """规则到规则的有向关系。

    为什么单独建一个类型，而不是塞进 ``Hyperedge``：
    超边表示“变量 -> 变量”，而这里表示“规则 -> 规则”。两者语义不同，
    混在一起会让图的统计口径变糊。分开存以后，``Hyperedge`` 仍然只描述
    临床规则，``RuleLink`` 专门描述规则之间的耦合，可以独立校验和导出。

    每条链接都必须带 ``quote``（原文引文），这是把“自动发现的关系”和
    “模型编造的关系”区分开的唯一硬约束。
    """

    src: str
    dst: str
    rel: str
    quote: str = ""
    rationale: str = ""
    origin: str = "aligned"  # aligned（确定性推导）| llm（章节级全局抽取）
    quote_start: int = -1
    quote_end: int = -1
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RuleLink":
        return cls(
            src=str(d.get("src") or ""),
            dst=str(d.get("dst") or ""),
            rel=str(d.get("rel") or "enables"),
            quote=str(d.get("quote") or ""),
            rationale=str(d.get("rationale") or ""),
            origin=str(d.get("origin") or "aligned"),
            quote_start=int(d.get("quote_start", -1) or -1),
            quote_end=int(d.get("quote_end", -1) or -1),
            meta=d.get("meta", {}) or {},
        )


@dataclass
class Variable:
    name: str
    label: str = ""
    vtype: str = "boolean"  # boolean | categorical | numeric | ordinal | text
    unit: str = ""
    values: list = field(default_factory=list)
    domain: str = ""  # guideline short name, or "shared"
    description: str = ""
    aliases: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Variable":
        return cls(**{k: d.get(k, v) for k, v in {
            "name": "", "label": "", "vtype": "boolean", "unit": "",
            "values": [], "domain": "", "description": "", "aliases": [],
        }.items()})


def dump_json(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
