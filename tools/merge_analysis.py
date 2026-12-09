"""概念合并分析：embedding 相似度 + token 守卫（离线工具，不参与主流程）。

结论（2026-12-09）：**embedding 不能自动合并变量。**
在 859 个变量上，cosine ≥0.95 的候选有 200 对，但其中既有极性相反
（`left_main_stenosis` vs `no_left_main_stenosis`）、单位不同
（`ahre_duration_hours` vs `ahre_duration_minutes`），也有语序决定方向的
（`cabg_over_pci` vs `pci_over_cabg`，相似度 0.998）。

加三道守卫（极性 / 单位 / 偏好方向）后，只剩 4 对可以安全自动合并；
另有 171 对只能作为人工确认的"suggestion"。

用法：
    set HF_HUB_OFFLINE=1
    python tools/merge_analysis.py
需要 `work/models/pubmedbert-st`（PubMedBERT sentence encoder，418 MB）。
"""
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

VDH = Path(r"C:\zhuangji\GRM\12月工作\VDH")
MODEL = r"C:\zhuangji\GRM\12月工作\work\models\pubmedbert-st"
TAU = 0.95

POLARITY = {"over", "under", "absent", "present", "no", "not", "non", "without", "with",
            "increase", "decrease", "high", "low", "before", "after"}
UNITS = {"hours", "minutes", "days", "weeks", "months", "years", "mg", "ml", "mmhg", "percent"}

graph = json.loads((VDH / "data" / "hypergraph.json").read_text(encoding="utf-8"))
names = sorted({v["name"] for v in graph["variables"] if v.get("name")})

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL).eval()


def embed(texts, batch=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            chunk = [t.replace("_", " ") for t in texts[i : i + batch]]
            enc = tok(chunk, padding=True, truncation=True, max_length=64, return_tensors="pt")
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.vstack(out)


V = embed(names)
sim = V @ V.T
np.fill_diagonal(sim, 0)
tokens = {n: set(n.split("_")) for n in names}


def _reversed_relation(a: str, b: str) -> bool:
    """X_over_Y 与 Y_over_X 词元相同但方向相反。"""
    for sep in ("over", "vs", "versus", "than"):
        i, j = a.split("_"), b.split("_")
        if sep in i and sep in j and set(i) == set(j) and i.index(sep) == j.index(sep):
            left_a, right_a = i[: i.index(sep)], i[i.index(sep) + 1:]
            left_b, right_b = j[: j.index(sep)], j[j.index(sep) + 1:]
            if left_a == right_b and right_a == left_b:
                return True
    return False


def guard(a: str, b: str) -> str | None:
    if _reversed_relation(a, b):
        return "reversed_preference"
    ta, tb = tokens[a], tokens[b]
    if (ta & POLARITY) != (tb & POLARITY):
        return "polarity"
    if (ta & UNITS) != (tb & UNITS):
        return "unit"
    return None


auto, suggested, blocked = [], [], []
for i, j in itertools.combinations(range(len(names)), 2):
    if sim[i, j] < TAU:
        continue
    a, b = names[i], names[j]
    why = guard(a, b)
    if why:
        blocked.append((float(sim[i, j]), a, b, why))
    elif tokens[a] == tokens[b]:
        auto.append((float(sim[i, j]), a, b))
    else:
        suggested.append((float(sim[i, j]), a, b))

for lst in (auto, suggested, blocked):
    lst.sort(reverse=True)

print(f"tau={TAU} 自动合并: {len(auto)} | 候选待确认: {len(suggested)} | 被守卫拦下: {len(blocked)}")
for s, a, b in auto:
    print(f"  AUTO {s:.3f} {a} <=> {b}")
for s, a, b, w in blocked[:6]:
    print(f"  BLOCK [{w}] {s:.3f} {a} <=> {b}")

out = {
    "tau": TAU,
    "auto_merges": [{"score": s, "a": a, "b": b} for s, a, b in auto],
    "suggested_merges": [{"score": s, "a": a, "b": b} for s, a, b in suggested],
    "blocked": [{"score": s, "a": a, "b": b, "reason": w} for s, a, b, w in blocked],
}
(VDH / "out" / "concept_merges.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved out/concept_merges.json")
