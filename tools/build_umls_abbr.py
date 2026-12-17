"""Build out/umls_abbr.json (abbreviation -> expansion) and extend out/umls_links.json.

Run from the repo root:
    python tools/build_umls_abbr.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ABBR = ROOT / "out" / "umls_abbr.json"
OUT_LINKS = ROOT / "out" / "umls_links.json"
FOUND = Path(__file__).resolve().parent.parent.parent / "work" / "umls_probe_found.json"

MANUAL = {
    "af": "atrial fibrillation", "hf": "heart failure", "ckd": "chronic kidney disease",
    "ccd": "chronic coronary disease", "cad": "coronary artery disease", "acs": "acute coronary syndrome",
    "mi": "myocardial infarction", "oac": "anticoagulation", "doac": "direct oral anticoagulant",
    "t2d": "type 2 diabetes", "pci": "percutaneous coronary intervention",
    "cabg": "coronary artery bypass graft", "lvef": "left ventricular ejection fraction",
    "nyha": "new york heart association", "raasi": "renin angiotensin aldosterone system inhibitor",
    "acei": "ace inhibitor", "arb": "angiotensin receptor blocker", "mra": "mineralocorticoid receptor antagonist",
    "bnp": "brain natriuretic peptide", "inr": "international normalized ratio", "tia": "transient ischemic attack",
    "ich": "intracranial hemorrhage", "svt": "supraventricular tachycardia", "afl": "atrial flutter",
    "vhd": "valvular heart disease", "lbbb": "left bundle branch block", "crt": "cardiac resynchronization therapy",
    "bmi": "body mass index", "egfr": "estimated glomerular filtration rate", "tsh": "thyroid stimulating hormone",
    "dapt": "dual antiplatelet therapy", "scad": "spontaneous coronary artery dissection",
    "gdmt": "guideline directed medical therapy", "ihd": "ischemic heart disease",
    "pad": "peripheral artery disease", "copd": "chronic obstructive pulmonary disease",
}


def main():
    abbr = dict(MANUAL)
    pat = re.compile(r"([A-Za-z][A-Za-z\- ]{2,50}?)\s*\(([A-Z][A-Za-z0-9]{1,8})\)")
    cnt = {}
    for f in (ROOT / "parsed_guidelines").rglob("*.md"):
        t = f.read_text(encoding="utf-8", errors="replace")
        for m in pat.finditer(t):
            full = " ".join(m.group(1).lower().split())
            ab = m.group(2).lower()
            if 1 <= len(full.split()) <= 6:
                cnt.setdefault(ab, Counter())[full] += 1
    for ab, c in cnt.items():
        if ab in abbr:
            continue
        full = c.most_common(1)[0][0]
        words = full.split()
        if len(words) <= 5 and not any(w in ("because", "patients", "with", "and", "the") for w in words):
            abbr[ab] = full
    OUT_ABBR.write_text(json.dumps(abbr, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT_ABBR, len(abbr), "abbreviations")

    # merge the single-word / expanded aliases found by the probe into the map
    old = json.loads(OUT_LINKS.read_text(encoding="utf-8")) if OUT_LINKS.exists() else {}
    found = json.loads(FOUND.read_text(encoding="utf-8")) if FOUND.exists() else {}
    merged = dict(old)
    added = 0
    for k, v in found.items():
        if k not in merged:
            merged[k] = v
            added += 1
    OUT_LINKS.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    print("umls_links:", len(old), "+", added, "->", len(merged))


if __name__ == "__main__":
    main()
