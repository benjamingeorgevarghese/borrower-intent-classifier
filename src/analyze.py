"""Error analysis: which intents each model mixes up, from the saved scores.

    python src/analyze.py            # writes results/error_analysis.md

Reads results/baseline.json and results/finetune_*.json. Fine-tuned confusion
matrices are summed over seeds; they are present once a Train run has saved its
full results (the per-seed "runs").
"""
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from build_dataset import LABELS, LANGS, ROOT

SHORT = {"promise_to_pay": "promise", "already_paid": "paid", "financial_hardship": "hardship",
         "refuses_to_pay": "refuses", "dispute": "dispute", "wrong_person": "wrong", "call_back_later": "callback",
         "asks_for_details": "details"}


def load(path: Path) -> Optional[Dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def models_for(test_set: str) -> Dict[str, Dict]:
    """name -> {"f1_by_label", "macro_by_lang", "confusion" (or None), "mistakes"} for one test set."""
    out = {}
    base = load(ROOT / "results" / "baseline.json")
    if base and test_set in base:
        b = base[test_set]
        out["TF-IDF baseline"] = {"f1_by_label": b["f1_by_label"], "macro_by_lang": b["macro_f1_by_lang"],
                                  "confusion": np.array(b["confusion"]["matrix"]), "mistakes": b.get("mistakes", [])}
    for path in sorted((ROOT / "results").glob("zero_shot_*.json")):
        z = load(path) or {}
        if test_set in z and "confusion" in z[test_set]:
            out["Zero-shot (no training)"] = {
                "f1_by_label": z[test_set]["f1_by_label"], "macro_by_lang": z[test_set]["macro_f1_by_lang"],
                "confusion": np.array(z[test_set]["confusion"]["matrix"]), "mistakes": z[test_set].get("mistakes", [])}
    for path in sorted((ROOT / "results").glob("llm_*.json")):
        z = load(path) or {}
        if test_set in z:
            out[f"Prompted {path.stem[4:]}"] = {
                "f1_by_label": z[test_set]["f1_by_label"], "macro_by_lang": z[test_set]["macro_f1_by_lang"],
                "confusion": np.array(z[test_set]["confusion"]["matrix"]), "mistakes": z[test_set].get("mistakes", [])}
    for path in sorted((ROOT / "results").glob("finetune_*.json")):
        if "try" in path.stem:
            continue
        runs = (load(path) or {}).get("runs") or []
        variant = "" if path.stem == "finetune_muril-base-cased" else f" ({path.stem.replace('finetune_', '')})"
        for name, pick in ((f"Fine-tuned alone{variant}", lambda r: r.get(test_set)),
                           (f"Ensemble{variant}", lambda r: (r.get("ensemble") or {}).get(test_set))):
            parts = [pick(r) for r in runs if pick(r)]
            if not parts:
                continue
            out[name] = {
                "f1_by_label": {l: round(float(np.mean([p["f1_by_label"][l] for p in parts])), 3) for l in LABELS},
                "macro_by_lang": {g: round(float(np.mean([p["macro_f1_by_lang"][g] for p in parts])), 3)
                                  for g in LANGS if g in parts[0]["macro_f1_by_lang"]},
                "confusion": sum(np.array(p["confusion"]["matrix"]) for p in parts),
                "mistakes": [m for p in parts for m in p.get("mistakes", [])],
                "seeds": len(parts),
            }
    return out


def top_confusions(matrix: np.ndarray, n: int = 6) -> List[str]:
    pairs = [(int(matrix[i, j]), LABELS[i], LABELS[j]) for i in range(len(LABELS))
             for j in range(len(LABELS)) if i != j and matrix[i, j]]
    return [f"{gold} read as {pred}: {count}" for count, gold, pred in sorted(pairs, reverse=True)[:n]]


def matrix_table(matrix: np.ndarray) -> str:
    head = "| true \\ predicted | " + " | ".join(SHORT[l] for l in LABELS) + " |"
    rule = "|---" * (len(LABELS) + 1) + "|"
    rows = [f"| {SHORT[l]} | " + " | ".join(f"**{v}**" if i == j else (str(v) if v else "·")
                                          for j, v in enumerate(matrix[i])) + " |"
            for i, l in enumerate(LABELS)]
    return "\n".join([head, rule, *rows])


def section(test_set: str, title: str) -> List[str]:
    models = models_for(test_set)
    if not models:
        return []
    names = list(models)
    lines = [f"## {title}", "", "F1 by label (fine-tuned rows: mean over seeds):", "",
             "| Label | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for l in LABELS:
        lines.append(f"| {l} | " + " | ".join(f"{models[n]['f1_by_label'][l]:.3f}" for n in names) + " |")
    lines += ["", "Macro F1 by language:", "", "| Language | " + " | ".join(names) + " |",
              "|---" * (len(names) + 1) + "|"]
    for g in LANGS:
        lines.append(f"| {g} | " + " | ".join(f"{models[n]['macro_by_lang'].get(g, float('nan')):.3f}" for n in names) + " |")
    for n in names:
        m = models[n]
        seeds = f", summed over {m['seeds']} seeds" if m.get("seeds") else ""
        lines += ["", f"### {n}: most common mix-ups{seeds}", ""]
        lines += [f"- {c}" for c in top_confusions(m["confusion"])] or ["- none"]
        lines += ["", matrix_table(m["confusion"]), ""]
        examples = m["mistakes"][:6]
        if examples:
            lines += ["Examples:", ""]
            lines += [f"- \"{e['text']}\" ({e['lang']}): {e['gold']} read as {e['pred']}" for e in examples]
    if not any(n != "TF-IDF baseline" for n in names):
        lines += ["", "Fine-tuned rows appear here after a Train run saves its full results."]
    return lines + [""]


def main() -> None:
    lines = ["# Error analysis", "",
             "Generated by `python src/analyze.py` from the files in `results/`. All test sets are synthetic; "
             "see the README for what that means for these numbers.", ""]
    lines += section("challenge", "Challenge set (192 replies written by Claude, never trained on)")
    titles = {"groq_test": "Independent test set (written by other models through Groq)",
              "human_test": "Hand-typed test set",
              "chatgpt_test": "Independent test set (504 replies written by ChatGPT)",
              "gemini_test": "Independent test set (504 replies written by Gemini)"}
    from evaluate import extra_test_sets
    for name in extra_test_sets():
        lines += section(name, titles.get(name, f"Test set: {name}"))
    out = ROOT / "results" / "error_analysis.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
