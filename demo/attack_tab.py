"""Data helpers for the demo tab "Can an attacker tell?".

Plain Python (standard library only), so it works with any web framework.
It reads the three CSVs written by export_demo_scores.py and gives the tab
everything it shows:

    from attack_tab import AttackTab
    tab = AttackTab("demo_attack_data")

    tab.explanation          # one-line text for the top of the tab
    tab.cards()              # part 2: one dict per model, in display order
    tab.pickable_images()    # part 3: deleted images caught on the original model
    tab.verdicts(image_id)   # part 3: per-model result for one picked image
    tab.random_pick()        # part 3: a random image from the pick list

Run this file directly to print everything as a quick check:
    python attack_tab.py demo_attack_data
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

ORDER = ["Original", "FT", "GA", "RL", "SalUn", "Retrained"]

CARD_NOTES = {
    "Original": "Trained on these images: this is how much the attack catches before any unlearning.",
    "FT": "Fine-tuning on the remaining data barely changes what the attacker sees.",
    "GA": "Gradient ascent at the selected setting barely changes what the attacker sees.",
    "RL": "Random labels remove most of the signal.",
    "SalUn": "Closest to retraining among the unlearning methods.",
    "Retrained": "Never saw these images. About 1% is caught by chance, the same rate as false alarms.",
}


class AttackTab:
    explanation = (
        "The attacker looks at a model and guesses which images were used to train it. "
        "It is only allowed 1 false alarm per 100 images the model never saw, "
        "so every catch is a confident one (true-positive rate at 1% false-positive rate)."
    )

    def __init__(self, data_dir: str | Path = "demo_attack_data"):
        d = Path(data_dir)
        self._thr = {r["model"]: r for r in csv.DictReader((d / "demo_thresholds_seed1.csv").open())}
        missing = [m for m in ORDER if m not in self._thr]
        if missing:
            raise ValueError(f"thresholds missing for {missing}")
        self._picks = {}
        for r in csv.DictReader((d / "demo_pick_images_seed1.csv").open()):
            self._picks[int(r["image_id"])] = {
                m: {"score": float(r[f"{m}_score"]), "caught": r[f"{m}_caught"] == "1"} for m in ORDER
            }

    # ---- part 2: six cards -------------------------------------------------
    def cards(self) -> list[dict]:
        out = []
        for m in ORDER:
            t = self._thr[m]
            caught, n = int(t["caught_members"]), int(t["n_members"])
            out.append({
                "model": m,
                "caught": caught,
                "out_of": n,
                "percent": float(t["tpr_at_1pct_fpr_pct"]),
                "label": f"{float(t['tpr_at_1pct_fpr_pct']):.2f}% ({caught} of {n:,} deleted images)",
                "false_alarms": int(t["false_alarms"]),
                "note": CARD_NOTES[m],
            })
        return out

    # ---- part 3: pick a deleted image --------------------------------------
    def pickable_images(self) -> list[int]:
        """Deleted images the attack catches on the original model (PathMNIST train-split indices)."""
        return sorted(self._picks)

    def random_pick(self, rng: random.Random | None = None) -> int:
        return (rng or random).choice(self.pickable_images())

    def verdicts(self, image_id: int) -> list[dict]:
        """For one picked image: does each model still give it away?"""
        if image_id not in self._picks:
            raise KeyError(f"image {image_id} is not in the pick list (not caught on the original model)")
        rows = []
        for m in ORDER:
            v, thr = self._picks[image_id][m], float(self._thr[m]["threshold"])
            rows.append({
                "model": m,
                "caught": v["caught"],
                "verdict": "Gives it away" if v["caught"] else "Hides it",
                "score": v["score"],          # LiRA log-likelihood ratio; higher = looks more like a training image
                "threshold": thr,             # the model's 1%-false-alarm cut-off
                "margin": v["score"] - thr,   # >= 0 means caught
            })
        return rows

    def summary_line(self) -> str:
        """One sentence for under part 3, from the real counts."""
        n = len(self._picks)
        parts = [f"{m} {sum(self._picks[i][m]['caught'] for i in self._picks)}" for m in ORDER[1:]]
        return (f"Of the {n} deleted images the attack catches on the original model, "
                f"these are still caught after: " + ", ".join(parts) + ". "
                "A single image is noisy evidence; the percentages in the cards are what the report uses.")


if __name__ == "__main__":
    tab = AttackTab(sys.argv[1] if len(sys.argv) > 1 else "demo_attack_data")
    print(tab.explanation, "\n")
    for c in tab.cards():
        print(f"{c['model']:10s} {c['label']}")
    img = tab.pickable_images()[0]
    print(f"\npick list: {len(tab.pickable_images())} images; example image {img}:")
    for v in tab.verdicts(img):
        print(f"  {v['model']:10s} {v['verdict']:14s} score {v['score']:+.3f}  cut-off {v['threshold']:.3f}")
    print("\n" + tab.summary_line())
