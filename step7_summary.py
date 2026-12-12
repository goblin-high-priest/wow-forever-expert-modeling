'''
Summarizes the cross-class experiment for all 9 classes: a table + a figure.
Run: python3 step7_summary.py
'''
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CLASS_NAMES = {
    "mage_arcane": "Arcane Mage",
    "warrior_fury": "Fury Warrior",
    "warlock_affliction": "Affliction Warlock",
    "rogue_subtlety": "Subtlety Rogue",
    "hunter_marksmanship": "Marksmanship Hunter",
    "priest_shadow": "Shadow Priest",
    "shaman_enhancement": "Enhancement Shaman",
    "druid_balance": "Balance Druid",
    "paladin_retribution": "Retribution Paladin",
}

# One row per class
rows = []
for cls, class_name in CLASS_NAMES.items():
    result = json.load(open(os.path.join(HERE, "data", "generic", cls, "results.json")))
    models = result["models"]
    row = {
        "class": class_name,
        "samples": result["n_samples"],
        "fights": result["n_fights"],
        "players": result["n_players"],
        "K": result["K"]
    }
    for model in ("majority", "markov", "logreg", "lgbm"):
        for split in ("testA", "testB"):
            row[f"{model}_{split}_top1"] = models[model][split]["top1"]
        row[f"{model}_testA_top3"] = models[model]["testA"]["top3"]
        row[f"{model}_testA_mf1"] = models[model]["testA"]["macro_f1"]
    row["lgbm_testA_ci"] = models["lgbm"]["testA_ci"]["top1"]
    row["markov_testA_ci"] = models["markov"]["testA_ci"]["top1"]
    row["top_features"] = ", ".join(result["top_features"][:4])
    rows.append(row)

df = pd.DataFrame(rows).sort_values("lgbm_testA_top1", ascending=False)
os.makedirs(os.path.join(HERE, "results", "figures"), exist_ok=True)
df.to_csv(os.path.join(HERE, "results", "cross_class.csv"), index=False)

show = df[["class", "samples", "K", "majority_testA_top1", "markov_testA_top1", "logreg_testA_top1",
           "lgbm_testA_top1", "lgbm_testA_top3", "lgbm_testA_mf1", "lgbm_testB_top1"]]
print(show.round(3).to_string(index=False))

print("\nMost important features of each class:")
for _, row in df.iterrows():
    print(f"  {row['class']:<22} {row['top_features']}")

# Figure: Test A top-1 of each model, with the LightGBM CI and the Test B result
fig, ax = plt.subplots(figsize=(12, 4.8))
x = np.arange(len(df))
bars = [
    ("majority", "Majority", "#d9d9d9"),
    ("markov", "Markov", "#a6bddb"),
    ("logreg", "Logistic regression", "#3690c0"),
    ("lgbm", "LightGBM", "#034e7b"),
]
for i, (model, label, color) in enumerate(bars):
    values = df[f"{model}_testA_top1"].to_numpy()
    ax.bar(x + (i - 1.5) * 0.2, values, 0.2, label=label, color=color)

ci_low = np.array([ci[0] for ci in df["lgbm_testA_ci"]])
ci_high = np.array([ci[1] for ci in df["lgbm_testA_ci"]])
lgbm_top1 = df["lgbm_testA_top1"].to_numpy()
ax.errorbar(x + 0.3, lgbm_top1, yerr=[lgbm_top1 - ci_low, ci_high - lgbm_top1], fmt="none", ecolor="k", capsize=2, lw=1)
ax.scatter(x + 0.3, df["lgbm_testB_top1"], marker="D", color="#e6550d", zorder=5, s=18,
           label="LightGBM on unseen boss (Test B)")

ax.set_xticks(x)
ax.set_xticklabels(df["class"], rotation=25, ha="right", fontsize=9)
ax.set_ylabel("Top-1 accuracy (Test A: unseen players)")
ax.set_ylim(0, 1)
ax.grid(axis="y", alpha=.3)
ax.legend(fontsize=8, ncol=5, loc="upper right")
ax.set_title("Same generic pipeline, nine classes")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "results", "figures", "cross_class.png"), dpi=160)

print("\nSaved results/cross_class.csv and results/figures/cross_class.png")
