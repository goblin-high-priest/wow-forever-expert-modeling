'''
Step 6b: significance tests, accuracy by situation, confusion matrix, readable rules, figures.
Run: python3 step6_analysis.py
'''
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier, export_text

from common import K, LABELS, RESULTS, load, feature_cols, tabular

df = load()
FIG_DIR = os.path.join(RESULTS, "figures")
MODELS = [
    ("majority", "Majority"),
    ("rules", "Hand-written rules"),
    ("markov", "Markov (prev 2)"),
    ("logreg", "Logistic regression"),
    ("nn_mlp", "MLP (no sequence)"),
    ("nn_gru", "GRU (+ last 20 actions)"),
    ("lgbm", "LightGBM"),
    ("lgbm_rankw_b0.25", "LightGBM, rank-weighted"),
    ("lgbm_awr_b1.0", "LightGBM + AWR"),
]
TEST_SPLITS = ("testA", "testB")

all_metrics = json.load(open(os.path.join(RESULTS, "metrics.json")))
preds = {
    split: {key: np.load(os.path.join(RESULTS, f"pred_{key}_{split}.npy")) for key, _ in MODELS}
    for split in TEST_SPLITS
}
y_true = {split: df[df.split == split]["label"].to_numpy() for split in TEST_SPLITS}
test_dfs = {split: df[df.split == split].reset_index(drop=True) for split in TEST_SPLITS}
report = {}


# 1. Significance: exact McNemar test + paired bootstrap over players

def mcnemar(P_a, P_b, y):
    '''
    Exact McNemar test on top-1 correctness
    Output: (# only a correct, # only b correct, p-value)
    '''
    correct_a = P_a.argmax(1) == y
    correct_b = P_b.argmax(1) == y
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    p_value = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p_value


def paired_bootstrap(P_a, P_b, y, players, n_boot=500):
    '''
    Difference in top-1 accuracy (a - b) with a 95% CI from resampling players
    Output: (mean difference, CI low, CI high)
    '''
    rng = np.random.default_rng(0)
    diff = (P_a.argmax(1) == y).astype(float) - (P_b.argmax(1) == y).astype(float)
    idx_of_player = pd.Series(players).groupby(players).indices
    player_keys = list(idx_of_player)

    boot_means = []
    for _ in range(n_boot):
        picked = rng.choice(len(player_keys), len(player_keys))
        idx = np.concatenate([idx_of_player[player_keys[j]] for j in picked])
        boot_means.append(diff[idx].mean())

    return float(np.mean(diff)), float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


significance = {}
for split in TEST_SPLITS:
    for key, _ in MODELS:
        if key == "lgbm":
            continue
        only_lgbm, only_other, p_value = mcnemar(preds[split]["lgbm"], preds[split][key], y_true[split])
        diff, ci_low, ci_high = paired_bootstrap(
            preds[split]["lgbm"], preds[split][key], y_true[split], test_dfs[split]["player"].to_numpy()
        )
        significance[f"{split}: lgbm vs {key}"] = dict(
            lgbm_only_correct=only_lgbm, other_only_correct=only_other, p=p_value,
            diff=diff, ci=(ci_low, ci_high)
        )

    print(f"\n[{split}] Top-1 difference between LightGBM and each model (player bootstrap 95% CI, McNemar p)")
    for key, model_name in MODELS:
        if key != "lgbm":
            result = significance[f"{split}: lgbm vs {key}"]
            print(
                f"  vs {model_name:<26} "
                f"diff = {100 * result['diff']:+5.1f} points, "
                f"CI = [{100 * result['ci'][0]:+.1f}, {100 * result['ci'][1]:+.1f}], "
                f"p = {result['p']:.1e}"
            )
report["significance"] = significance


# 2. Top-1 accuracy by situation (Test A)
test_a = test_dfs["testA"]
situations = {
    "All decisions": np.ones(len(test_a), bool),
    "Heating Up active": test_a.buff_heating_up.to_numpy() > 0,
    "Missile Barrage active": test_a.buff_missile_barrage.to_numpy() > 0,
    "Clearcasting active": test_a.buff_clearcasting.to_numpy() > 0,
    "Arcane Power active": test_a.buff_arcane_power.to_numpy() > 0,
    "Arcane Blast stacks >= 3": test_a.ab_stacks.to_numpy() >= 3,
    "AoE (>= 3 targets)": test_a.n_targets_3s.to_numpy() >= 3,
    "Moving": test_a.moving.to_numpy() > 0,
    "Boss HP < 20%": test_a.boss_hp_pct.fillna(1).to_numpy() < 0.2,
    "Low mana (< 20%)": test_a.mana_pct.fillna(1).to_numpy() < 0.2,
}
situation_models = [("rules", "Rules"), ("markov", "Markov"), ("logreg", "LogReg"), ("nn_gru", "GRU"), ("lgbm", "LightGBM")]

situation_table = {}
print("\nTop-1 accuracy by situation (Test A)")
print(f"  {'Situation':<26}{'n':>7}" + "".join(f"{model_name:>10}" for _, model_name in situation_models))
for situation, mask in situations.items():
    row = {"n": int(mask.sum())}
    for key, model_name in situation_models:
        if mask.any():
            row[model_name] = float((preds["testA"][key][mask].argmax(1) == y_true["testA"][mask]).mean())
        else:
            row[model_name] = np.nan
    situation_table[situation] = row
    print(f"  {situation:<26}{row['n']:>7}" + "".join(f"{row[model_name]:>10.3f}" for _, model_name in situation_models))
report["situations"] = situation_table


# 3. Figure: model comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
titles = ("Test A: unseen players", "Test B: unseen boss (Onyxia)")
for ax, split, title in zip(axes, TEST_SPLITS, titles):
    model_names = [model_name for _, model_name in MODELS]
    top1 = [all_metrics[key][split]["top1"] for key, _ in MODELS]
    top3 = [all_metrics[key][split]["top3"] for key, _ in MODELS]
    x = np.arange(len(model_names))
    ax.bar(x - 0.2, top1, 0.4, label="Top-1", color="#3b6fb6")
    ax.bar(x + 0.2, top3, 0.4, label="Top-3", color="#9cc3e6")

    # Error bars from the player bootstrap (only computed for Test A)
    if split == "testA":
        err = np.array([
            [all_metrics[key][split]["top1"] - all_metrics[key]["testA_ci"]["top1"][0],
             all_metrics[key]["testA_ci"]["top1"][1] - all_metrics[key][split]["top1"]]
            for key, _ in MODELS
        ]).T
        ax.errorbar(x - 0.2, top1, yerr=err, fmt="none", ecolor="k", capsize=2, lw=1)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(axis="y", alpha=.3)
    for i, value in enumerate(top1):
        ax.text(i - 0.2, value + 0.01, f"{value:.2f}", ha="center", fontsize=7)

axes[0].set_ylabel("Accuracy")
axes[0].legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "model_comparison.png"), dpi=160)
plt.close()


# 4. Figure: accuracy by situation
fig, ax = plt.subplots(figsize=(11, 4.5))
situation_names = list(situations)
x = np.arange(len(situation_names))
for i, (key, model_name) in enumerate(situation_models):
    ax.bar(x + (i - 2) * 0.16, [situation_table[s][model_name] for s in situation_names], 0.16, label=model_name)
ax.set_xticks(x)
ax.set_xticklabels([f"{s}\n(n={situation_table[s]['n']})" for s in situation_names], rotation=30, ha="right", fontsize=8)
ax.set_ylabel("Top-1 accuracy")
ax.set_ylim(0, 1)
ax.legend(fontsize=8, ncol=5)
ax.grid(axis="y", alpha=.3)
ax.set_title("Top-1 accuracy by combat situation (Test A)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "situations.png"), dpi=160)
plt.close()


# 5. Figure: confusion matrix (LightGBM, Test A, normalized by the true label)
cm = confusion_matrix(y_true["testA"], preds["testA"]["lgbm"].argmax(1), labels=list(range(K)), normalize="true")
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(K))
ax.set_yticks(range(K))
ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(LABELS, fontsize=8)
for i in range(K):
    for j in range(K):
        if cm[i, j] >= 0.05:
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if cm[i, j] > 0.5 else "black")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual (expert choice)")
ax.set_title("LightGBM confusion matrix (Test A, row-normalized)")
plt.colorbar(im, fraction=0.046)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "confusion_lgbm.png"), dpi=160)
plt.close()
report["per_class_recall_lgbm"] = {LABELS[i]: float(cm[i, i]) for i in range(K)}


# 6. Figure: feature importance
importance = [line.rstrip("\n").split("\t") for line in open(os.path.join(RESULTS, "lgbm_importance.txt"))][:15]
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh([feat for feat, _ in importance][::-1], [float(gain) for _, gain in importance][::-1], color="#3b6fb6")
ax.set_xlabel("Total gain")
ax.set_title("LightGBM feature importance (top 15)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=160)
plt.close()


# 7. Figure: top vs mid players
fig, ax = plt.subplots(figsize=(7, 4))
compare_models = [("lgbm", "LightGBM"), ("lgbm_rankw_b0.25", "Rank-weighted"), ("lgbm_awr_b1.0", "AWR"), ("nn_gru", "GRU")]
x = np.arange(len(compare_models))
for i, (group, color) in enumerate((("top", "#c0504d"), ("mid", "#8db3e2"))):
    values = [all_metrics[key][f"testA_{group}"]["top1"] for key, _ in compare_models]
    ax.bar(x + (i - .5) * .35, values, .35, label=f"{group} players", color=color)
ax.set_xticks(x)
ax.set_xticklabels([model_name for _, model_name in compare_models])
ax.set_ylim(.5, .8)
ax.set_ylabel("Top-1 accuracy")
ax.set_title("Predictability of top- vs mid-ranked players (Test A)")
ax.legend()
ax.grid(axis="y", alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "top_vs_mid.png"), dpi=160)
plt.close()


# 8. Readable rules: approximate LightGBM with a depth-4 decision tree
cols = feature_cols(df)
train_df = df[df.split == "train"]
readable = ["buff_heating_up", "buff_heating_up_stacks", "buff_missile_barrage", "buff_clearcasting",
            "buff_arcane_power", "buff_presence_of_mind", "ab_stacks", "n_targets_3s", "mana_pct", "moving",
            "since_fire_blast", "since_pyroblast", "since_arcane_explosion", "since_arcane_blast", "prev1"]

# The tree learns to copy LightGBM's choices on the training set
booster = lgb.Booster(model_file=os.path.join(RESULTS, "lgbm.txt"))
teacher_labels = booster.predict(tabular(train_df, cols)).argmax(1)
X_readable = train_df[readable].fillna(-1).to_numpy()
tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=200, random_state=0).fit(X_readable, teacher_labels)

tree_pred = tree.predict(test_a[readable].fillna(-1).to_numpy())
tree_acc = float((tree_pred == y_true["testA"]).mean())
rules_text = export_text(tree, feature_names=readable, class_names=[LABELS[c] for c in tree.classes_])
open(os.path.join(RESULTS, "distilled_rules.txt"), "w").write(rules_text)
report["distilled_tree_testA_top1"] = tree_acc

print(f"\nDepth-4 decision tree (copying LightGBM), Test A top1 = {tree_acc:.3f}")
print(rules_text[:2500])


# 9. A closer look at Missile Barrage (Test A)
label_index = {name: i for i, name in enumerate(LABELS)}
missiles = label_index["Arcane Missiles"]
barrage = situations["Missile Barrage active"]
y_barrage = y_true["testA"][barrage]
rules_barrage = preds["testA"]["rules"][barrage].argmax(1)
rules_hits = rules_barrage == y_barrage
report["missile_barrage"] = {
    "n": int(barrage.sum()),
    "expert_chose_arcane_missiles": int((y_barrage == missiles).sum()),
    "rules_predicted_arcane_missiles": int((rules_barrage == missiles).sum()),
    "rules_correct": int(rules_hits.sum()),
    "rules_correct_by_label": {LABELS[k]: int((rules_hits & (y_barrage == k)).sum()) for k in np.unique(y_barrage[rules_hits])},
    "expert_choices": {LABELS[k]: int((y_barrage == k).sum()) for k in np.unique(y_barrage)},
}
print("\nMissile Barrage active (Test A):", report["missile_barrage"])


# 10. Top vs mid players for every model (Test A)
is_top = (test_a["group"] == "top").to_numpy()
top_vs_mid = {}
for key, model_name in MODELS:
    correct = preds["testA"][key].argmax(1) == y_true["testA"]
    top_vs_mid[model_name] = {"top": float(correct[is_top].mean()), "mid": float(correct[~is_top].mean())}
report["top_vs_mid_all_models"] = top_vs_mid
print("\nTop vs mid players (Test A top1):")
for model_name, values in top_vs_mid.items():
    print(f"  {model_name:<26} top = {values['top']:.3f}, mid = {values['mid']:.3f}")


# 11. Robustness: remove test samples that overlap with the training data in some way
#   Test A: other players' data from the same raid fight (same report + fight ID) is in train
#   Test B: the player also appears in train (on other bosses)
train_raid_fights = set(train_df["raid_id"])
train_players = set(train_df["player"])
overlap = {
    "testA": test_dfs["testA"]["raid_id"].isin(train_raid_fights).to_numpy(),
    "testB": test_dfs["testB"]["player"].isin(train_players).to_numpy(),
}
robustness = {}
for split in TEST_SPLITS:
    keep = ~overlap[split]
    correct = preds[split]["lgbm"].argmax(1) == y_true[split]
    removed_fights = test_dfs[split]["fight_key"][overlap[split]]
    robustness[split] = {
        "removed_samples": int(overlap[split].sum()),
        "removed_fights": int(removed_fights.nunique()),
        "removed_players": int(test_dfs[split]["player"][overlap[split]].nunique()),
        "lgbm_top1_all": float(correct.mean()),
        "lgbm_top1_without_overlap": float(correct[keep].mean()),
    }
report["robustness"] = robustness
print("\nRobustness (LightGBM top1 without overlapping samples):", robustness)

json.dump(report, open(os.path.join(RESULTS, "analysis.json"), "w"), indent=1, default=float)
print("\nFigures saved to results/figures/")
