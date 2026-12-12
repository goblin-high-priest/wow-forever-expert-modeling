'''
Step 5a: baseline models
  1) Majority class
  2) Markov (only looks at the previous one / two spells)
  3) Hand-written rules (a guide-style spell priority list)
  4) Logistic regression
LightGBM is in step5_lgbm.py.
Run: python3 step5_baselines.py
'''
from collections import Counter, defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import K, LABELS, load, feature_cols, tabular, metrics, bootstrap_ci, save_preds, record

df = load()
print(df["split"].value_counts().to_string())

train_df = df[df.split == "train"]
eval_sets = {split: df[df.split == split] for split in ("val", "testA", "testB")}
y_true = {split: split_df["label"].to_numpy() for split, split_df in eval_sets.items()}


def evaluate(name, predict):
    '''
    Evaluates one model on val / testA / testB, saves its predictions and records its metrics
    Input: name of the model, predict is a function that maps a DataFrame to probabilities (n, K)
    '''
    results = {}
    for split, split_df in eval_sets.items():
        P = predict(split_df)
        save_preds(name, split, P)
        results[split] = metrics(y_true[split], P)
        if split == "testA":
            results["testA_ci"] = bootstrap_ci(y_true[split], P, split_df["player"].to_numpy())

    record(name, results)

    for split in ("testA", "testB"):
        print(
            f"{name}, {split}: "
            f"top1 = {results[split]['top1']:.3f}, "
            f"top3 = {results[split]['top3']:.3f}, "
            f"macro F1 = {results[split]['macro_f1']:.3f}"
        )


# 1) Majority class
prior = np.bincount(train_df["label"], minlength=K) / len(train_df)


def majority(split_df):
    return np.tile(prior, (len(split_df), 1))


evaluate("majority", majority)


# 2) Markov: P(next | previous two). If there is not enough data, back off to
# P(next | previous one), and then to the prior
counts_prev2 = defaultdict(Counter)
counts_prev1 = defaultdict(Counter)
for prev1, prev2, label in zip(train_df.prev1, train_df.prev2, train_df.label):
    counts_prev2[(prev1, prev2)][label] += 1
    counts_prev1[prev1][label] += 1


def markov(split_df):
    P = np.zeros((len(split_df), K))

    for i, (prev1, prev2) in enumerate(zip(split_df.prev1, split_df.prev2)):
        counts = counts_prev2.get((prev1, prev2))
        if not counts or sum(counts.values()) < 20:
            counts = counts_prev1.get(prev1)
        if not counts:
            P[i] = prior
            continue

        smoothed = np.array([counts[k] for k in range(K)], float) + 0.5 * prior
        P[i] = smoothed / smoothed.sum()

    return P


evaluate("markov", markov)


# 3) Hand-written rules: a guide-style priority list gives the first few choices
label_index = {name: i for i, name in enumerate(LABELS)}


def rules(split_df):
    P = np.full((len(split_df), K), 1e-3)

    for i, row in enumerate(split_df.itertuples()):
        priority = []
        if row.n_targets_3s >= 3:
            priority.append("Arcane Explosion")
        if row.buff_missile_barrage:
            priority.append("Arcane Missiles")
        if row.buff_heating_up and row.since_fire_blast > 6:
            priority.append("Fire Blast")
        if row.ab_stacks >= 3:
            priority.append("Arcane Missiles")
        if not np.isnan(row.mana_pct) and row.mana_pct < 0.15:
            priority.append("Shoot")
        priority += ["Arcane Blast", "Arcane Wrath", "Arcane Missiles", "Fire Blast", "Pyroblast"]

        # Remove duplicates but keep the order
        unique_priority = []
        for spell in priority:
            if spell not in unique_priority:
                unique_priority.append(spell)

        # The 1st choice gets score 1, the 2nd gets 1/2, ...
        for rank, spell in enumerate(unique_priority):
            P[i, label_index[spell]] = 1.0 / (rank + 1)

    return P


evaluate("rules", rules)


# 4) Logistic regression
cols = feature_cols(df)
X_train = tabular(train_df, cols)
scaler = StandardScaler().fit(X_train)
logreg = LogisticRegression(max_iter=300, C=1.0)
logreg.fit(scaler.transform(X_train), train_df["label"])


def logreg_predict(split_df):
    P = np.zeros((len(split_df), K))
    P[:, logreg.classes_] = logreg.predict_proba(scaler.transform(tabular(split_df, cols)))
    return P


evaluate("logreg", logreg_predict)
print(f"Number of features = {X_train.shape[1]}")
