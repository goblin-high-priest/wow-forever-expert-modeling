'''
Step 5c: offline AWR (Advantage-Weighted Regression, Peng et al. 2019).
  1) Reward r = damage done in the 5 seconds after the decision (normalized per boss)
  2) Value function V(s): a LightGBM regressor that predicts r from the state
     (2-fold cross-fitting, so a sample is never scored by a model trained on it)
  3) Advantage A = r - V(s); sample weight w = exp(A / beta), clipped to [0, 20]
  4) Train the policy (a LightGBM classifier) with these weights
Run: python3 step5_awr.py --beta 1.0
'''
import argparse

import lightgbm as lgb
import numpy as np

from common import K, load, feature_cols, tabular, metrics, bootstrap_ci, save_preds, record

parser = argparse.ArgumentParser()
parser.add_argument("--beta", type=float, default=1.0)
args = parser.parse_args()

df = load()
cols = feature_cols(df)
train_df = df[df.split == "train"].copy()
val_df = df[df.split == "val"]
X_train = tabular(train_df, cols)

# Normalize the reward per boss (different bosses have very different damage numbers)
boss_median = train_df.groupby("encounter")["reward_5s"].transform("median").clip(lower=1)
reward = (train_df["reward_5s"] / boss_median).to_numpy()

# Value function: split the players into 2 folds and cross-fit
players = train_df["player"].unique()
rng = np.random.default_rng(1)
fold_of_player = dict(zip(players, rng.integers(0, 2, len(players))))
fold = train_df["player"].map(fold_of_player).to_numpy()

value = np.zeros(len(train_df))
value_params = dict(
    objective="regression", learning_rate=0.08, num_leaves=63, min_data_in_leaf=50,
    feature_fraction=0.8, verbose=-1, num_threads=4
)
for k in (0, 1):
    value_model = lgb.train(value_params, lgb.Dataset(X_train[fold != k], reward[fold != k]), num_boost_round=150)
    value[fold == k] = value_model.predict(X_train[fold == k])

# Advantage and sample weights
advantage = reward - value
advantage = advantage / advantage.std()
weights = np.clip(np.exp(advantage / args.beta), 0, 20)

# R^2 of the cross-fitted value function: 1 - SSE / total sum of squares
r2 = 1 - np.sum((reward - value) ** 2) / np.sum((reward - reward.mean()) ** 2)
print(f"Value function R^2 = {r2:.3f}")
print(f"Weights: mean = {weights.mean():.2f}, median = {np.median(weights):.2f}, max = {weights.max():.1f}")

# Train the weighted policy
name = f"lgbm_awr_b{args.beta}"
params = dict(
    objective="multiclass", num_class=K, learning_rate=0.08, num_leaves=63,
    min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    lambda_l2=1.0, verbose=-1, num_threads=4
)
train_set = lgb.Dataset(X_train, train_df["label"], weight=weights)
val_set = lgb.Dataset(tabular(val_df, cols), val_df["label"], reference=train_set)
model = lgb.train(
    params, train_set, num_boost_round=400, valid_sets=[val_set],
    callbacks=[lgb.early_stopping(25, verbose=False)]
)

# Evaluate
results = {}
for split in ("val", "testA", "testB"):
    split_df = df[df.split == split]
    y = split_df["label"].to_numpy()
    P = model.predict(tabular(split_df, cols), num_iteration=model.best_iteration)
    save_preds(name, split, P)

    results[split] = metrics(y, P)
    if split == "testA":
        results["testA_ci"] = bootstrap_ci(y, P, split_df["player"].to_numpy())

    for group in ("top", "mid"):
        in_group = (split_df.group == group).to_numpy()
        results[f"{split}_{group}"] = metrics(y[in_group], P[in_group])

record(name, results)

for split in ("testA", "testB"):
    print(
        f"{name}, {split}: "
        f"top1 = {results[split]['top1']:.3f}, "
        f"top3 = {results[split]['top3']:.3f}, "
        f"macro F1 = {results[split]['macro_f1']:.3f}, "
        f"top players top1 = {results[split + '_top']['top1']:.3f}, "
        f"mid players top1 = {results[split + '_mid']['top1']:.3f}"
    )
