'''
Step 5b: LightGBM, plus a version that learns more from high-ranked players.
  --weight none : plain behavior cloning (every sample has the same weight)
  --weight rank : weight each sample by the player's DPS percentile on that boss
                  (return-weighted BC, inspired by AWR)
Run: python3 step5_lgbm.py --weight none
'''
import argparse
import os
import time

import lightgbm as lgb
import numpy as np

from common import K, LABELS, RESULTS, load, feature_cols, tabular, metrics, bootstrap_ci, save_preds, record

parser = argparse.ArgumentParser()
parser.add_argument("--weight", default="none", choices=["none", "rank"])
parser.add_argument("--beta", type=float, default=0.25)
args = parser.parse_args()

df = load()
cols = feature_cols(df)
train_df = df[df.split == "train"]
val_df = df[df.split == "val"]
X_train = tabular(train_df, cols)
X_val = tabular(val_df, cols)

# Sample weights
weights = None
name = "lgbm"
if args.weight == "rank":
    # weight = exp((DPS percentile - 1) / beta): the higher the rank, the larger the weight (max 1.0)
    weights = np.exp((train_df["dps_pct"].to_numpy() - 1.0) / args.beta)
    name = f"lgbm_rankw_b{args.beta}"

params = dict(
    objective="multiclass", num_class=K, learning_rate=0.08, num_leaves=63,
    min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    lambda_l2=1.0, verbose=-1, num_threads=4
)

# Train with early stopping on the validation set
start_time = time.time()
train_set = lgb.Dataset(X_train, train_df["label"], weight=weights)
val_set = lgb.Dataset(X_val, val_df["label"], reference=train_set)
model = lgb.train(
    params, train_set, num_boost_round=400, valid_sets=[val_set],
    callbacks=[lgb.early_stopping(25, verbose=False)]
)
print(f"Training done: best iteration = {model.best_iteration}, time = {time.time() - start_time:.0f}s")
model.save_model(os.path.join(RESULTS, f"{name}.txt"))

# Evaluate on val / testA / testB, and separately on top / mid players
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
        if in_group.sum() > 0:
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

# Feature importance (total gain)
feature_names = cols + [f"prev{k}_{LABELS[i] if i < K else 'none'}" for k in (1, 2, 3) for i in range(K + 1)]
importance = model.feature_importance("gain")
top_idx = np.argsort(-importance)[:20]

with open(os.path.join(RESULTS, f"{name}_importance.txt"), "w") as f:
    for i in top_idx:
        f.write(f"{feature_names[i]}\t{importance[i]:.0f}\n")

print("Top 12 features:", [feature_names[i] for i in top_idx[:12]])
