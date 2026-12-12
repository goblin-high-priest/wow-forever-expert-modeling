'''
Step 6a: change the key design choices (on the validation set)
  A. Feature-group ablation: LightGBM with one group of features removed
  B. Hyperparameters: num_leaves x learning_rate
Run: python3 step6_ablation.py
'''
import json
import os
import time

import lightgbm as lgb

from common import K, RESULTS, load, feature_cols, tabular, metrics

df = load()
cols = feature_cols(df)
train_df = df[df.split == "train"]
val_df = df[df.split == "val"]

feature_groups = {
    "buff/proc state": [c for c in cols if c.startswith("buff_") or c.startswith("ab_")],
    "time since each spell": [c for c in cols if c.startswith("since_")],
    "fight context (mana, boss HP, targets, movement, enemy casts)": [
        "mana_pct", "mana_k", "boss_hp_pct", "n_targets_3s", "enemy_casts_3s", "move_speed", "moving",
        "t_since_pull"
    ],
}
base_params = dict(
    objective="multiclass", num_class=K, learning_rate=0.08, num_leaves=63, min_data_in_leaf=40,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=4
)


def train_and_evaluate(use_cols, use_prev=True, **overrides):
    '''
    Trains LightGBM on the given features and evaluates it on the validation set
    Input: use_cols are the numeric features, use_prev says whether to add the one-hot
    previous spells, overrides replace values in base_params
    Output: (validation metrics, best iteration)
    '''
    params = dict(base_params, **overrides)
    X_train = tabular(train_df, use_cols)
    X_val = tabular(val_df, use_cols)
    if not use_prev:
        X_train = X_train[:, :len(use_cols)]
        X_val = X_val[:, :len(use_cols)]

    train_set = lgb.Dataset(X_train, train_df.label)
    val_set = lgb.Dataset(X_val, val_df.label, reference=train_set)
    model = lgb.train(
        params, train_set, 600, valid_sets=[val_set],
        callbacks=[lgb.early_stopping(25, verbose=False)]
    )

    P_val = model.predict(X_val, num_iteration=model.best_iteration)
    return metrics(val_df.label.to_numpy(), P_val), model.best_iteration


out = {"ablation": {}, "hparams": {}}
start_time = time.time()

# A. Feature-group ablation
result, _ = train_and_evaluate(cols)
out["ablation"]["all features"] = result
print(f"All features: validation top1 = {result['top1']:.3f}", flush=True)

for group_name, group_cols in feature_groups.items():
    result, _ = train_and_evaluate([c for c in cols if c not in group_cols])
    out["ablation"][f"- {group_name}"] = result
    print(f"Without {group_name}: validation top1 = {result['top1']:.3f}", flush=True)

result, _ = train_and_evaluate(cols, use_prev=False)
out["ablation"]["- previous 3 spells (one-hot)"] = result
print(f"Without previous spells: validation top1 = {result['top1']:.3f}", flush=True)

# B. Hyperparameters
for num_leaves in (15, 63, 255):
    for lr in (0.03, 0.08):
        result, iters = train_and_evaluate(cols, num_leaves=num_leaves, learning_rate=lr)
        out["hparams"][f"leaves={num_leaves}, lr={lr}"] = dict(result, iters=iters)
        print(
            f"leaves = {num_leaves}, lr = {lr}: validation top1 = {result['top1']:.3f} "
            f"({iters} iterations, {time.time() - start_time:.0f}s)",
            flush=True
        )

json.dump(out, open(os.path.join(RESULTS, "ablation.json"), "w"), indent=1, default=float)
