'''
Shared helpers for steps 5-7: load the samples, split the data, build features,
and compute evaluation metrics.
'''
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "data", "processed", "samples.pkl")
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

LABELS = ["Arcane Missiles", "Arcane Blast", "Fire Blast", "Arcane Wrath", "Pyroblast",
          "Arcane Explosion", "Fireball", "Scorch", "Frostbolt", "Shoot", "Remove Curse", "OTHER"]
K = len(LABELS)
HELDOUT_BOSS = "Onyxia"  # Test B: a boss that is never used for training
META = ["fight_key", "encounter", "encounter_id", "player", "group", "rank", "dps", "ts", "label",
        "seq_labels", "seq_dt", "reward_5s", "split", "prev1", "prev2", "prev3"]


def load(seed=0):
    '''
    Loads the samples and assigns each row to a split.
    Onyxia -> testB; the other bosses are split by player 70/15/15 into train/val/testA.
    Input: seed is only used the first time, when the player split is created
    Output: a DataFrame with two extra columns, "split" and "dps_pct"
    '''
    df = pd.read_pickle(SAMPLES)
    split_path = os.path.join(RESULTS, "split_players.json")
    pool = df[df["encounter"] != HELDOUT_BOSS]

    if os.path.exists(split_path):
        split_players = json.load(open(split_path))
    else:
        players = np.array(sorted(pool["player"].unique()))
        rng = np.random.default_rng(seed)
        rng.shuffle(players)
        n = len(players)
        split_players = {
            "train": players[:int(.70 * n)].tolist(),
            "val": players[int(.70 * n):int(.85 * n)].tolist(),
            "testA": players[int(.85 * n):].tolist()
        }
        json.dump(split_players, open(split_path, "w"), ensure_ascii=False, indent=1)

    split_of_player = {player: split for split, players in split_players.items() for player in players}
    df["split"] = np.where(
        df["encounter"] == HELDOUT_BOSS, "testB",
        df["player"].map(split_of_player).fillna("unused")
    )

    # DPS percentile within each boss (0 = lowest, 1 = highest), used to learn more from top players
    df["dps_pct"] = df.groupby("encounter")["dps"].rank(pct=True)

    return df


def feature_cols(df):
    ''' Returns the names of the numeric feature columns '''
    cols = [c for c in df.columns if c not in META + ["dps_pct"]]
    return cols


def tabular(df, cols):
    '''
    Builds the feature matrix: numeric features + one-hot of the previous 3 spells.
    Missing values are filled with -1.
    '''
    X = df[cols].astype(float).fillna(-1).to_numpy()

    one_hots = []
    for prev in ("prev1", "prev2", "prev3"):
        prev_labels = df[prev].to_numpy()
        one_hot = np.zeros((len(df), K + 1))
        one_hot[np.arange(len(df)), np.where(prev_labels < 0, K, prev_labels)] = 1  # -1 (no spell) -> column K
        one_hots.append(one_hot)

    return np.hstack([X] + one_hots)


# Evaluation metrics

def metrics(y, P, num_classes=None):
    '''
    Computes the evaluation metrics
    Input: y is the true labels (n,), P is the predicted probabilities (n, num_classes).
    num_classes defaults to the 12 mage labels.
    Output: dict with top1, top3, macro_f1, log_loss, ece and n
    '''
    from sklearn.metrics import f1_score, log_loss

    if num_classes is None:
        num_classes = K
    class_ids = list(range(num_classes))

    P = np.clip(P, 1e-9, 1)
    P = P / P.sum(1, keepdims=True)
    ranked = np.argsort(-P, 1)

    top1 = (ranked[:, 0] == y).mean()
    top3 = (ranked[:, :3] == y[:, None]).any(1).mean()
    macro_f1 = f1_score(y, ranked[:, 0], average="macro", labels=class_ids, zero_division=0)
    loss = log_loss(y, P, labels=class_ids)

    # ECE with 10 confidence bins
    confidence = P.max(1)
    correct = ranked[:, 0] == y
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())

    return {"top1": top1, "top3": top3, "macro_f1": macro_f1, "log_loss": loss, "ece": ece, "n": len(y)}


def bootstrap_ci(y, P, groups, n_boot=200, seed=0, num_classes=None):
    '''
    95% confidence intervals by resampling players (top1 / top3 / macro_f1)
    Input: y is the true labels, P is the predicted probabilities, groups is the player of each sample
    Output: dict, e.g. {"top1": (low, high), ...}
    '''
    from sklearn.metrics import f1_score

    if num_classes is None:
        num_classes = K

    rng = np.random.default_rng(seed)
    group_series = pd.Series(groups)
    idx_of_group = group_series.groupby(group_series).indices
    group_keys = list(idx_of_group)

    ranked = np.argsort(-P, 1)
    correct1 = ranked[:, 0] == y
    correct3 = (ranked[:, :3] == y[:, None]).any(1)

    samples = {"top1": [], "top3": [], "macro_f1": []}
    for _ in range(n_boot):
        picked = rng.choice(len(group_keys), len(group_keys), replace=True)
        idx = np.concatenate([idx_of_group[group_keys[j]] for j in picked])
        samples["top1"].append(correct1[idx].mean())
        samples["top3"].append(correct3[idx].mean())
        samples["macro_f1"].append(f1_score(y[idx], ranked[idx, 0], average="macro",
                                            labels=list(range(num_classes)), zero_division=0))

    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in samples.items()}


def save_preds(name, split, P):
    ''' Saves the predicted probabilities to results/pred_<name>_<split>.npy '''
    np.save(os.path.join(RESULTS, f"pred_{name}_{split}.npy"), P.astype(np.float32))


def record(name, results):
    ''' Adds (or replaces) one model's results in results/metrics.json '''
    path = os.path.join(RESULTS, "metrics.json")
    all_results = json.load(open(path)) if os.path.exists(path) else {}
    all_results[name] = results
    json.dump(all_results, open(path, "w"), indent=1, default=float)
