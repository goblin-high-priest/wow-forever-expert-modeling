'''
Step 7: cross-class experiment -- a generic pipeline (no hand-written rules for any class)
for data processing + modeling.

0) split: before anything is learned from the data, split the fights. Onyxia is the unseen
   boss (Test B); the other 5 bosses are split by player 70/15/15 into train/val/testA
1) discover: find the spell structure of each class automatically, from the training fights only
   - Triggered "casts": appear within 50ms of another cast of the player > 60% of the time
   - Channeled spells: two casts of the same spell <= 900ms apart > 50% of the time
     (only the first tick of a channel counts as a decision)
   - Off the global cooldown: < 900ms from the previous/next decision > 35% of the time
     (not used as labels, only as "time since last use" features)
   - Labels: the 11 most common GCD spells, the rest is OTHER;
     key buffs/debuffs: the 15 / 6 most common
2) build: replay the events with this structure and reconstruct the state -> samples
   (the same kinds of features as the hand-written mage version)
3) train: with the split from step 0, train majority / Markov / logistic regression / LightGBM

Run: python3 step7_generic.py --cls warrior_fury --stage split|discover|build|train|all
     (the mage uses --cls mage_arcane, with only the same 6 bosses, so the comparison is fair)
'''
import argparse
import glob
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict, deque
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ABILITIES = json.load(open(os.path.join(HERE, "data", "abilities.json")))
SMALL_BOSSES = {"251084", "3337", "3338", "3344", "3491", "3345"}
HELDOUT_BOSS = "Onyxia"
CAP = 120.0  # max value (seconds) for the "time since" features
N_LABELS = 11
N_BUFFS = 15
N_DEBUFFS = 6
N_OFFGCD = 8
# Auto attacks (hunter Auto Shot, melee swings) are not decisions the player makes each time
AUTO_ATTACKS = {"Auto Shot", "Auto Attack", "Melee", "Shoot Bow", "Shoot Gun", "Shoot Crossbow"}


def ability_name(ability_id):
    ''' Maps an ability ID to its name (falls back to the ID itself) '''
    return ABILITIES.get(str(ability_id), {}).get("name", str(ability_id))


def raw_files(cls):
    ''' Returns the raw fight files of a class (the mage only uses the 6 SMALL_BOSSES) '''
    raw_dir = os.path.join(HERE, "data", "raw" if cls == "mage_arcane" else f"raw_{cls}")
    files = []
    for boss_dir in sorted(glob.glob(os.path.join(raw_dir, "*"))):
        if cls == "mage_arcane" and os.path.basename(boss_dir) not in SMALL_BOSSES:
            continue
        files += sorted(glob.glob(os.path.join(boss_dir, "*.json")))
    return files


def out_dir(cls):
    path = os.path.join(HERE, "data", "generic", cls)
    os.makedirs(os.path.join(path, "fights"), exist_ok=True)
    return path


def readable(path):
    ''' False if the file can't be read (e.g. an iCloud file that is only in the cloud) '''
    try:
        with open(path, "rb") as f:
            f.read(16)
        return True
    except OSError:
        return False


def find_decisions(casts, skip, has_begincast, channel):
    '''
    Finds the decision events of one fight
    Input: casts sorted by time, skip(name) says which spells are not decisions,
    has_begincast / channel are the cast-time and channeled spells
    Output: list of (timestamp, spell name)
    '''
    decisions = []
    last_channel_tick = {}
    for e in casts:
        name = ability_name(e["abilityGameID"])
        if skip(name):
            continue

        if name in has_begincast:
            # Cast-time spell: the decision is when the cast starts
            if e["type"] == "begincast":
                decisions.append((e["timestamp"], name))
        elif e["type"] == "cast":
            if name in channel:
                # Channeled spell: skip the later ticks of the same channel
                prev = last_channel_tick.get(name, -1e9)
                last_channel_tick[name] = e["timestamp"]
                if e["timestamp"] - prev <= 900:
                    continue
            decisions.append((e["timestamp"], name))

    return decisions


# 0. split

def split_fights(cls, seed=0):
    '''
    Splits the fights of a class before anything else is learned from them.
    Onyxia -> testB; the other bosses are split by player 70/15/15 into train/val/testA.
    Output: dict {fight file name: split}, also saved to data/generic/<cls>/split.json
    '''
    path = os.path.join(out_dir(cls), "split.json")
    if os.path.exists(path):
        return json.load(open(path))

    fight_info = {}  # fight file name -> (boss, player)
    for f in raw_files(cls):
        if readable(f):
            meta = json.load(open(f))["meta"]
            fight_info[os.path.basename(f)] = (meta["encounter"], meta["player"])

    players = np.array(sorted({player for boss, player in fight_info.values() if boss != HELDOUT_BOSS}))
    np.random.default_rng(seed).shuffle(players)
    n = len(players)
    split_of_player = {}
    for i, player in enumerate(players):
        if i < .7 * n:
            split_of_player[player] = "train"
        elif i < .85 * n:
            split_of_player[player] = "val"
        else:
            split_of_player[player] = "testA"

    split = {}
    for name, (boss, player) in fight_info.items():
        split[name] = "testB" if boss == HELDOUT_BOSS else split_of_player[player]
    json.dump(split, open(path, "w"), indent=1, ensure_ascii=False)
    return split


# 1. discover

def discover(cls):
    '''
    Finds the spell structure of a class from its training fights only
    (no validation / test fight is used, so the labels and features do not leak test data)
    Output: the config dict, also saved to data/generic/<cls>/config.json
    '''
    split = split_fights(cls)
    files = [f for f in raw_files(cls) if readable(f) and split.get(os.path.basename(f)) == "train"]

    n_cast = Counter()        # number of "cast" events per spell
    n_begincast = Counter()   # number of "begincast" events per spell
    n_coincident = Counter()  # casts with another spell's cast within 50ms
    n_same_close = Counter()  # casts <= 900ms after the previous cast of the same spell
    n_same_total = Counter()  # casts that have a previous cast of the same spell
    buff_counts = Counter()
    debuff_counts = Counter()
    resource_types = Counter()
    all_casts = []

    for f in files:
        fight = json.load(open(f))
        casts = sorted(fight["casts"], key=lambda e: e["timestamp"])
        cast_ts = np.array([e["timestamp"] for e in casts])
        last_same = {}

        for i, e in enumerate(casts):
            name = ability_name(e["abilityGameID"])
            if e["type"] == "begincast":
                n_begincast[name] += 1
                continue
            if e["type"] != "cast":
                continue
            n_cast[name] += 1

            low = np.searchsorted(cast_ts, e["timestamp"] - 50)
            high = np.searchsorted(cast_ts, e["timestamp"] + 51)
            if any(ability_name(casts[j]["abilityGameID"]) != name for j in range(low, high) if j != i):
                n_coincident[name] += 1

            if name in last_same:
                n_same_total[name] += 1
                if e["timestamp"] - last_same[name] <= 900:
                    n_same_close[name] += 1
            last_same[name] = e["timestamp"]

            for resource in e.get("classResources") or []:
                resource_types[resource.get("type")] += 1

        all_casts.append(casts)

        for e in fight["buffs"]:
            if e["type"] in ("applybuff", "applybuffstack"):
                buff_counts[ability_name(e["abilityGameID"])] += 1
        for e in fight["debuffs"]:
            if e["type"] in ("applydebuff", "applydebuffstack", "refreshdebuff"):
                debuff_counts[ability_name(e["abilityGameID"])] += 1

    names = set(n_cast) | set(n_begincast)
    triggered = {n for n in names
                 if n_cast[n] >= 20 and n_begincast[n] == 0 and n_coincident[n] / n_cast[n] > 0.6}
    triggered = triggered | (names & AUTO_ATTACKS)
    channel = {n for n in names
               if n_same_total[n] >= 20 and n_begincast[n] == 0 and n_same_close[n] / n_same_total[n] > 0.5}
    has_begincast = {n for n in names if n_begincast[n] > 0.3 * max(n_cast[n], 1)}

    # Two rounds to find the spells that are off the global cooldown
    offgcd = set()
    for _ in range(2):
        n_fast = Counter()
        n_total = Counter()
        for casts in all_casts:
            decisions = find_decisions(casts, lambda n: n in triggered or n in offgcd, has_begincast, channel)
            instants = [(e["timestamp"], ability_name(e["abilityGameID"])) for e in casts
                        if e["type"] == "cast" and ability_name(e["abilityGameID"]) not in triggered
                        and ability_name(e["abilityGameID"]) not in has_begincast]
            decision_ts = np.array([t for t, _ in decisions])

            for t, name in instants:
                # Off-GCD spell: the previous or the next decision is < 0.9s away
                # (two GCD spells are at least ~1s apart)
                k = np.searchsorted(decision_ts, t) - 1
                while k >= 0 and decision_ts[k] == t:
                    k -= 1
                j = np.searchsorted(decision_ts, t, side="right")

                gaps = []
                if k >= 0:
                    gaps.append(t - decision_ts[k])
                if j < len(decision_ts):
                    gaps.append(decision_ts[j] - t)
                if gaps:
                    n_total[name] += 1
                    if min(gaps) < 900:
                        n_fast[name] += 1

        offgcd = {n for n in n_total if n_total[n] >= 20 and n_fast[n] / n_total[n] > 0.35 and n not in channel}

    # Labels = the most common decisions
    label_counts = Counter()
    for casts in all_casts:
        decisions = find_decisions(casts, lambda n: n in triggered or n in offgcd, has_begincast, channel)
        label_counts.update(name for _, name in decisions)
    total = sum(label_counts.values())

    labels = [n for n, c in label_counts.most_common(N_LABELS) if c / total >= 0.005]
    gcd_all = [n for n, c in label_counts.items() if c >= 5]
    # Sort the names first so that ties are broken the same way every run
    offgcd_features = [n for n, _ in Counter({n: n_cast[n] for n in sorted(offgcd | triggered)}).most_common(N_OFFGCD)]

    config = {
        "cls": cls,
        "labels": labels + ["OTHER"],
        "gcd_all": gcd_all,
        "triggered": sorted(triggered),
        "channel": sorted(channel),
        "has_begin": sorted(has_begincast),
        "offgcd": sorted(offgcd),
        "offgcd_feat": offgcd_features,
        "buffs": [n for n, _ in buff_counts.most_common(N_BUFFS)],
        "debuffs": [n for n, _ in debuff_counts.most_common(N_DEBUFFS)],
        "resource_types": dict(resource_types.most_common(3)),
        "n_files": len(files),
        "label_share": {n: round(c / total, 3) for n, c in label_counts.most_common(15)}
    }
    json.dump(config, open(os.path.join(out_dir(cls), "config.json"), "w"), indent=1, ensure_ascii=False)
    return config


# 2. build

CONFIG = None  # set in each worker process by init_worker


def slug(text):
    ''' "Heating Up" -> "heating_up" '''
    return "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")


def movement_speed(positions):
    '''
    Speed (yards per second) between the latest position and the latest one that is at least
    0.5s older (only if it is at most 3s older). Positions are in 1/100 yards.
    '''
    speed = 0.0
    if len(positions) >= 2:
        t_a, x_a, y_a = positions[-1]
        for t_b, x_b, y_b in reversed(list(positions)[:-1]):
            if t_a - t_b >= 500:
                if t_a - t_b <= 3000:
                    speed = math.hypot(x_a - x_b, y_a - y_b) / 100 / ((t_a - t_b) / 1000)
                break
    return speed


def process_fight(path):
    '''
    Replays one fight with the discovered structure and builds one sample per decision
    Output: a DataFrame of samples, or None if there are < 10 decisions
    '''
    config = CONFIG
    fight = json.load(open(path))
    meta = fight["meta"]
    labels = config["labels"]
    label_id = {name: i for i, name in enumerate(labels)}
    triggered = set(config["triggered"])
    offgcd = set(config["offgcd"])
    gcd_all = set(config["gcd_all"])

    casts = sorted(fight["casts"], key=lambda e: e["timestamp"])
    decisions = find_decisions(
        casts,
        lambda n: n in triggered or n in offgcd or n not in gcd_all,
        set(config["has_begin"]),
        set(config["channel"])
    )
    if len(decisions) < 10:
        return None

    # Merge everything into one timeline
    # (at the same timestamp, the decision snapshot (order 0) comes before the state updates (order 1))
    timeline = [(e["timestamp"], 1, "cast", e) for e in casts]
    timeline += [(e["timestamp"], 1, "buff", e) for e in fight["buffs"]]
    timeline += [(e["timestamp"], 1, "debuff", e) for e in fight["debuffs"]]
    timeline += [(e["timestamp"], 1, "dmg", e) for e in fight["damage"]]
    timeline += [(e["timestamp"], 1, "enemy", e) for e in fight["enemy_casts"]]
    timeline += [(t, 0, "dec", name) for t, name in decisions]
    timeline.sort(key=lambda item: (item[0], item[1]))

    key_buffs = set(config["buffs"])
    key_debuffs = set(config["debuffs"])
    buffs = {}                     # buff name -> [start time, stacks]
    debuffs = defaultdict(dict)    # debuff name -> {target ID: time applied}
    last_cast = {}
    resource = [None, None, None]  # [amount, max, amount of the second resource]
    positions = deque(maxlen=12)
    targets = deque()              # (time, target ID) of recent hits
    enemy_cast_times = deque()
    boss_max_hp = 0
    boss_hp_pct = None
    history = []                   # (time, label ID) of past decisions
    rows = []
    feature_spells = labels[:-1] + config["offgcd_feat"]

    for ts, _, kind, e in timeline:
        if kind == "dec":
            # Only keep the last 3 seconds of targets and enemy casts
            while targets and ts - targets[0][0] > 3000:
                targets.popleft()
            while enemy_cast_times and ts - enemy_cast_times[0] > 3000:
                enemy_cast_times.popleft()

            row = {
                "fight_key": os.path.basename(path)[:-5],
                "encounter": meta["encounter"],
                "player": meta["player"],
                "group": meta["group"],
                "dps": meta["dps"],
                "label": label_id.get(e, label_id["OTHER"]),
                "t_since_pull": (ts - meta["fight_start"]) / 1000,
                "res_pct": resource[0] / resource[1] if resource[1] else np.nan,
                "res_amt": resource[0] if resource[0] is not None else np.nan,
                "res2_amt": resource[2] if resource[2] is not None else np.nan
            }
            row["move_speed"] = movement_speed(positions)
            row["n_targets_3s"] = len({target for _, target in targets})
            row["boss_hp_pct"] = boss_hp_pct if boss_hp_pct is not None else np.nan
            row["enemy_casts_3s"] = len(enemy_cast_times)

            for buff in config["buffs"]:
                active = buff in buffs
                row[f"buff_{slug(buff)}"] = float(active)
                row[f"buff_{slug(buff)}_stacks"] = buffs[buff][1] if active else 0
                row[f"buff_{slug(buff)}_age"] = min((ts - buffs[buff][0]) / 1000, 30) if active else 0.0

            for debuff in config["debuffs"]:
                applied = debuffs.get(debuff, {})
                row[f"deb_{slug(debuff)}_n"] = len(applied)
                row[f"deb_{slug(debuff)}_minage"] = min((ts - t) / 1000 for t in applied.values()) if applied else CAP
                row[f"deb_{slug(debuff)}_maxage"] = max((ts - t) / 1000 for t in applied.values()) if applied else CAP

            for spell in feature_spells:
                last_time = last_cast.get(spell)
                row[f"since_{slug(spell)}"] = min((ts - last_time) / 1000, CAP) if last_time is not None else CAP
            row["since_last_decision"] = min((ts - history[-1][0]) / 1000, CAP) if history else CAP

            for k in (1, 2, 3):
                row[f"prev{k}"] = history[-k][1] if len(history) >= k else -1

            rows.append(row)
            history.append((ts, row["label"]))
            continue

        if kind == "cast" and e["type"] == "cast":
            last_cast[ability_name(e["abilityGameID"])] = ts
            resources = e.get("classResources") or []
            if resources:
                resource[0] = resources[0].get("amount")
                resource[1] = resources[0].get("max")
                if len(resources) > 1:
                    resource[2] = resources[1].get("amount")
            if "x" in e:
                positions.append((ts, e["x"], e["y"]))

        elif kind == "buff":
            name = ability_name(e["abilityGameID"])
            event_type = e["type"]
            if name not in key_buffs:
                continue
            if event_type == "applybuff":
                buffs[name] = [ts, 1]
            elif event_type == "applybuffstack":
                current = buffs.setdefault(name, [ts, 1])
                current[1] = e.get("stack", current[1] + 1)
            elif event_type == "removebuffstack" and name in buffs:
                buffs[name][1] = e.get("stack", max(buffs[name][1] - 1, 1))
            elif event_type == "refreshbuff":
                buffs.setdefault(name, [ts, 1])[0] = ts
            elif event_type == "removebuff":
                buffs.pop(name, None)

        elif kind == "debuff":
            name = ability_name(e["abilityGameID"])
            event_type = e["type"]
            if name not in key_debuffs:
                continue
            target = e.get("targetID")
            if event_type in ("applydebuff", "refreshdebuff", "applydebuffstack"):
                debuffs[name][target] = ts
            elif event_type == "removedebuff":
                debuffs[name].pop(target, None)

        elif kind == "dmg":
            target_id = e.get("targetID")
            if target_id is not None and target_id != meta["player_id"]:
                targets.append((ts, target_id))
            if e.get("resourceActor") == 2 and e.get("maxHitPoints"):
                # resourceActor 2 = the target; the boss is the target with the most max HP
                if e["maxHitPoints"] >= boss_max_hp:
                    boss_max_hp = e["maxHitPoints"]
                    boss_hp_pct = e.get("hitPoints", 0) / e["maxHitPoints"]
            elif e.get("resourceActor", 1) == 1 and "x" in e:
                positions.append((ts, e["x"], e["y"]))

        elif kind == "enemy" and e["type"] in ("begincast", "cast"):
            enemy_cast_times.append(ts)

    return pd.DataFrame(rows)


def work(path):
    ''' Processes one fight and saves it (atomic write). Output: a status string '''
    out = os.path.join(out_dir(CONFIG["cls"]), "fights", os.path.basename(path)[:-5] + ".pkl")
    if os.path.exists(out):
        return "exists"
    if not readable(path):
        return "cloud"
    try:
        df = process_fight(path)
    except Exception as ex:
        return f"error {ex}"

    if df is None:
        df = pd.DataFrame()
    df.to_pickle(out + ".tmp")
    os.replace(out + ".tmp", out)
    return "ok"


def init_worker(config):
    global CONFIG
    CONFIG = config


def build(cls, max_seconds=140):
    ''' Processes all fights of a class with 4 worker processes (stops after max_seconds) '''
    config = json.load(open(os.path.join(out_dir(cls), "config.json")))
    files = raw_files(cls)
    start_time = time.time()
    status_counts = Counter()

    with Pool(4, initializer=init_worker, initargs=(config,)) as pool:
        for status in pool.imap_unordered(work, files, chunksize=4):
            status_counts[status.split()[0]] += 1
            if time.time() - start_time > max_seconds:
                pool.terminate()
                break

    print(f"[{cls}] build: {dict(status_counts)} ({time.time() - start_time:.0f}s)")
    return status_counts


# 3. train

def train(cls):
    '''
    Splits the samples of a class, trains the 4 models and evaluates them on Test A / Test B
    Output: the results dict, also saved to data/generic/<cls>/results.json
    '''
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0, HERE)
    from common import metrics, bootstrap_ci

    config = json.load(open(os.path.join(out_dir(cls), "config.json")))
    K = len(config["labels"])
    parts = [pd.read_pickle(p) for p in glob.glob(os.path.join(out_dir(cls), "fights", "*.pkl"))]
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)

    # Use the split made before discovery (step 0)
    split = split_fights(cls)
    df["split"] = df["fight_key"].map(lambda key: split[key + ".json"])

    meta = {"fight_key", "encounter", "player", "group", "dps", "label", "split", "prev1", "prev2", "prev3"}
    cols = [c for c in df.columns if c not in meta]

    def tabular(split_df):
        ''' Numeric features + one-hot of the previous 3 spells (missing values -> -1) '''
        X = split_df[cols].astype(float).fillna(-1).to_numpy()
        one_hots = []
        for prev in ("prev1", "prev2", "prev3"):
            prev_labels = split_df[prev].to_numpy()
            one_hot = np.zeros((len(split_df), K + 1))
            one_hot[np.arange(len(split_df)), np.where(prev_labels < 0, K, prev_labels)] = 1
            one_hots.append(one_hot)
        return np.hstack([X] + one_hots)

    splits = {s: df[df.split == s] for s in ("train", "val", "testA", "testB")}
    X = {s: tabular(split_df) for s, split_df in splits.items()}
    y = {s: split_df.label.to_numpy() for s, split_df in splits.items()}
    out = {
        "n_samples": len(df),
        "n_fights": int(df.fight_key.nunique()),
        "n_players": int(df.player.nunique()),
        "K": K,
        "labels": config["labels"],
        "label_share": config["label_share"],
        "models": {}
    }

    # Majority class
    prior = np.bincount(y["train"], minlength=K) / len(y["train"])

    # Markov: P(next | previous two), back off to P(next | previous one), smoothed with the prior
    counts_prev2 = defaultdict(Counter)
    counts_prev1 = defaultdict(Counter)
    for prev1, prev2, label in zip(splits["train"].prev1, splits["train"].prev2, y["train"]):
        counts_prev2[(prev1, prev2)][label] += 1
        counts_prev1[prev1][label] += 1

    def markov(split_df):
        P = np.zeros((len(split_df), K))
        for i, (prev1, prev2) in enumerate(zip(split_df.prev1, split_df.prev2)):
            counts = counts_prev2.get((prev1, prev2))
            if not counts or sum(counts.values()) < 20:
                counts = counts_prev1.get(prev1)
            if counts:
                smoothed = np.array([counts[k] for k in range(K)], float) + 0.5 * prior
            else:
                smoothed = np.zeros(K) + 0.5 * prior
            P[i] = smoothed / smoothed.sum()
        return P

    # Logistic regression
    scaler = StandardScaler().fit(X["train"])
    logreg = LogisticRegression(max_iter=300).fit(scaler.transform(X["train"]), y["train"])

    # LightGBM
    params = dict(
        objective="multiclass", num_class=K, learning_rate=0.08, num_leaves=63, min_data_in_leaf=40,
        feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=4
    )
    train_set = lgb.Dataset(X["train"], y["train"])
    val_set = lgb.Dataset(X["val"], y["val"], reference=train_set)
    gbm = lgb.train(params, train_set, 600, valid_sets=[val_set], callbacks=[lgb.early_stopping(25, verbose=False)])

    def predict_majority(s):
        return np.tile(prior, (len(X[s]), 1))

    def predict_markov(s):
        return markov(splits[s])

    def predict_logreg(s):
        P = np.zeros((len(X[s]), K))
        P[:, logreg.classes_] = logreg.predict_proba(scaler.transform(X[s]))
        return P

    def predict_lgbm(s):
        return gbm.predict(X[s], num_iteration=gbm.best_iteration)

    predictors = {
        "majority": predict_majority,
        "markov": predict_markov,
        "logreg": predict_logreg,
        "lgbm": predict_lgbm
    }

    # Evaluate
    for name, predict in predictors.items():
        out["models"][name] = {}
        for s in ("testA", "testB"):
            P = predict(s)
            out["models"][name][s] = metrics(y[s], P, num_classes=K)
            if s == "testA" and name in ("lgbm", "logreg", "markov"):
                out["models"][name]["testA_ci"] = bootstrap_ci(
                    y[s], P, splits[s].player.to_numpy(), n_boot=200, num_classes=K
                )

    importance = gbm.feature_importance("gain")
    feature_names = cols + [f"prev{k}_{config['labels'][i] if i < K else 'none'}" for k in (1, 2, 3) for i in range(K + 1)]
    out["top_features"] = [feature_names[i] for i in np.argsort(-importance)[:10]]
    json.dump(out, open(os.path.join(out_dir(cls), "results.json"), "w"), indent=1, default=float)

    models = out["models"]
    print(f"[{cls}] samples = {out['n_samples']}, fights = {out['n_fights']}, K = {K}")
    for name in models:
        print(f"  {name}: Test A top1 = {models[name]['testA']['top1']:.3f}, Test B top1 = {models[name]['testB']['top1']:.3f}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cls", required=True)
    parser.add_argument("--stage", default="all")
    parser.add_argument("--max-seconds", type=float, default=140)
    args = parser.parse_args()

    if args.stage in ("split", "discover", "all"):
        split = split_fights(args.cls)
        print(f"Split: {dict(Counter(split.values()))}")

    if args.stage in ("discover", "all"):
        config = discover(args.cls)
        summary = {k: config[k] for k in ("labels", "triggered", "channel", "offgcd", "resource_types", "n_files")}
        print(json.dumps(summary, ensure_ascii=False))
        print("Label share:", config["label_share"])

    if args.stage in ("build", "all"):
        build(args.cls, args.max_seconds)

    if args.stage == "train":
        train(args.cls)
