'''
Step 4: turn the event stream of each fight into training samples (state reconstruction).

Every "decision" (the mage starts a cast that uses the global cooldown) becomes one sample:
  label    = the spell that was cast
  features = the state right before the cast (buffs/procs, Arcane Blast stacks, mana, time since
             each spell was last cast, number of targets, boss HP, enemy casts, movement,
             the recent cast sequence, ...)

Can be stopped and resumed: each fight is saved separately to data/processed/fights/,
and at the end they are merged into data/processed/samples.pkl
Run: python3 step4_build_dataset.py [--max-seconds 140]
     python3 step4_build_dataset.py --merge
'''
import argparse
import glob
import json
import math
import os
import sys
import time
from collections import deque
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "data", "raw")
OUT_DIR = os.path.join(HERE, "data", "processed", "fights")
os.makedirs(OUT_DIR, exist_ok=True)
ABILITIES = json.load(open(os.path.join(HERE, "data", "abilities.json")))


def ability_name(ability_id):
    ''' Maps an ability ID to its name (falls back to the ID itself) '''
    return ABILITIES.get(str(ability_id), {}).get("name", str(ability_id))


# Labels (the spells we predict)
LABELS = ["Arcane Missiles", "Arcane Blast", "Fire Blast", "Arcane Wrath", "Pyroblast",
          "Arcane Explosion", "Fireball", "Scorch", "Frostbolt", "Shoot", "Remove Curse", "OTHER"]
LABEL_ID = {name: i for i, name in enumerate(LABELS)}
OTHER_GCD = {"Evocation", "Flamestrike", "Cone of Cold", "Frost Nova", "Blizzard", "Greater Cryoblast",
             "Frost Ward", "Fire Ward", "Mana Shield", "Read Leyline", "Arcane Brilliance",
             "Arcane Intellect", "Polymorph", "Ice Block", "Ice Barrier", "Mage Armor", "Ice Armor",
             "Frost Armor", "Dampen Magic", "Amplify Magic", "Slow Fall", "Ice Lance"}
TRIGGERED = {"Missile Barrage", "Eureka!"}  # "casts" triggered by procs, not player decisions
COOLDOWNS = ["Arcane Power", "Presence of Mind", "Blink", "Evocation", "Mana Gem", "Potion",
             "Eye of the Beast", "Racial"]


def cooldown_group(name):
    ''' Maps a spell to one of the COOLDOWNS groups, or None '''
    if name in ("Arcane Power", "Presence of Mind", "Blink", "Evocation", "Eye of the Beast"):
        return name
    if name in ("Replenish Mana", "Restore Mana"):
        return "Mana Gem"
    if "Potion" in name:
        return "Potion"
    if name in ("Blood Fury", "Berserking", "Will of the Forsaken", "Stoneform", "Escape Artist",
                "War Stomp", "Shadowmeld", "Perception"):
        return "Racial"
    return None


def label_of(name):
    ''' Returns the label of a spell, or None if the spell is not a decision we predict '''
    if name in TRIGGERED:
        return None
    if name in LABEL_ID:
        return name
    if name in OTHER_GCD:
        return "OTHER"
    return None


KEY_BUFFS = ["Heating Up", "Missile Barrage", "Clearcasting", "Revelation", "Arcane Power",
             "Presence of Mind", "Eureka!", "Draconic Infused Emblem", "Analyzing Weaknesses",
             "Eye of the Beast", "Blood Fury", "Berserking", "Energized", "Insight", "Mana Shield"]
SEQ_LEN = 20
CAP = 120.0  # max value (seconds) for the "time since" features


def slug(text):
    ''' "Heating Up" -> "heating_up" '''
    return text.lower().replace(" ", "_").replace("!", "").replace("'", "")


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


def process_file(path):
    '''
    Replays one fight and builds one sample per decision
    Input: path of a raw fight JSON
    Output: (fight key, DataFrame of samples), or (fight key, None) if there are < 10 decisions
    '''
    fight = json.load(open(path))
    meta = fight["meta"]
    key = os.path.splitext(os.path.basename(path))[0]
    fight_start = meta["fight_start"]

    # 1. Find the decision events
    casts = sorted(fight["casts"], key=lambda e: e["timestamp"])
    has_begincast = {ability_name(e["abilityGameID"]) for e in casts if e["type"] == "begincast"}
    decisions = []
    last_missiles = -1e9
    missiles_ticks = 0

    for e in casts:
        name = ability_name(e["abilityGameID"])
        label = label_of(name)
        if label is None:
            continue

        if name == "Arcane Missiles":
            if e["type"] != "cast":
                continue
            # Arcane Missiles is channeled and logs one cast per tick;
            # only the first tick of a channel counts as a decision
            if e["timestamp"] - last_missiles <= 900 and missiles_ticks < 5:
                missiles_ticks += 1
                last_missiles = e["timestamp"]
                continue
            missiles_ticks = 1
            last_missiles = e["timestamp"]
            decisions.append((e["timestamp"], label))

        elif name in has_begincast:
            if e["type"] == "begincast":  # cast-time spell: the decision is when the cast starts
                decisions.append((e["timestamp"], label))

        elif e["type"] == "cast":  # instant spell
            decisions.append((e["timestamp"], label))

    if len(decisions) < 10:
        return key, None

    # 2. Merge everything into one timeline
    # (at the same timestamp, the decision snapshot (order 0) comes before the state updates (order 1))
    timeline = [(e["timestamp"], 1, "cast", e) for e in casts]
    timeline += [(e["timestamp"], 1, "buff", e) for e in fight["buffs"]]
    timeline += [(e["timestamp"], 1, "debuff", e) for e in fight["debuffs"]]
    timeline += [(e["timestamp"], 1, "dmg", e) for e in fight["damage"]]
    timeline += [(e["timestamp"], 1, "enemy", e) for e in fight["enemy_casts"]]
    timeline += [(ts, 0, "decision", label) for ts, label in decisions]
    timeline.sort(key=lambda item: (item[0], item[1]))

    # Cumulative damage, so we can get the damage in any time window quickly (for the reward)
    dmg_ts = np.array([e["timestamp"] for e in fight["damage"]], dtype=np.int64)
    dmg_amount = np.array([e.get("amount", 0) + e.get("absorbed", 0) for e in fight["damage"]], dtype=np.float64)
    order = np.argsort(dmg_ts)
    dmg_ts = dmg_ts[order]
    dmg_amount = dmg_amount[order]
    dmg_cum = np.concatenate([[0.0], np.cumsum(dmg_amount)])

    def damage_between(start, end):
        return dmg_cum[np.searchsorted(dmg_ts, end)] - dmg_cum[np.searchsorted(dmg_ts, start)]

    # 3. Replay the events and keep track of the state
    buffs = {}  # buff name -> [start time, stacks]
    ab_stacks = 0  # Arcane Blast debuff stacks
    ab_start = None
    last_cast = {}
    mana = None
    mana_max = None
    positions = deque(maxlen=12)
    targets = deque()  # (time, target ID) of recent hits
    enemy_cast_times = deque()
    boss_max_hp = 0
    boss_hp_pct = None
    history = []  # (time, label ID) of past decisions
    rows = []

    for ts, _, kind, e in timeline:
        if kind == "decision":
            now = ts
            # Only keep the last 3 seconds of targets and enemy casts
            while targets and now - targets[0][0] > 3000:
                targets.popleft()
            while enemy_cast_times and now - enemy_cast_times[0] > 3000:
                enemy_cast_times.popleft()

            row = {
                "fight_key": key,
                "encounter": meta["encounter"],
                "encounter_id": meta["encounter_id"],
                "player": meta["player"],
                "group": meta["group"],
                "rank": meta["rank"],
                "dps": meta["dps"],
                "ts": now,
                "label": LABEL_ID[e],
                "t_since_pull": (now - fight_start) / 1000,
                "mana_pct": (mana / mana_max) if mana_max else np.nan,
                "mana_k": (mana / 1000) if mana is not None else np.nan
            }

            speed = movement_speed(positions)
            row["move_speed"] = speed
            row["moving"] = float(speed > 1.0)
            row["n_targets_3s"] = len({target for _, target in targets})
            row["boss_hp_pct"] = boss_hp_pct if boss_hp_pct is not None else np.nan
            row["enemy_casts_3s"] = len(enemy_cast_times)

            for buff in KEY_BUFFS:
                buff_slug = slug(buff)
                active = buff in buffs
                row[f"buff_{buff_slug}"] = float(active)
                row[f"buff_{buff_slug}_stacks"] = buffs[buff][1] if active else 0
                row[f"buff_{buff_slug}_age"] = min((now - buffs[buff][0]) / 1000, 30) if active else 0.0

            row["ab_stacks"] = ab_stacks
            row["ab_age"] = min((now - ab_start) / 1000, 30) if ab_stacks and ab_start is not None else 0.0

            for spell in LABELS[:-1] + COOLDOWNS:
                last_time = last_cast.get(spell)
                row[f"since_{slug(spell)}"] = min((now - last_time) / 1000, CAP) if last_time is not None else CAP
            row["since_last_decision"] = min((now - history[-1][0]) / 1000, CAP) if history else CAP

            recent = history[-SEQ_LEN:]
            row["seq_labels"] = [label_id for _, label_id in recent]
            row["seq_dt"] = [min((now - t) / 1000, CAP) for t, _ in recent]
            for k in (1, 2, 3):
                row[f"prev{k}"] = history[-k][1] if len(history) >= k else -1

            row["reward_5s"] = damage_between(now, now + 5000)
            rows.append(row)
            history.append((now, LABEL_ID[e]))
            continue

        if kind == "cast":
            if e["type"] == "cast":
                name = ability_name(e["abilityGameID"])
                label = label_of(name)
                if label and label != "OTHER":
                    last_cast[label] = ts
                group = cooldown_group(name)
                if group:
                    last_cast[group] = ts

                resources = e.get("classResources")
                if resources:
                    mana = resources[0].get("amount")
                    mana_max = resources[0].get("max")
                if "x" in e and e.get("resourceActor", 1) == 1:
                    positions.append((ts, e["x"], e["y"]))

        elif kind == "buff":
            name = ability_name(e["abilityGameID"])
            event_type = e["type"]
            if event_type == "applybuff":
                buffs[name] = [ts, 1]
            elif event_type == "applybuffstack":
                current = buffs.setdefault(name, [ts, 1])
                current[1] = e.get("stack", current[1] + 1)
            elif event_type == "removebuffstack":
                if name in buffs:
                    buffs[name][1] = e.get("stack", max(buffs[name][1] - 1, 1))
            elif event_type == "refreshbuff":
                buffs.setdefault(name, [ts, 1])[0] = ts
            elif event_type == "removebuff":
                buffs.pop(name, None)

        elif kind == "debuff":
            if ability_name(e["abilityGameID"]) == "Arcane Blast":
                event_type = e["type"]
                if event_type == "applydebuff":
                    ab_stacks = 1
                    ab_start = ts
                elif event_type == "applydebuffstack":
                    ab_stacks = e.get("stack", ab_stacks + 1)
                elif event_type == "refreshdebuff":
                    ab_start = ts
                elif event_type == "removedebuff":
                    ab_stacks = 0
                    ab_start = None

        elif kind == "dmg":
            target_id = e.get("targetID")
            if target_id is not None and target_id != meta["player_id"]:
                targets.append((ts, target_id))
            if e.get("resourceActor") == 2 and e.get("maxHitPoints"):
                # resourceActor 2 = the target; the boss is the target with the most max HP
                max_hp = e["maxHitPoints"]
                if max_hp >= boss_max_hp:
                    boss_max_hp = max_hp
                    boss_hp_pct = e.get("hitPoints", 0) / max_hp
            elif e.get("resourceActor", 1) == 1 and "x" in e:
                positions.append((ts, e["x"], e["y"]))

        elif kind == "enemy":
            if e["type"] in ("begincast", "cast"):
                enemy_cast_times.append(ts)

    return key, pd.DataFrame(rows)


def out_path(raw_path):
    return os.path.join(OUT_DIR, os.path.splitext(os.path.basename(raw_path))[0] + ".pkl")


def work(path):
    ''' Processes one fight and saves it (atomic write). Output: a status string '''
    out = out_path(path)
    if os.path.exists(out):
        return "exists"
    try:
        _, df = process_file(path)
    except Exception as ex:
        return f"error {os.path.basename(path)}: {ex}"

    if df is None:
        df = pd.DataFrame()
    df.to_pickle(out + ".tmp")
    os.replace(out + ".tmp", out)
    return "ok"


def merge():
    ''' Merges all processed fights into data/processed/samples.pkl '''
    parts = [pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(OUT_DIR, "*.pkl")))]
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    df.to_pickle(os.path.join(HERE, "data", "processed", "samples.pkl"))

    print(f"Merged: {len(df)} samples, {df['fight_key'].nunique()} fights, {df['player'].nunique()} players")
    label_counts = df["label"].value_counts()
    for label_id, count in label_counts.items():
        print(f"  {LABELS[label_id]:<18} {count:>7}  {100 * count / len(df):5.1f}%")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-seconds", type=float, default=1e9)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.merge:
        merge()
        sys.exit()

    files = sorted(glob.glob(os.path.join(RAW_DIR, "*", "*.json")))
    todo = [f for f in files if not os.path.exists(out_path(f))]
    print(f"Total fights = {len(files)}, to process = {len(todo)}", flush=True)

    start_time = time.time()
    done = 0
    errors = []
    with Pool(args.workers) as pool:
        for status in pool.imap_unordered(work, todo, chunksize=2):
            done += 1
            if status.startswith("error"):
                errors.append(status)
            if time.time() - start_time > args.max_seconds:
                pool.terminate()
                break

    left = len([f for f in files if not os.path.exists(out_path(f))])
    print(f"Processed {done} fights in {time.time() - start_time:.0f}s, {left} left, errors = {len(errors)}")
    for error in errors[:5]:
        print("  ", error)
