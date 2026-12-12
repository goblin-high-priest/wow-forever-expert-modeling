'''
Step 3: download the combat data of one class/spec (default: Arcane Mage) on the raid bosses.

Two stages. It can be stopped with Ctrl+C at any time; running it again continues where it
stopped (fights that are already downloaded are skipped):
  Stage 1: download the ranking list of each boss (cheap)
  Stage 2: for the selected fights, download the player's casts, buffs, debuffs and damage
           events, plus the enemies' cast events

Run: python3 step3_download.py
     python3 step3_download.py --cls Warrior --spec Fury --bosses small
When the hourly points run out, it waits for the next hour automatically, so it can run unattended.
'''
import argparse
import csv
import json
import os
import time
from collections import Counter

from wcl_api import HERE, gql, rate_limit, wait_if_needed

# Settings
parser = argparse.ArgumentParser()
parser.add_argument("--cls", default="Mage")
parser.add_argument("--spec", default="Arcane")
parser.add_argument("--bosses", default="all", help="all, or small (6 bosses)")
args = parser.parse_args()

CLASS = args.cls
SPEC = args.spec
ALL_ENCOUNTERS = {
    251084: "Onyxia",
    3489: "Khalith the Dreadspinner",
    3486: "Elder Tangleclaw",
    3491: "Chillhowl",
    3484: "Amethrax",
    3337: "Bandalar, Summit Guardian",
    3338: "Old Gloomlurker",
    3345: "Gharalis the Abyssal",
    3346: "Kathris the Haunted",
    3341: "Anara Chillwind",
    3344: "Ancient of Decay",
    3340: "Sylvestris Dusksong",
    3339: "Time-Lost Battalion",
}
SMALL = [251084, 3337, 3338, 3344, 3491, 3345]
if args.bosses == "all":
    ENCOUNTERS = ALL_ENCOUNTERS
else:
    ENCOUNTERS = {enc_id: ALL_ENCOUNTERS[enc_id] for enc_id in SMALL}

MAX_RANK_PAGES = 5  # at most 5 ranking pages per boss (100 rows per page)
TOP_N = 40          # download the 40 highest-ranked fights of each boss
MID_N = 40          # plus 40 fights sampled evenly from the rest (to compare top vs regular players)

# The mage keeps the original folders; other classes go to data/raw_<class>_<spec>/ etc.
# (the report cache and the ability table are shared)
SUFFIX = "" if (CLASS, SPEC) == ("Mage", "Arcane") else f"_{CLASS}_{SPEC}".lower()

DATA_DIR = os.path.join(HERE, "data")
RANK_DIR = os.path.join(DATA_DIR, "rankings" + SUFFIX)
RAW_DIR = os.path.join(DATA_DIR, "raw" + SUFFIX)
REPORT_CACHE = os.path.join(DATA_DIR, "report_cache")
os.makedirs(RANK_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(REPORT_CACHE, exist_ok=True)
ABILITIES_PATH = os.path.join(DATA_DIR, "abilities.json")
abilities = json.load(open(ABILITIES_PATH)) if os.path.exists(ABILITIES_PATH) else {}


def save_json(path, obj):
    ''' Atomic write: write to a .tmp file first, then rename '''
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp_path, path)


# Stage 1: rankings

RANK_QUERY = """
query($id:Int!, $cls:String!, $spec:String!, $page:Int!) {
  worldData { encounter(id:$id) {
    characterRankings(className:$cls, specName:$spec, metric:dps, page:$page)
  } }
}"""


def fetch_rankings(enc_id):
    '''
    Downloads (or loads from disk) the ranking list of one boss
    Output: list of ranking rows, each with an extra "_rank" field
    '''
    path = os.path.join(RANK_DIR, f"{enc_id}.json")
    if os.path.exists(path):
        return json.load(open(path))

    all_rows = []
    for page in range(1, MAX_RANK_PAGES + 1):
        data, errors = gql(RANK_QUERY, {"id": enc_id, "cls": CLASS, "spec": SPEC, "page": page})
        if errors:
            print(f"  Ranking error: {str(errors)[:200]}")
            break

        rankings = data["worldData"]["encounter"]["characterRankings"]
        if isinstance(rankings, str):
            rankings = json.loads(rankings)
        rows = rankings.get("rankings") or []
        for i, row in enumerate(rows):
            row["_rank"] = (page - 1) * 100 + i + 1
        all_rows.extend(rows)

        if not rankings.get("hasMorePages"):
            break

    save_json(path, all_rows)
    return all_rows


# Stage 2: events

REPORT_QUERY = """
query($code:String!) { reportData { report(code:$code) {
  title startTime
  fights { id name encounterID startTime endTime kill difficulty size }
  masterData {
    actors { id name type subType petOwner }
    abilities { gameID name type }
  }
} } }"""


def get_report(code):
    ''' Downloads (or loads from the cache) a report, and adds its abilities to the ability table '''
    path = os.path.join(REPORT_CACHE, f"{code}.json")
    if os.path.exists(path):
        return json.load(open(path))

    data, errors = gql(REPORT_QUERY, {"code": code})
    if errors or not data:
        raise RuntimeError(f"report {code}: {str(errors)[:200]}")
    report = data["reportData"]["report"]
    save_json(path, report)

    for ability in (report.get("masterData") or {}).get("abilities") or []:
        abilities[str(ability["gameID"])] = {"name": ability["name"], "type": ability.get("type")}
    save_json(ABILITIES_PATH, abilities)
    return report


def get_events(code, fight_id, start, end, data_type, source_id=None, target_id=None, hostility=None):
    '''
    Downloads all events of one type in one fight (follows nextPageTimestamp)
    Only the arguments we use are put in the query, because passing null breaks the defaults.
    Output: list of events
    '''
    query_args = [f"fightIDs:[{fight_id}]", "startTime:$st", "endTime:$et",
                  f"dataType:{data_type}", "includeResources:true", "limit:10000"]
    if source_id is not None:
        query_args.append(f"sourceID:{source_id}")
    if target_id is not None:
        query_args.append(f"targetID:{target_id}")
    if hostility is not None:
        query_args.append(f"hostilityType:{hostility}")
    query = ("query($code:String!, $st:Float!, $et:Float!) { reportData { report(code:$code) { "
             "events(" + ", ".join(query_args) + ") { data nextPageTimestamp } } } }")

    events = []
    page_start = start
    while page_start is not None and page_start < end:
        data, errors = gql(query, {"code": code, "st": page_start, "et": end})
        if errors or not data:
            raise RuntimeError(f"events {data_type}: {str(errors)[:200]}")
        page = data["reportData"]["report"]["events"]
        events.extend(page.get("data") or [])
        page_start = page.get("nextPageTimestamp")

    return events


def find_player(report, name):
    ''' Finds the player actor by name (falls back to the name without the realm) '''
    actors = (report.get("masterData") or {}).get("actors") or []
    players = [a for a in actors if a.get("type") == "Player"]

    for actor in players:
        if actor.get("name") == name:
            return actor

    base_name = name.split("-")[0]
    for actor in players:
        if actor.get("name", "").split("-")[0] == base_name:
            return actor

    return None


def pick_fights(rows):
    ''' The TOP_N highest-ranked fights + MID_N fights sampled evenly from the rest '''
    top = rows[:TOP_N]
    rest = rows[TOP_N:]
    if len(rest) <= MID_N:
        mid = rest
    else:
        step = len(rest) / MID_N
        mid = [rest[int(i * step)] for i in range(MID_N)]

    for row in top:
        row["_group"] = "top"
    for row in mid:
        row["_group"] = "mid"
    return top + mid


def download_fight(enc_id, row):
    '''
    Downloads all events of one ranked fight and saves them as one JSON file
    Output: a status string ("ok", "exists", "no_report", "not_found")
    '''
    report_info = row.get("report") or {}
    code = report_info.get("code")
    fight_id = report_info.get("fightID")
    if not code or fight_id is None:
        return "no_report"

    out_dir = os.path.join(RAW_DIR, str(enc_id))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{code}_{fight_id}_{row['name'].replace(' ', '_')}.json")
    if os.path.exists(path):
        return "exists"

    report = get_report(code)
    fight = next((f for f in report.get("fights") or [] if f["id"] == fight_id), None)
    player = find_player(report, row["name"])
    if not fight or not player:
        return "not_found"

    start = fight["startTime"]
    end = fight["endTime"]
    player_id = player["id"]
    record = {
        "meta": {
            "encounter_id": enc_id,
            "encounter": ENCOUNTERS[enc_id],
            "report": code,
            "fight_id": fight_id,
            "player": row["name"],
            "player_id": player_id,
            "rank": row["_rank"],
            "group": row["_group"],
            "dps": row.get("amount"),
            "spec": row.get("spec"),
            "duration_ms": end - start,
            "kill": fight.get("kill"),
            "difficulty": fight.get("difficulty"),
            "size": fight.get("size"),
            "guild": (row.get("guild") or {}).get("name"),
            "fight_start": start,
            "fight_end": end
        },
        "casts": get_events(code, fight_id, start, end, "Casts", source_id=player_id),
        "buffs": get_events(code, fight_id, start, end, "Buffs", target_id=player_id),
        "debuffs": get_events(code, fight_id, start, end, "Debuffs", source_id=player_id),
        "damage": get_events(code, fight_id, start, end, "DamageDone", source_id=player_id),
        "enemy_casts": get_events(code, fight_id, start, end, "Casts", hostility="Enemies"),
    }
    save_json(path, record)
    return "ok"


def main():
    start_time = time.time()
    print(f"Rate limit at start: {rate_limit() or {}}")

    print("\n===== Stage 1: rankings =====")
    plan = {}
    for enc_id, boss_name in ENCOUNTERS.items():
        wait_if_needed()
        rows = fetch_rankings(enc_id)
        plan[enc_id] = pick_fights(rows)
        print(f"  {boss_name:<28} rankings = {len(rows):>4}, fights to download = {len(plan[enc_id])}")

    print("\n===== Stage 2: fight events =====")
    manifest = []
    total = sum(len(rows) for rows in plan.values())
    done = 0
    for enc_id, rows in plan.items():
        print(f"\n--- {ENCOUNTERS[enc_id]} ---")
        for row in rows:
            done += 1
            limit_info = wait_if_needed(margin=40)  # check the points before every fight
            if done % 10 == 1:
                print(
                    f"  [{done}/{total}] points used this hour = {limit_info.get('pointsSpentThisHour', 0):.0f}"
                    f"/{limit_info.get('limitPerHour')}, running for {(time.time() - start_time) / 60:.1f} minutes",
                    flush=True
                )
            try:
                status = download_fight(enc_id, row)
            except Exception as ex:
                status = f"error: {str(ex)[:120]}"
                print(f"    {row.get('name')}: {status}")
                time.sleep(2)

            manifest.append({
                "encounter_id": enc_id,
                "name": row.get("name"),
                "rank": row.get("_rank"),
                "group": row.get("_group"),
                "dps": row.get("amount"),
                "status": status
            })

    manifest_path = os.path.join(DATA_DIR, f"manifest{SUFFIX}.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    print("\n===== Done =====")
    print("Status counts:", dict(Counter(m["status"].split(":")[0] for m in manifest)))
    print(f"Ability table: {len(abilities)} abilities -> {ABILITIES_PATH}")
    print(f"Manifest: {manifest_path}")
    print(f"Total time = {(time.time() - start_time) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
