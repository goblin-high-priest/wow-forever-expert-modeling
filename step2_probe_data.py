'''
Step 2: find out how much data there is, and decide between raids and dungeons.
Run: python3 step2_probe_data.py
The results are printed and saved to step2_results.json.
Uses about 100-200 API points (the limit is 1000 per hour).
'''
import json
import os
import time
from collections import Counter

from wcl_api import HERE, gql, rate_limit

CLASS = "Mage"
OUT = {}


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def show_errors(errors, where):
    if errors:
        print(f"  [{where}] API errors: {json.dumps(errors, ensure_ascii=False)[:400]}")


# A. Raids: how many mage rankings each boss has
section("A. Raids: how many mage rankings each boss has")
zones_query = "{ worldData { zones { id name encounters { id name } } } }"
data, errors = gql(zones_query)
show_errors(errors, "zones")
zones = (data or {}).get("worldData", {}).get("zones", []) or []

rank_query = """
query($id:Int!, $cls:String!, $page:Int!) {
  worldData { encounter(id:$id) {
    characterRankings(className:$cls, metric:dps, page:$page)
  } }
}"""
raid_rows = []
guild_counts = Counter()
guild_names = {}
sample_rank = None
spec_counts = Counter()

for zone in zones:
    for enc in zone.get("encounters") or []:
        data, errors = gql(rank_query, {"id": enc["id"], "cls": CLASS, "page": 1})
        show_errors(errors, enc["name"])
        rankings = ((data or {}).get("worldData") or {}).get("encounter") or {}
        rankings = rankings.get("characterRankings") or {}
        if isinstance(rankings, str):
            rankings = json.loads(rankings)
        rows = rankings.get("rankings") or []

        for row in rows:
            spec_counts[row.get("spec")] += 1
            guild = row.get("guild") or {}
            if guild.get("id"):
                guild_counts[guild["id"]] += 1
                guild_names[guild["id"]] = guild.get("name")
            if sample_rank is None and row.get("report"):
                sample_rank = row

        raid_rows.append({
            "zone": zone["name"],
            "encounter": enc["name"],
            "encounter_id": enc["id"],
            "on_page1": len(rows),
            "has_more": rankings.get("hasMorePages"),
            "count": rankings.get("count")
        })
        print(f"  {zone['name']:<14} | {enc['name']:<30} | page 1 = {len(rows):>3} rows"
              f" | more pages: {rankings.get('hasMorePages')}")

OUT["A_raid_rankings"] = raid_rows
OUT["A_spec_distribution"] = dict(spec_counts)
print(f"\n  Mage spec distribution (page 1 samples): {dict(spec_counts)}")
print(f"  Number of guilds = {len(guild_counts)}")


# B. Dungeons: list all reports uploaded by a few guilds
section("B. Dungeons: list all reports uploaded by a few guilds")
reports_query = """
query($gid:Int, $limit:Int, $st:Float, $et:Float) {
  reportData { reports(guildID:$gid, limit:$limit, startTime:$st, endTime:$et) {
    total
    data { code title startTime endTime zone { id name }
           fights { id name encounterID kill } }
  } }
}"""
guild_reports = {"guilds_checked": [], "non_raid_reports": 0, "raid_reports": 0,
                 "boss_names_in_non_raid": Counter()}
dungeon_sample = None

for guild_id, _ in guild_counts.most_common(3):
    data, errors = gql(reports_query, {"gid": guild_id, "limit": 25})
    show_errors(errors, f"guild {guild_id}")
    reports = ((data or {}).get("reportData") or {}).get("reports") or {}
    report_list = reports.get("data") or []
    no_zone = [r for r in report_list if not r.get("zone")]
    guild_reports["guilds_checked"].append({
        "guild": guild_names.get(guild_id),
        "total_reports": reports.get("total"),
        "listed": len(report_list),
        "no_zone": len(no_zone)
    })
    print(f"  Guild {guild_names.get(guild_id)}: total reports = {reports.get('total')}, "
          f"on this page = {len(report_list)}, without a raid zone = {len(no_zone)}")

    for report in report_list:
        if report.get("zone"):
            guild_reports["raid_reports"] += 1
        else:
            guild_reports["non_raid_reports"] += 1
            bosses = [f["name"] for f in (report.get("fights") or []) if f.get("encounterID")]
            for boss in bosses:
                guild_reports["boss_names_in_non_raid"][boss] += 1
            if dungeon_sample is None and bosses:
                dungeon_sample = report
    time.sleep(1)

guild_reports["boss_names_in_non_raid"] = dict(guild_reports["boss_names_in_non_raid"].most_common(20))
print(f"  Bosses in non-raid reports (maybe dungeon bosses): {guild_reports['boss_names_in_non_raid']}")
OUT["B_guild_reports"] = guild_reports


# C. Can we list all public reports by time range (without a guild)?
section("C. Can we list all public reports by time range (without a guild)?")
now_ms = time.time() * 1000
data, errors = gql(reports_query, {"limit": 25, "st": now_ms - 3 * 86400 * 1000, "et": now_ms})
show_errors(errors, "reports by time")
reports = ((data or {}).get("reportData") or {}).get("reports") or {}
report_list = reports.get("data") or []
by_time = {
    "works": bool(report_list),
    "total": reports.get("total"),
    "listed": len(report_list),
    "no_zone": sum(1 for r in report_list if not r.get("zone"))
}
print(f"  Works: {by_time['works']}, last 3 days total = {reports.get('total')}, "
      f"on this page = {len(report_list)}, non-raid = {by_time['no_zone']}")
OUT["C_reports_by_time"] = by_time


# D. Look at one raid fight: what the mage's cast data looks like
section("D. Look at one raid fight: what the mage's cast data looks like")
fight_query = """
query($code:String!) { reportData { report(code:$code) {
  title zone { name }
  fights { id name encounterID startTime endTime kill }
  masterData { actors(type:"Player") { id name subType } }
} } }"""
events_query = """
query($code:String!, $fid:Int!, $sid:Int!, $st:Float!, $et:Float!) {
  reportData { report(code:$code) {
    events(fightIDs:[$fid], sourceID:$sid, dataType:Casts, startTime:$st, endTime:$et,
           includeResources:true, limit:300) { data nextPageTimestamp }
  } }
}"""


def inspect_fight(code, fight_filter, label):
    '''
    Prints a summary of the first mage's casts in one fight of a report
    Input: report code, fight_filter picks the fight from the fight list, label for printing
    Output: a summary dict, or None
    '''
    data, errors = gql(fight_query, {"code": code})
    show_errors(errors, f"{label} report")
    report = ((data or {}).get("reportData") or {}).get("report") or {}
    fights = report.get("fights") or []
    actors = ((report.get("masterData") or {}).get("actors")) or []
    mages = [a for a in actors if a.get("subType") == CLASS]
    fight = fight_filter(fights)
    print(f"  Report: {report.get('title')} | zone: {(report.get('zone') or {}).get('name')} | "
          f"fights = {len(fights)} | players = {len(actors)} | mages = {len(mages)}")
    if not fight or not mages:
        print("  (no suitable fight or mage, skipped)")
        return None

    mage = mages[0]
    duration = (fight["endTime"] - fight["startTime"]) / 1000
    data, errors = gql(events_query, {"code": code, "fid": fight["id"], "sid": mage["id"],
                                      "st": fight["startTime"], "et": fight["endTime"]})
    show_errors(errors, f"{label} events")
    events = ((((data or {}).get("reportData") or {}).get("report") or {}).get("events") or {})
    event_list = events.get("data") or []
    more = " (more pages)" if events.get("nextPageTimestamp") else ""
    print(f"  Fight: {fight['name']} ({duration:.0f}s, kill: {fight.get('kill')}) | "
          f"cast events of mage {mage['name']} = {len(event_list)}{more}")

    event_types = Counter(x.get("type") for x in event_list)
    ability_counts = Counter(x.get("abilityGameID") for x in event_list if x.get("type") == "cast")
    print(f"  Event types: {dict(event_types)}")
    print(f"  Most used ability IDs (top 10): {ability_counts.most_common(10)}")
    has_resources = any("classResources" in x or "hitPoints" in x for x in event_list)
    print(f"  Events include resource / HP info: {has_resources}")
    print("  First 5 events:")
    for x in event_list[:5]:
        print("   ", json.dumps(x, ensure_ascii=False)[:250])

    return {
        "report": code,
        "fight": fight["name"],
        "duration_s": duration,
        "n_mages": len(mages),
        "n_events": len(event_list),
        "event_types": dict(event_types),
        "top_abilities": ability_counts.most_common(15),
        "has_resources": has_resources,
        "first_events": event_list[:20]
    }


samples = {}
if sample_rank:
    sample_report = sample_rank["report"]
    samples["raid"] = inspect_fight(
        sample_report["code"],
        lambda fights: next((f for f in fights if f["id"] == sample_report.get("fightID")), None),
        "raid"
    )
else:
    print("  No raid ranking sample, skipped")

section("D2. Look at one dungeon boss fight (if B found one)")
if dungeon_sample:
    samples["dungeon"] = inspect_fight(
        dungeon_sample["code"],
        lambda fights: next((f for f in fights if f.get("encounterID")), None),
        "dungeon"
    )
else:
    print("  B found no non-raid report with a boss, skipped")
OUT["D_samples"] = samples


# Rate limit after the probe
section("API rate limit")
limit_info = rate_limit()
print(f"  {limit_info}")
OUT["rate_limit_after"] = limit_info

path = os.path.join(HERE, "step2_results.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=2, default=str)
print(f"\nAll results saved to {path}")
