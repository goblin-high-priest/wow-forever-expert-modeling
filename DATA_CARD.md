# Data card — WoW Forever Arcane Mage decision dataset

**Source.** Public combat-log reports uploaded by players to Warcraft Logs (forever.warcraftlogs.com), accessed
through the official Warcraft Logs v2 GraphQL API with a personal API client. This is not an ML dataset: no one had
defined a learning problem on it; the task, sampling, labels, features and splits were all designed for this project.

**Collection (Dec 9–10, 2026).** WoW Forever's first raids (Barrow Deeps, Hyjal Summit, Onyxia's Lair) opened on
Dec 9, 2026. For 13 bosses with enough data, I downloaded up to 500 Arcane Mage DPS rankings per boss and selected
80 fights per boss: the 40 highest-ranked (`group = top`) and 40 spread evenly over the remaining ranks
(`group = mid`). For each fight I downloaded the mage's casts (with mana, position and stats), buffs on the mage,
debuffs the mage applied, damage the mage dealt, and all enemy casts. 1,032 fights from 634 players were downloaded
(2 failed), about 0.3 GB of JSON.

**Labels.** One sample per decision moment: the start of a cast-time spell (`begincast`), an instant cast, or the
first tick of an Arcane Missiles channel. Procs that the log records as casts (Missile Barrage, Eureka!) and
off-global-cooldown actions (Arcane Power, Presence of Mind, Blink, mana gems, potions, racials) are not labels;
the time since their last use is a feature. 12 classes: Arcane Missiles, Arcane Blast, Fire Blast, Arcane Wrath,
Pyroblast, Arcane Explosion, Fireball, Scorch, Frostbolt, Shoot (wand), Remove Curse, OTHER.

**Features.** Reconstructed by replaying the events up to (not including) the decision: active buffs/procs with
stacks and age, Arcane Blast debuff stacks, mana, time since each spell and cooldown was last used, number of enemies
hit in the last 3 s, boss HP %, enemy casts in the last 3 s, movement speed, time since pull, the previous 3 spells
(tabular models) and the previous 20 spells with time gaps (GRU). `reward_5s` (damage in the next 5 s) is used only
for AWR weighting.

**Splits.** Test B = every Onyxia fight (a boss never seen in training). The other 12 bosses are split by
**player** (70/15/15) into train / val / test A, so no player appears in more than one of these sets.
Sizes: train 69,936, val 15,045, test A 14,256, test B 18,811 samples.

**Release and privacy.** Raw API responses are not redistributed (they are user-uploaded logs governed by the
Warcraft Logs API terms) but can be regenerated with `step3_download.py`. The processed dataset in
`release/samples_anonymized.csv.gz` replaces character names and report codes with truncated SHA-256 hashes.

**Known limitations.** Two days of data in the first week of a new game; frequent class hotfixes; top-ranked logs
over-represent well-geared players in organized guilds; raid strategy communicated by voice is not observable.
