# Learning from the Best: Predicting Expert Ability Choices from *WoW Forever* Combat Logs

CS 441 (Applied Machine Learning, UIUC, Fall 2026) final project — Liangqi Chen.

Given the combat state of an **Arcane Mage** at a decision moment in a *World of Warcraft: Forever* raid boss fight,
predict which ability a top-ranked player casts next. The intended application is a log-review "rotation coach" that
flags moments where a player's choice differs from what a strong player would most likely have done.

## Results (top-1 / top-3 accuracy)

| Model | Test A: unseen players | Test B: unseen boss (Onyxia) |
|---|---|---|
| Majority class | 0.300 / 0.652 | 0.247 / 0.537 |
| Hand-written priority rules | 0.353 / 0.659 | 0.281 / 0.550 |
| Markov (previous 2 spells) | 0.460 / 0.849 | 0.447 / 0.816 |
| Logistic regression | 0.551 / 0.887 | 0.535 / 0.857 |
| MLP (state only) | 0.612 / 0.923 | 0.559 / 0.885 |
| GRU (state + last 20 spells) | 0.642 / 0.933 | 0.607 / 0.901 |
| **LightGBM** | **0.689 / 0.952** | **0.655 / 0.916** |
| LightGBM, DPS-rank-weighted | 0.682 / 0.949 | 0.646 / 0.913 |
| LightGBM + offline AWR weights | 0.676 / 0.945 | 0.646 / 0.911 |

LightGBM is significantly better than every other model on both test sets (player-level paired bootstrap 95% CIs
exclude 0; exact McNemar p < 0.005). Full numbers: `results/metrics.json`, `results/analysis.json`,
`results/ablation.json`; figures in `results/figures/`.

## Cross-class results (same class-agnostic pipeline, 6 bosses per class)

| Class (spec) | Samples | LightGBM Test A top-1 [95% CI] | Test A top-3 | Test B top-1 |
|---|---|---|---|---|
| Retribution Paladin | 52,430 | 0.837 [0.817, 0.858] | 0.971 | 0.771 |
| Subtlety Rogue | 68,239 | 0.770 [0.755, 0.785] | 0.970 | 0.724 |
| Marksmanship Hunter | 44,484 | 0.767 [0.739, 0.793] | 0.957 | 0.684 |
| Fury Warrior | 77,063 | 0.751 [0.737, 0.767] | 0.933 | 0.698 |
| Enhancement Shaman | 50,053 | 0.743 [0.721, 0.763] | 0.935 | 0.680 |
| Shadow Priest | 55,755 | 0.730 [0.711, 0.752] | 0.970 | 0.689 |
| Arcane Mage | 57,214 | 0.730 [0.705, 0.752] | 0.958 | 0.651 |
| Balance Druid | 61,089 | 0.666 [0.647, 0.688] | 0.935 | 0.601 |
| Affliction Warlock | 47,243 | 0.638 [0.607, 0.673] | 0.888 | 0.606 |

LightGBM is the best model for every class (4,836 fights, about 520k decisions in total). Full numbers: `results/cross_class.csv`; figure: `results/figures/cross_class.png`.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `step1_test_connection.py`, `step1b_diagnose.py` | Test the Warcraft Logs v2 GraphQL API (token from `www`, data from `forever.warcraftlogs.com`) |
| 2 | `step2_probe_data.py` | Probe data availability (raid rankings vs. dungeon reports) |
| 3 | `step3_download.py` (+ `wcl_api.py`) | Download Arcane Mage rankings for 13 raid bosses, then per-fight events (casts, buffs, debuffs, damage, enemy casts); rate-limit aware and resumable |
| 4 | `step4_build_dataset.py` | Replay each fight's event stream and reconstruct the state at every decision moment → 118k labeled samples |
| 5 | `step5_baselines.py`, `step5_lgbm.py`, `step5_awr.py`, `step5_nn.py` | Baselines, logistic regression, LightGBM (plain / rank-weighted), offline AWR, MLP and GRU |
| 6 | `step6_ablation.py`, `step6_analysis.py` | Feature-group ablations, hyper-parameters, significance tests, per-situation accuracy, distilled rules, figures |
| 7 | `step3_all_classes.py`, `step7_generic.py`, `step7_summary.py` | Download eight more classes, then a class-agnostic pipeline: discover each class's ability structure from the data, build samples, train and compare (cross-class table and figure) |
| – | `export_dataset.py` | Export the anonymized processed dataset in `release/` |

`common.py` holds the train/val/test split, feature construction and metrics.

## Reproduce

```bash
pip install -r requirements.txt
# put WCL_CLIENT_ID / WCL_CLIENT_SECRET (Warcraft Logs v2 API client) in .env
python3 step3_download.py            # ~7 h because of the 1000 points/hour API limit
python3 step4_build_dataset.py && python3 step4_build_dataset.py --merge
python3 step5_baselines.py && python3 step5_lgbm.py --weight none
python3 step5_lgbm.py --weight rank --beta 0.25 && python3 step5_awr.py --beta 1.0
python3 step5_nn.py --model gru --epochs 40 && python3 step5_nn.py --model gru --eval
python3 step5_nn.py --model mlp --epochs 40 && python3 step5_nn.py --model mlp --eval
python3 step6_ablation.py && python3 step6_analysis.py
# cross-class experiment
python3 step3_all_classes.py         # ~8 more classes x 480 fights
for c in mage_arcane warrior_fury warlock_affliction rogue_subtlety hunter_marksmanship \
         priest_shadow shaman_enhancement druid_balance paladin_retribution; do
  python3 step7_generic.py --cls $c --stage all --max-seconds 100000 && python3 step7_generic.py --cls $c --stage train
done
python3 step7_summary.py
```

Raw API downloads are not redistributed (see `DATA_CARD.md`); the anonymized processed dataset is in
`release/samples_anonymized.csv.gz`.
