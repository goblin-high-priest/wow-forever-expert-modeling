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
| MLP (current state + previous 3 spells) | 0.612 / 0.923 | 0.559 / 0.885 |
| GRU (state + last 20 spells) | 0.642 / 0.933 | 0.607 / 0.901 |
| **LightGBM** | **0.689 / 0.952** | **0.655 / 0.916** |
| LightGBM, DPS-rank-weighted | 0.680 / 0.949 | 0.645 / 0.913 |
| LightGBM + offline AWR weights | 0.676 / 0.945 | 0.646 / 0.911 |

LightGBM is significantly better than every other model on both test sets (player-level paired bootstrap 95% CIs
exclude 0; exact McNemar p < 0.005). Full numbers: `results/metrics.json`, `results/analysis.json`,
`results/ablation.json`; figures in `results/figures/`.

## Cross-class results (same class-agnostic pipeline, 6 bosses per class)

| Class (spec) | Samples | LightGBM Test A top-1 [95% CI] | Test A top-3 | Test B top-1 |
|---|---|---|---|---|
| Retribution Paladin | 42,095 | 0.818 [0.793, 0.843] | 0.970 | 0.759 |
| Subtlety Rogue | 68,081 | 0.777 [0.760, 0.791] | 0.970 | 0.726 |
| Marksmanship Hunter | 44,457 | 0.766 [0.734, 0.791] | 0.962 | 0.685 |
| Fury Warrior | 76,971 | 0.750 [0.735, 0.766] | 0.935 | 0.700 |
| Enhancement Shaman | 49,802 | 0.738 [0.720, 0.757] | 0.933 | 0.689 |
| Shadow Priest | 55,623 | 0.732 [0.713, 0.753] | 0.969 | 0.691 |
| Arcane Mage | 57,027 | 0.730 [0.706, 0.754] | 0.959 | 0.660 |
| Balance Druid | 61,187 | 0.667 [0.647, 0.688] | 0.938 | 0.596 |
| Affliction Warlock | 47,047 | 0.639 [0.608, 0.672] | 0.889 | 0.606 |

LightGBM is the best model for every class (4,284 fights, 502,290 decisions). Each class's fights are split first, and the ability structure is discovered from the training fights only. Full numbers: `results/cross_class.csv`; figure: `results/figures/cross_class.png`.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `step1_test_connection.py`, `step1b_diagnose.py` | Test the Warcraft Logs v2 GraphQL API (token from `www`, data from `forever.warcraftlogs.com`) |
| 2 | `step2_probe_data.py` | Probe data availability (raid rankings vs. dungeon reports) |
| 3 | `step3_download.py` (+ `wcl_api.py`) | Download Arcane Mage rankings for 13 raid bosses, then per-fight events (casts, buffs, debuffs, damage, enemy casts); rate-limit aware and resumable |
| 4 | `step4_build_dataset.py` | Replay each fight's event stream and reconstruct the state at every decision moment → 118k labeled samples |
| 5 | `step5_baselines.py`, `step5_lgbm.py`, `step5_awr.py`, `step5_nn.py` | Baselines, logistic regression, LightGBM (plain / rank-weighted), offline AWR, MLP and GRU |
| 6 | `step6_ablation.py`, `step6_analysis.py` | Feature-group ablations, hyper-parameters, significance tests, per-situation accuracy, distilled rules, figures |
| 7 | `step3_all_classes.py`, `step7_generic.py`, `step7_summary.py` | Download eight more classes, then a class-agnostic pipeline: split the fights, discover each class's ability structure from the training fights, build samples, train and compare (cross-class table and figure) |
| – | `export_dataset.py` | Export the anonymized processed dataset in `release/` |

`common.py` holds the train/val/test split, feature construction and metrics.

## Reproduce

```bash
pip install -r requirements.txt
# put WCL_CLIENT_ID / WCL_CLIENT_SECRET (Warcraft Logs v2 API client) in .env
python3 step3_download.py            # ~7 h because of the 1000 points/hour API limit
python3 step4_build_dataset.py && python3 step4_build_dataset.py --merge
python3 step5_baselines.py && python3 step5_lgbm.py --weight none
python3 step5_lgbm.py --weight rank --beta 0.25 && python3 step5_lgbm.py --weight rank --beta 0.1
python3 step5_awr.py --beta 1.0
python3 step5_nn.py --model gru --epochs 40 --max_total 40 && python3 step5_nn.py --model gru --eval
python3 step5_nn.py --model mlp --epochs 40 --max_total 40 && python3 step5_nn.py --model mlp --eval
python3 step6_ablation.py && python3 step6_analysis.py
# cross-class experiment
python3 step3_all_classes.py --parallel 1   # ~8 more classes x 480 fights (one at a time avoids write conflicts)
for c in mage_arcane warrior_fury warlock_affliction rogue_subtlety hunter_marksmanship \
         priest_shadow shaman_enhancement druid_balance paladin_retribution; do
  python3 step7_generic.py --cls $c --stage all --max-seconds 100000 && python3 step7_generic.py --cls $c --stage train
done
python3 step7_summary.py
```

Raw API downloads are not redistributed (see `DATA_CARD.md`); the anonymized processed dataset is in
`release/samples_anonymized.csv.gz`. Without the raw data you can start from step 5: when
`data/processed/samples.pkl` does not exist, `common.load()` reads the released CSV instead and uses the same
player split (LightGBM results are identical; `seq_dt` is rounded to 0.01 s in the CSV).

Notes on reproducibility:
- Keep `results/split_players.json`: it defines the player split used for every reported number. Do not delete
  it: a new split would be created (and with the released CSV the samples would not be assigned correctly).
- The reported MLP / GRU numbers come from training that was split over several shorter runs (each run resumes from
  the checkpoint and re-seeds the shuffling), with at most 40 epochs and early stopping (the GRU stopped at epoch 22,
  the MLP ran 40 epochs). One long run gives slightly different numbers (within about 1 point in our checks), and neural network
  results may also vary slightly across hardware and software versions; the model ranking does not change.
- LightGBM, the baselines and the analysis are deterministic and reproduce the reported numbers exactly.
