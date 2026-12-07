# Reproduction guide

## 1. Compact statistical reproduction (available now)

Run the README quick start. The release audit checks both frozen source inventories (35 and 62 entries), the 13,992 unique Study 1 and 7,200 Study 2 run metrics, all 14 primary energy effects and Holm/Bonferroni calculations, Study 2 mean service gates, and 88 exploratory paired regret intervals. It does not rerun the simulator or re-solve candidate assignments. The archived analysis tables and native scripts remain unmodified.

`results/step24/amendments_A2_A5_v1/run_metrics.csv` includes reused rows. Do not sum its rows with earlier tables without deduplication on (cell, arm, seed). The primary families contain six and eight hypotheses respectively.

## 2. Tests without private legacy graph

Use the simulation dependencies listed in `requirements-simulation.txt`; original freeze version checks require CPython 3.14.4, NumPy 2.4.6, SciPy 1.17.1 and NetworkX 3.6.1. The exact complete original pip freeze is not available; TIFF version is from STEP19 documentation. PyYAML is an optional configuration reader with a proposed version. `requirements-analysis.txt` pins the versions used in the local compact audit, not the original simulation environment.

```sh
export PYTHONPATH=src:scripts
python tools/run_public_tests.py
python scripts/test_study2_shadow.py
python scripts/test_study2_stage25b.py
python scripts/test_study2_stage25c.py
```

The public test runner explicitly omits the four tests in `test_network.TestExistingUTPGraph` because the unrelated legacy UTP graph fixture is not included. To run the complete original 338-test suite, obtain the authorized exact `reference/ugv-benchmark-public/inputs/utp_graph.graphml` fixture, then run `python -m unittest discover -s tests/unit -q`. The other script test programs are preserved; this release audit did not execute every one. Do not change the original tests to conceal the missing fixture.

## 3. Recompute the archived post hoc analyses

Retrieve the exact `Fleets_EXTENDED_evidence.zip` and `Fleets_STEP26BC_reanalysis_support.zip` files from the author or future DOI deposit; verify their SHA-256 values in `verification/evidence_archives.json`. Run in a scratch directory outside the repository:

```sh
python analysis/study1/reanalyse.py /path/to/Fleets_EXTENDED_evidence.zip /path/to/scratch/study1
unzip /path/to/Fleets_STEP26BC_reanalysis_support.zip -d /path/to/scratch/first_round
cd /path/to/scratch/first_round
python reanalysis.py
```

The latter package contains the exact 60 development T0 catalogs (and technical replays) and 720 first nonempty confirmatory T0 catalogs. Its original script reads the two embedded archives and produces recomputed CSVs. It does not simulate alternative trajectories. The compact Git tree includes the same script and numerical outputs but not the nested checkpoint archives. All three alternative calibration variants are exploratory.

## 4. Full simulation reproduction — input recovery still required

The frozen runners intentionally require byte-identical historical lineage, not merely the same algorithm. This compact release is not a self-contained full-simulation reproduction. Obtain the exact author-held prepared inputs, model artifacts and complete earlier lineage in a separate working copy. Important paths include:

- `data/processed/chicago/step19/chicago.graphml`, `chicago_flat_counterfactual.graphml`, and all outputs of its manifest;
- `results/step21/preparation/ann_arbor.graphml`, `candidate_cases.json`, all declared inputs, outputs and source cache;
- `results/step21/scale/manifest.json`, `design.json`, `runs/synthetic_demand.json` and every other declared scale output;
- full `data/eved/processed/step18/` model output inventory; the learned JSON is present but additional referenced files may be missing;
- complete `results/step20/`, `results/step21/final_pilot/`, `recovery/`, `pooling/` and all other upstream manifest dependencies;
- original Study 1 main checkpoint directory and Study 2 development checkpoint archives for exact lineage verification.

Original data acquisition and development stages are documented in `docs/STEP17C_EVED.md` through `docs/STEP21_FROZEN_PROTOCOL.md`, with scripts under `scripts/`. Network/demand services can change; regeneration of historical results is not guaranteed to be byte-identical. Prefer retrieving original files with permission. The exact network/model hashes are in the frozen protocol JSON files. Some historical manifest entries refer to omitted files intentionally; do not interpret `SHA256SUMS.txt` as covering the original full campaign. Do not re-freeze protocols or regenerate missing records and label them original.

In a separately prepared, exact-lineage worktree, Study 1 can be checked with `PYTHONPATH=src:scripts python scripts/step22_main.py --preflight-only`. Study 2 requires its already frozen approval and original source/input/development checks. Consult `docs/STUDY2_FINAL_PROTOCOL.md` and the original runner for invocation. Original full-run analysis and verification scripts also require full checkpoints. No full-campaign simulation is needed for the GitHub setup, and no new runs are authorized by this release candidate.

## 5. Publication

A DOI deposit should archive the original evidence, a versioned Git release and approved input bundle or acquisition instructions. Retain the original evidence checksums and record omissions. Check data and code rights, author metadata and venue requirements before public release.
