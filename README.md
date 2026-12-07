# Comparator Dependence and Decision-Level Effects of Energy Prediction in Electric Ride-Pooling Dispatch

Research software and compact numerical evidence for a manuscript intended for IEEE Transactions on Intelligent Transportation Systems. This is a private release candidate, not a published or accepted paper.

The work compares time and energy objectives under controlled electric ride-pooling simulations in Chicago and Ann Arbor. Study 1 contains 8,640 frozen and 5,352 supplementary runs; Study 2 contains 7,200 frozen runs. The two primary test families remain separate. The first-round time-conditioned analysis is exploratory and is not a closed-loop policy test.

## Quick start (statistical reproduction without new simulation)

On Linux, create a virtual environment, install the declared analysis environment, and run the read-only audit:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
sha256sum -c SHA256SUMS.txt
python tools/check_release.py
```

See [REPRODUCE.md](REPRODUCE.md) for simulation prerequisites, test commands, external archives, and known gaps. See [DATA_PROVENANCE.md](DATA_PROVENANCE.md) for data and rights requirements. The exact source hashes from both frozen protocols are retained. Do not edit frozen source to bypass preflight checks.

## Layout

- `src/fleets/`: simulator and dispatch implementation.
- `scripts/` and `tests/unit/`: original experimental programs and tests.
- `docs/`: engineering documentation and original protocols.
- `results/`: compact frozen and exploratory output tables and original manifests.
- `analysis/`: post hoc analyses, figures and seed-level first-round regret tables.
- `data/`: provenance manifests, empirical model and compact reports; no raw datasets or prepared graphs.
- `verification/`: original local test records, evidence archive index and release verification.
- `tools/`: new read-only compact-release checks.

## Main findings

In Study 2, modeled oracle and learned savings relative to time-only are 1.931% and 1.101% in Chicago; the corresponding Ann Arbor advantages are not established. Marginal reliability weighting at imposed 300 Wh/km error improves energy outcomes relative to unweighted energy dispatch in both networks but fails energy noninferiority relative to time-only. Exploratory time-conditioned calibration reduces first-round regret, without demonstrating fleet-level energy benefit. The primary workload is constructed, and the energy reference is nominal physics.

## Citation, access and license

The DOI, author metadata, funding, conflicts and release license must be confirmed before making this repository public. No DOI or author list has been fabricated. The software and evidence are not offered under an open-source license until the rights holders approve one. See `LICENSE_STATUS.md`. Full checkpoints and original archive checksums are listed in `verification/evidence_archives.json` for a separate archival deposit.
