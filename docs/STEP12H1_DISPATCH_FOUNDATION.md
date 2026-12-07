# STEP 12H.1 — Dispatch foundation

Date: 2026-12-03. Development checkpoint, not a frozen experimental protocol.

## Changes

- `RoadNetwork.route_segments(source, target, objective="time")` returns immutable edge records with the selected parallel edge key, length, time and grade. Missing or nonfinite elevation produces `None`. Existing APIs are preserved and retain their previous behavior; new insertion/motion code must consume the new edge records, not mix the older distance/time accessors. Tie selection follows graph insertion order; the runner must use a recorded graph and consistent tie policy. Grade uses the existing rise/edge-length convention; the physical interpretation of source lengths remains to be validated.
- `InsertionDelta` and `score_insertion` provide pure configurable scoring of feasible candidates. Scores are minimized. No energy calculation or SOC change occurs inside scoring.

## Provisional scoring interface

Let T = incremental remaining route time / time_ref_s; R = incremental aggregate remaining onboard passenger seconds / time_ref_s; E = incremental predicted net battery Wh / energy_ref_wh. Each increment compares the candidate plan against the same vehicle's baseline remaining plan. R includes the new rider and changed remaining onboard time for existing riders. This definition is a proposal for implementation; it must be approved before experiments. Pickup and dwell timing conventions will be specified in the insertion milestone.

| Configuration objective | Score | Constraints |
|---|---|---|
| time_only | beta*T | beta>0; alpha=beta_ride=0 |
| time_ride | beta*T + beta_ride*R | beta,beta_ride>0; alpha=0 |
| energy_weighted | beta*T + beta_ride*R + alpha*E | beta,alpha>0; beta_ride may be zero |
| energy_only | alpha*E | alpha>0; beta=beta_ride=0 |

Gamma must equal zero in this interface. SOC feasibility is separate from ranking and still needs implementation. The research outline specifies two distinct time_ride weight settings, the energy-weighted arm (alpha=1 in the outline), energy_only, time_only and a matched-change placebo. This checkpoint supports the deterministic scoring families only. It does not set any experimental weights, choose the energy-weighted arm's ride-time term, implement the matched-change placebo, or enforce a seeded tie-break rule. An eventual nested contrast with identical time and ride weights plus energy could isolate incremental energy information; its inclusion is a protocol decision.

## Independent verification

Baseline: 128 unit tests passed. Updated: 138 unit tests passed (10 added); Python environment in isolated review copy. Tests cover different parallel edges, missing grade, no-path cases, zero-length same-node routes, comparator score calculations, signed energy, bad input and a synthetic rank reversal. These tests are not experimental evidence. No end-to-end simulation was executed. No eVED data were acquired or fitted. The frozen UGV code and original datasets were not changed.

## Apply

Keep the original Fleets directory and ZIP backed up. Extract this overlay to a temporary directory and copy the included `src`, `tests` and `docs` files to the matching paths under the existing Fleets project root. Only `src/fleets/network.py` and `src/fleets/dispatch/objectives.py` replace existing source files; the test and this note are new. Do not replace whole directories. Baseline SHA-256 values in `BASELINE_SHA256.txt` identify the files from the uploaded archive; check against your local files before overwriting. If different, reconcile instead of overwriting.

From the Fleets project root with the existing Python environment activated:

Linux/macOS: `PYTHONPATH=src python -m unittest discover -s tests/unit -v`

PowerShell: `$env:PYTHONPATH = "src"; python -m unittest discover -s tests/unit -v`

Expected: 138 tests, OK, assuming the same original files and fixtures. The included log is the isolated review run, not a run on the user's own machine.

## Next checkpoint (proposed STEP 12H.2)

Implement request state and immutable candidate insertion evaluation with precedence, capacity, pooling consent, time windows, ride-time constraints, dwell, consistent edge records and shared reserve feasibility. Do not commit assignments until validation. The request and time definitions need to be documented. Then implement matched-change placebo, seeded tie-breaking and dispatch integration. Final D1–D8 choices and all scientific parameters remain subject to approval.
