# STEP 16 — matched eligible dispatch-round changes

Status: engineering implementation, provisional protocol choice. No empirical rate
or scientific weights are selected here. Hungarian only; the separate Greedy
robustness arm is not supported by this placebo.

## Mechanism

- Use the same baseline `time_ride` dispatch parameters, candidate enumeration,
  common reserve screen, stable vehicle/request ordering and tie seed as normal
  dispatch. The catalog retains all feasible insertion options for each pair.
- A decision is the entire round mapping from request to vehicle and ordered
  remaining stop plan. A change means at least one request's assignment or
  ordered stop plan differs (including matched/unmatched changes).
- Eligible round: at least one different maximum-cardinality plan exists.
  Random independent candidate priorities define a Hungarian proposal. If it
  equals the baseline, exclude a baseline plan, one at a time in seeded random
  order, and solve again. Any distinct maximum-cardinality plan must omit at
  least one baseline plan, so this also detects whether an alternative exists.
  The sampler is NOT uniform over matchings. It is independent of energy ranking
  scores and can change the identities of served requests while preserving
  cardinality in the current round. It is not designed to match detour or
  objective-regret distributions.
- Calibration: execute only baseline decisions; on the identical candidate
  catalog compute a shadow energy objective using the same tie ordering.
  Estimate p = energy-changed eligible rounds / all eligible rounds. The shadow
  is never committed. `calibration_probability` pools counts, rejects no eligible
  rounds or mixed policy identities. Calibration runs must be independent of main
  evaluation seeds. Determine target arm, scenario strata, weighting and seeds in
  the protocol; never fit p on main experiment outcomes.
- Application: use frozen p and a nonempty calibration artifact ID; no shadow
  energy objective is accepted in application mode. Change with probability p
  conditional on eligibility, using a separate seed stream. Actual realized
  frequency is stochastic and may differ from the pilot; report eligibility and
  realized change rates. The ID is a caller-supplied provenance label, not a
  verified artifact hash. Archive the calibration counts and input hashes.
- This matches expected **round-level** change frequency, not number of changed
  requests, actual completed passengers, or cross-trajectory change frequency.
  Closed-loop placebo states diverge; service and energy outcomes must be
  compared separately. Report changed-request counts as a diagnostic. A common
  candidate feasibility screen is not proof of real battery safety.

## API

Keep the baseline RunConfig.dispatch objective as `time_ride` and algorithm as
`hungarian`. Choose the comparison energy arm and information policy explicitly.

```python
from fleets.dispatch.placebo import PlaceboPolicy, calibration_probability
# Calibration-only runs on fresh, independent pilot states:
cal = PlaceboPolicy('calibrate', target_dispatch=energy_dispatch_params)
# run_simulation(..., information_policy=target_information, placebo_policy=cal)
p = calibration_probability(calibration_run_summaries)
# Main placebo runs with a frozen artifact identifier:
control = PlaceboPolicy('apply', p, 'your-frozen-calibration-artifact-id')
# run_simulation(..., placebo_policy=control)
```

Summary fields: `placebo_policy`, `placebo_baseline_dispatch`,
`placebo_fingerprint`, `placebo_diagnostics` (rounds, eligible_rounds,
energy_changed_rounds, placebo_changed_rounds, changed_requests,
eligible_change_rate). Optional traces include `placebo_round` records.
The policy fingerprint includes baseline config, information policy and placebo
metadata but is not a complete input/network manifest. Legacy mode omits all
these fields and retains the existing behavior. Assignment scores remain baseline
objective scores, not the random selection priorities.

## Verification and open limitations

Run `PYTHONPATH=src python -m unittest discover -s tests/unit -q` and
`PYTHONPATH=src python scripts/step13_smoke.py`. Tests include unique feasible
plans, multi-vehicle matching cycles, same-pair route changes, common-filter
constraints, maximum cardinality, deterministic replay, independence of ranking
prediction errors, zero/one probabilities, approximate gate frequency and
calibration-only execution. Synthetic results are not research evidence.

The number of exclusion solves can grow with round size; profile on city-scale
candidate sets. Baseline and target may still differ in service weights if the
caller supplies them; the primary scientific comparator must be approved.
This checkpoint does not implement eVED acquisition, empirical plant residuals,
trained predictors, city-scale motion refinement, or protocol freezing.
