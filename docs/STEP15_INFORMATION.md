# STEP 15 — Energy information interventions (engineering checkpoint)

The runner accepts an optional `information_policy=InformationPolicy(...)`.
Without it, STEP 14 behavior is unchanged. With it, the ranking function
(and executed-full-edge prediction diagnostics) uses one of the following:

- `InformationPolicy('physics')`: existing distance/grade predictor, which
  still has not been trained or calibrated on eVED.
- `InformationPolicy('oracle')`: deterministic model oracle. A separate,
  non-mutating evaluation of the plant for the candidate edge, its hypothetical
  passenger load and the same prescribed motion profile returns net demand
  before SOC clipping. This is not perfect knowledge of actual real-world
  consumption or of realized fleet-level outcomes. Dwell energy remains exact.
- `InformationPolicy('degraded_oracle', sigma_wh_per_km=100)`: oracle plus
  signed error `sigma_wh_per_km * distance_km * Z`, where Z is a fixed standard
  normal draw keyed by the run seed, directed edge endpoints, parallel-edge
  key and passenger load. Error scales use the same underlying draw; repeat
  evaluations and route insertions do not consume random draws. Zero scale
  exactly reproduces the oracle's estimates. Integer/string node IDs and
  integer/string/None edge keys are supported in the nonzero error mode.

The field models persistent edge/load errors, not independent trip noise.
It is deliberately provisional and not calibrated. Sigma is an error-field
parameter in Wh/km, not an observed MAE, RMSE or percentage threshold. Signed
predictions (including negative values) are retained. An extremely large error
can produce implausible negative values and is useful only for stress tests.
The plant, reserve screening, charging policy, route choice and service
constraints are not altered by the intervention. Changed rankings can naturally
change later vehicle states and candidate sets. Nonzero plant residuals remain
unsupported in the runner. Oracle evaluation shares the plant equations by
design; the ordinary physics/ML predictor must remain independent. The oracle
ignores SOC clipping and uses a hypothetical vehicle; therefore zero error
means exact modeled net demand, not exact usable battery depletion near a full
battery. The common reserve policy remains distance-based.

Example:

```python
from fleets.energy.information import InformationPolicy
from fleets.runner import run_simulation
# Reconstruct initial fleet independently for every run.
result = run_simulation(config, fleet, network, requests,
    horizon_s=horizon, stations=stations, charging_policy=charging_policy,
    information_policy=InformationPolicy('degraded_oracle', 100.0), trace=True)
```

Opt-in summaries include `information_policy` and `information_fingerprint`
(the config fingerprint plus policy metadata). This is not a full run identity;
archive graph, motion parameters, stations, request inputs and code hashes too.
Prediction errors are matched to **executed complete edges** and pre-clipping
net demand. This is useful for checking integration but is policy-dependent
and not sufficient for fair predictor evaluation. A fixed held-out candidate
panel, incremental plan-level error/ranking regret, and independent eVED
validation are required before interpreting a prediction-error threshold.
No error levels, service margins or objective weights are protocol-approved.

## Verification
14 new tests cover validation, oracle equality for both motion modes,
hypothetical load, signed downhill energy, nonmutation, deterministic keys,
paired error scales, RNG isolation, zero-error equivalence, time-control
invariance, replay, backward compatibility, rejection of nonzero plant
residuals and ranking reversal under stress. Total: 280 tests, plus the 13
legacy smoke scenarios. Example engineering fixture at seed 123, dynamic
motion, hill graph, energy-weighted objective:

| mode | sigma Wh/km | selected vehicle | executed edge MAE Wh | fleet net depletion Wh |
|---|---:|---|---:|---:|
| physics | 0 | B | 8.7511 | 92.4798 |
| oracle | 0 | B | 0 | 92.4798 |
| degraded oracle | 100 | B | 43.4555 | 92.4798 |
| degraded oracle | 1000 | A | 360.4170 | 218.0168 |

This is a constructed engineering fixture, not a measured threshold or a
research result. The stop-at-every-node motion approximation, lack of empirical
plant residual integration, placebo, eVED and Chicago demand/network work
remain pending. No frozen UGV references or datasets were modified.
