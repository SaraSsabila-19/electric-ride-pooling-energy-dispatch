# STEP 12J — Run metrics and outcome ledger

Implementation checkpoint, not a frozen experimental protocol.

`RunMetrics(vehicles, seed=..., config_fingerprint=...)` initializes a fresh empty
fleet at t=0. Register each arrived `RideRequest` exactly once. Runner supplies
actual pickup (end of boarding), dropoff (start of alighting), rejection,
executed motion (`EnergyPlant.step` result, not a proposal), stationary auxiliary
draw, and completed charging (`finish_charge` result). Split intervals whenever
occupancy changes. Call ledger pickup/dropoff alongside actual vehicle updates.
Intervals must not overlap on a vehicle; gaps are permitted but reported as
unaccounted vehicle seconds. Record zero-energy stationary intervals explicitly
if a later approved idle policy uses zero auxiliary energy. Runner must reconcile
all intervals before main campaigns. Incomplete charging sessions are not
represented: runner must finish sessions or implement explicit partial accounting.

`summary(horizon_s=..., final_vehicles=...)` verifies terminal battery and
onboard state against the ledger; `write_summary(path, ...)` writes a versioned
JSON record without overwriting a prior file. Only registered arrived requests
belong in the denominator (future demand excluded). Completed, rejected, onboard
and unpicked categories partition requests; wait distribution covers picked-up
requests and ride distribution covers completed requests. P95 uses nearest rank.
Pooling means positive recorded time sharing a vehicle, including stationary
intervals; pooling rate denominator is completed passengers. Passenger-km sums
occupancy times executed distance, including unfinished passengers. Vehicle-km
includes empty and charging travel. Zero denominators yield JSON null.

Energy in Wh: plant net demand = traction - regeneration before SOC clipping
+ auxiliary + signed residual. Actual battery net depletion = demand - unmet
energy deficit + battery overflow. Charging battery addition is separate from
net depletion; initial + charged - depleted = final battery energy. Grid energy
and charging loss are separate totals. Negative net depletion is allowed.
Reserve breach counts are interval-end observations, not unique incidents or
continuous risk durations. Initial below-reserve vehicles are also flagged.
A low depletion with deficits or unserved requests must not be interpreted as
beneficial. Report service and feasibility alongside energy. No choice of primary
outcome, service equivalence margin, or statistical protocol is frozen here.

`record_dispatch_round` records committed-round counts, maximum feasible matches
and feasible pairs. `record_prediction` records paired signed Wh estimates and
references with unique observation IDs; caller must supply matched scope and
use one defined sampling scheme per run. Bias = prediction - reference; MAE and
RMSE are in Wh. This does not create an oracle or automatically compute insertion
regret. Selected-route observations alone cannot establish counterfactual ranking
accuracy. Detailed candidate-level trace, oracle, provenance manifest and raw
per-request/per-segment export remain runner/experiment tasks. Summary aggregates
are not a full event log. No runtime timing or experimental data generated.

This patch replaces only the previous empty metrics.py, adds unit tests and
checkpoint documentation. No data or frozen reference edits. Runner integration,
mid-edge movement, and energy calibration remain pending.
