# STEP 14 — Stop-to-stop motion dynamics (engineering checkpoint)

## Scope
The original `RoadNetwork` constant-speed mode remains the default and retains
STEP 13 behavior. New `fleets.motion.StopToStopNetwork` is opt-in. All edges begin
and end at rest in this mode; this is a deliberate conservative engineering
fixture, **not a calibrated urban traffic or driving model**. It must not be
used to infer city-scale energy savings without refining/validating stop
frequency and driving profiles. The network graph, energy plant, predictor,
configuration, and frozen references are unchanged.

## Model
For edge distance L, speed cap V, acceleration a and braking magnitude b:

- peak speed = min(V, sqrt(2L/(1/a + 1/b)))
- acceleration time = peak/a; braking time = peak/b
- cruise distance = max(0, L - peak^2*(1/a + 1/b)/2)
- cruise time = cruise distance / peak speed (zero for triangular profiles)
- total travel time = sum of the three phase durations.

Routing weights, insertion timing, ride-time feasibility and runner execution
use the same travel time for the same selected directed edge, including parallel
edges. A fixed phase-aligned integration grid (maximum 1 second by default)
uses exact constant-acceleration kinematics for each slice. The plant sees
endpoint speeds, distance, time, grade and current load; it accounts for traction,
kinetic work, auxiliary loads, regeneration, power limits and SOC clipping.
Energy and time are recorded slice-by-slice; partial horizon movement uses the
actual distance reached, not a time-proportional approximation. Predictions are
compared with aggregate modeled net demand for a complete edge, not each slice.
The dispatch predictor remains independent and deliberately omits kinetics.

## Use
```python
from fleets.motion import StopToStopNetwork
network = StopToStopNetwork(graph, accel_mps2=config.vehicle.accel_max,
                            brake_mps2=config.vehicle.brake_max, max_step_s=1.0)
# Pass network to the existing run_simulation function.
```
The runner rejects inconsistent acceleration or brake parameters. For GraphML,
load via `RoadNetwork.from_graphml` then pass its graph and default speed to
`StopToStopNetwork`. Do not mutate the graph or timing parameters during a run.
Run summaries include `runner_model` and explicit `motion_policy`; the existing
config fingerprint by itself does not identify this opt-in network or integration
step. Archive those fields and network input hashes with any future experiment.

## Verification
20 new tests exercise analytic triangular/trapezoidal profiles, asymmetric
acceleration, kinematic continuity, parallel edges, prefix integration,
service feasibility, partial braking, regeneration on/off, power limits,
full battery ledger, numerical refinement, reproducibility and legacy behavior.
The 246 prior tests and the 13 STEP 13 smoke scenarios are retained.

## Remaining limitations
- Every graph node is treated as a full stop. Real roads require calibrated
  stop locations/speed profiles and treatment of non-stop intermediate nodes.
- Prescribed accelerations do not model traction-power limits, traffic,
  interactions, weather or a controller. The plant's average-power clipping
  per slice approximates instantaneous limits; convergence under realistic
  clipping must be checked. Reserve-breach step counts depend on step size.
- Existing distance-based common reserve screening is provisional and may
  underestimate acceleration energy. Actual deficits fail the run closed.
- Mid-edge rerouting, nonzero empirical residuals, oracle, controlled predictor
  error, and random placebo are not introduced here. eVED calibration and
  Chicago integration remain pending. No parameters are protocol-approved.
- Existing STEP 13 outputs remain engineering fixtures, not evidence of
  real-world energy savings. The new synthetic regeneration fixture likewise
  is not a research result.
