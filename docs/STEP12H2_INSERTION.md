# STEP 12H.2 — Passenger insertion and service feasibility

## Scope
Adds `src/fleets/dispatch/insertion.py` and 20 unit tests. This is a development milestone, not an approved experiment protocol or a simulation result. STEP12H1 is a prerequisite. Existing source files, datasets and frozen UGV reference are not replaced by this patch.

## Interface
- `RideRequest`: immutable node-based request, modeled arrival in seconds, explicit consent Boolean. One request represents one passenger. Historical matched status must not be used as consent.
- `evaluate_plan`: evaluates remaining stops at the current vehicle node and clock time, with a request registry and historical pickup times for onboard passengers. Returns timed stops, actual selected road segments, distance, remaining vehicle and aggregate passenger time, predicted energy and service violations.
- `enumerate_insertions`: inserts pickup then dropoff at all possible positions preserving the order of prior stops. Returns feasible candidates and increments versus the unchanged remaining plan. Does not apply the selected plan.
- `physics_edge_predictor`: adapter for STEP12G distance/grade predictor. Future deterministic predictor adapters can use the same callable interface. Predictions must be finite and must not mutate vehicle or plant state. The adapter does not invoke the plant.
- `InsertionCandidate.delta` plugs into STEP12H1 `score_insertion`.

## Provisional conventions (not frozen)
All legs use shortest travel time and consistent directed edge records. The simulated vehicle is at a node and not partway through an edge or dwell. Pickup time is the end of boarding; dropoff time is the beginning of alighting. Wait is measured from request arrival to pickup completion. Remaining passenger ride time includes time spent aboard during other passengers' dwell, excludes past onboard time; full ride-time feasibility includes past onboard time. Both factor and absolute extra-ride constraints must hold, based on direct shortest travel time without dwell. Nonconsenting passengers may use a vehicle sequentially, but may not share onboard occupancy. Energy includes predicted edge energy for the current passenger load plus auxiliary consumption during dwell. Signed predicted energy increments are permitted. No service limit, scientific weight, or fleet parameter is set by this patch. Zero-distance requests are supported technically, but demand preprocessing must decide whether to retain them.

## Limitations and next steps
The feasibility flag means passenger/route feasibility only, not battery or vehicle availability. SOC/reserve, charging, active vehicle status, committed motion and dwell, and cross-vehicle assignment checks belong to subsequent integration. A common reserve feasibility rule across comparison arms must be explicitly designed, rather than silently confounding prediction quality with candidate availability. Actual energy is not evaluated here. No oracle, learned predictor, matched-change placebo, tie-breaking, demand conversion, or runner is implemented. The exhaustive enumeration is quadratic in remaining stops and each candidate is evaluated from scratch; profile before optimization. If baseline route is unreachable, fail explicitly rather than subtract partial costs. No D1–D8 decisions are considered approved by these conventions.

## Apply on Ubuntu
From the project root, with the previous patch installed and virtual environment available:

```bash
cd ~/Fleets
source .venv/bin/activate
sha256sum -c STEP12H2_BASELINE_SHA256.txt
sha256sum -c STEP12H2_UPDATED_SHA256.txt
PYTHONPATH=src python -m unittest discover -s tests/unit -v
```
Expected: 158 tests, OK. Baseline manifest verifies the existing STEP12H1 files; update manifest verifies the three added files. The user must verify on the target machine before declaring local acceptance.
