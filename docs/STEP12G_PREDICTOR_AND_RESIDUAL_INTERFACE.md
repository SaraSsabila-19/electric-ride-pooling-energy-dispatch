# Fleets STEP 12G — Predictor and empirical-residual interface

## Status and scope

This milestone implements the dispatch-time predictor interface, a deliberately
simplified distance-plus-grade predictor, a reproducible residual sampler,
and an explicit battery-side residual input to `EnergyPlant`.

It does **not** fit or validate an eVED energy model. No eVED residual dataset
was included in the reviewed project package, so no empirical coefficients,
residuals, prediction errors, or model-accuracy claims are produced here.

## Predictor: `distance_grade_v1`

`DistanceGradePredictor` estimates one leg using:

- route distance;
- signed road grade;
- vehicle mass, including current or explicitly supplied passenger count;
- a configured constant reference speed;
- rolling resistance, aerodynamic drag, grade work, drivetrain efficiency,
  and auxiliary load.

The model assumes constant reference speed. It does not predict acceleration,
stop/start losses, regenerative braking, or battery-state changes. Missing
grade is treated as zero and is explicitly flagged in `EnergyPrediction`.

The reference speed is stored in `EnergyParams.predictor_reference_speed_mps`
(default 10.0 m/s as a provisional, configurable assumption). It must be
selected before an experiment and retained in the run configuration. It is not
claimed to be eVED-calibrated.

The predictor is independent of `EnergyPlant`: it returns a prediction object
and never changes vehicle SOC.

## Plant residual convention

`EnergyPlant.calculate_segment()` and `EnergyPlant.step()` accept an optional
`signed battery-side residual` named `residual_wh`:

`actualised plant battery energy = baseline modelled battery energy + residual_wh`

- Positive residual: measured energy is higher than baseline model energy.
- Negative residual: measured energy is lower than baseline model energy.
- Zero residual: exact baseline plant behaviour.

The result records `modelled_net_battery_energy_wh`, `residual_energy_wh`, and
`net_battery_energy_wh` separately. SOC limits, deficit, overflow, and reserve
breach are calculated using the residual-adjusted net energy.

Residuals are supplied by the simulation runner. The plant itself performs no
random sampling. Use the persistent named RNG stream from `FleetState`, for
example `fleet_state.rng("plant_residual")`, so draws are reproducible and
separate from demand and dispatch random streams.

## Empirical residual sampler

`EmpiricalResidualSampler.from_csv()` reads a prepared residual column, hashes
the exact input file, and records source ID, SHA-256, column, selected row
count, and optional group filter in `manifest()`. Sampling is uniform with
replacement. A scale factor can represent the planned 0x, 0.5x, 1x, and 2x
error arms.

The CSV must contain residuals produced by a documented, out-of-sample eVED
calibration/validation workflow. The residual definition, units, trip/segment
granularity, trip-type strata, train/test split, and any filtering must be
recorded by that upstream workflow. Do not apply a trip-total residual once
per road edge; the residual's granularity must match the point at which it is
injected into the plant. If the calibration produces trip-level residuals,
the future runner must apply them at trip/leg scope or allocate them using a
pre-specified method, not duplicate the full residual across segments.

`ZeroResidualModel` represents the perfect-information/no-residual control.
`EmpiricalResidualSampler` is the empirical-error interface. The included unit
tests use explicitly synthetic fixtures only; they verify plumbing and
reproducibility, not eVED calibration.

## Intended configuration usage

```python
predictor = build_predictor(
    config.energy.predictor_model,
    reference_speed_mps=config.energy.predictor_reference_speed_mps,
)

residual_model = build_residual_model(
    config.energy.error_model,
    residual_csv=prepared_residual_csv,
    value_column="residual_wh",
    source_id="eVED-heldout-residuals-v1",
)

residual_wh = residual_model.sample(
    fleet_state.rng("plant_residual"),
    scale=config.energy.error_scale,
)

result = plant.step(
    vehicle,
    distance_m=distance_m,
    duration_s=duration_s,
    speed_start_mps=speed_start_mps,
    speed_end_mps=speed_end_mps,
    grade=grade,
    residual_wh=residual_wh,
)
```

For `error_model="none"`, use `build_residual_model("none")` and the
zero-residual model. Do not pass a residual CSV to that model.

## Model identifiers

- Plant: `segment_work_v2` (already established in STEP 12F.6).
- Predictor: `distance_grade_v1`.
- Residual model: `none` or `empirical_eved_residual_v1`.
- Compatibility alias: predictor model name `physics` maps to
  `distance_grade_v1` for existing configurations.

## Validation performed in the isolated review copy

- Predictor distance/grade/load and input-validation tests.
- Predictor non-mutation test.
- Residual sign, scaling, sampling reproducibility, CSV hash and group-filter
  tests.
- Plant residual accounting and SOC-boundary tests.
- Legacy configuration loading and fingerprint compatibility tests.
- Full unit suite including the supplied 474-node UTP GraphML fixture.

The expected test count in the reviewed package is 128. The installer runs the
full unit suite in the user's actual project and treats any failure as a reason
to roll back the source changes.

## Not completed by this milestone

- eVED acquisition, licence review, cleaning, feature construction, model fit,
  held-out residual generation, or empirical validation;
- trip/segment residual granularity decision;
- simulation runner integration and residual sampling in live vehicle motion;
- any fleet simulation or experiment campaign.
