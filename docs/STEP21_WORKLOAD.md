# STEP 21 workload and profiling audit

Development only. No authorization for a confirmatory campaign. The prior four 1,000-request/100-vehicle trials reached 900-second caps. The 100/25 trials completed on both road networks. The event runner attempts dispatch at every event when pending requests and eligible vehicles coexist; high route-cache hit rates do not establish where CPU time is spent. Profile before changing the implementation.

## Design
- Verify prior scale, preparation, Chicago and learned-model artifacts. Reuse the verified first Chicago window and its existing synthetic Ann Arbor counterpart. Retain seed 21203 from the scale experiment; these are not independent pilot seeds.
- Profile the time-plus-ride-time 1,000/100 configuration on each network, for 15 seconds maximum per profile. Record partial function call counts and self/cumulative times, not partial scientific outcomes. Profiling overhead means these times cannot be compared with unprofiled runs.
- Compare demand/fleet ratios 4 (200/50 and 400/100) and 10 (200/20 and 400/40) on each network. Use unchanged time-plus-ride-time and oracle energy-weighted arms, unchanged 90-minute horizon, and existing 4 stations. The larger case in each ratio is launched only if both smaller jobs complete within 30 seconds each. Gate on computational completion and runtime, never energy or service outcomes. Each run has a 60-second nominal cap. At most 16 unprofiled runs and two profiles; nominal capped simulation workload 990 seconds, excluding initialization, integrity checks and reporting. Wall time depends on platform. A job can be interrupted by SIGALRM; only completed jobs contribute scientific outcomes.
- No core simulator changes. No data download, new dependency or full backup. Reuse original demand sampling, routing, predictor and SOC/service audits. No new calibration or held-out model tuning. Ann Arbor remains synthetic demand. Constant speed and deterministic plant limitations remain.
- The workload is one development seed, and scale changes may change service load. Do not select a scale based on favorable energy findings. Use runtime, coverage and operational feasibility to propose a scale, and approve/freeze it before a new paired sizing pilot. Profile hotspots are a basis for further exact optimization, not proof of the entire large-run bottleneck.

## Output
`results/step21/workload/` contains design, bounded per-job checkpoints, workload report, and manifest. The manifest binds all result files; the design binds simulator sources, upstream scale manifest, networks, model and dependency versions. Verified checkpoints resume without replay. Timeouts report unknown outcomes. The minimum free-space guard is 2 GiB. No changes to STEP 19/20/21 previous output directories.

## Command
`PYTHONPATH=src python scripts/test_step21_workload.py`
`PYTHONPATH=src python scripts/step21_workload.py`
