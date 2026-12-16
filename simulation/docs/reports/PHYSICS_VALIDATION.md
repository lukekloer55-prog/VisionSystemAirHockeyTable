# Physics and installation audit — 2026-12-14

This review covers the simulation package, not the separate camera tracker or
motor-control firmware. A software regression pass is not a physical validation
or a guarantee of reinforcement-learning convergence.

## Reviewed implementation

| Component | Files reviewed | Contract checked |
|---|---|---|
| Table and arm geometry | `table_demo.py`, `plotclock_demo.py`, `plotclock_geometry.json` | Inch-to-metre conversion, fixed assembled elbow branch, closed tips, direct-drive torque units |
| Legacy rally environment | `airhockey_env.py`, `check_training.py` | Gymnasium reset/step, physical contacts/goals, reward event budget, termination vs truncation |
| Actuation and command screening | `servo_profile.py`, `servo_nameplate.json`, `command_guard.py`, `joint_travel.py`, `transfer_profile.py` | Torque/power/RPM limits, continued braking above rated speed, command interpolation, actor rescaling on travel changes |
| Tactical geometry | `tactics.py` | Constant-velocity side-rail reflections, goal-mouth clearance, predicted intercept reachability |
| League scoring | `league_game.py`, `league_names.py` | Goal-only first-to-seven scoring, alternating player sides, persisted score and completed-rally counter |
| Metrics | `episode_diagnostics.py`, `rally_metrics.py` | Per-episode outcomes, bounded recent measurements, stale-record handling |
| Example bootstrap | `teach_bootstrap.py` | Only verified demonstration samples, candidate compared to initial policy, separate audit seeds, cancellation leaves original policy |
| Benchmarks and installation | `benchmark_mjx.py`, `benchmark_training.py`, `pyproject.toml`, `requirements-mjx-*.txt` | Explicit device selection, warm-up excluded from timed throughput, separate physics-only versus full-training measurement |

The automated inventory parses every top-level Python, JSON, and TOML file.
Source parsing does not replace review of dynamic behavior. UI, progression,
policy/checkpoint transactions, and shared motion planning have separate audit
coverage in the release report.

## Confirmed measurements and assumptions

The servo axes are 18 inches apart; proximal links are 23 inches, distal links
about 28.0487 inches. The current axis setback is **9.5 inches**, composed of
9 inches behind the base face plus a 0.5-inch pivot offset. The proposed 8.3-inch
diagram has not been adopted as a measured change.

The nameplate profile caps simulated torque at 2.39 N·m and mechanical power at
750 W. The rated-speed approximation is 3000 RPM; acceleration in the direction
of motion is inhibited at that limit while braking remains possible. Kp 25,
Kd 0.4, and an 8 rad/s command slew are tuning assumptions. They are not measured
closed-loop servo response. Link/puck/paddle masses, rotor inertia, elevated arm
height, frictionless contacts, and contact damping also need physical calibration.

The original MuJoCo path uses cylinders for puck/paddle contact. MJX training uses
same-radius coplanar spheres and one-dimensional frictionless contact while
retaining body masses/inertias. Short CPU comparisons check this approximation;
they do not prove agreement for all impacts or on a different GPU solver.

## Verification already exercised during this audit

- Ten-second table rollout: finite state, contained puck, rail contact.
- Twelve-second arm rollout: moving target, closed linkage, tracking and torque cap.
- Legacy rally regression: Gymnasium API, deterministic reset, 600 random-action
  steps, actual contact, both goal openings, escapes, repeat-hit budget, timeout.
- Static joint-travel scan and actor rescaling preserve physical command scale.
- Native/proxy CPU rail and paddle contacts compare within the existing tolerance.
- Spawned CPU workers use independent seeded targets and close their child processes.
- New actuator-contract tests check all caps, braking, physical actuator ranges,
  measured dimensions, and rejection of invalid settings.
- New diagnostics tests ensure malformed per-process JSON does not freeze dashboard
  summaries; invalid records are ignored while valid records remain visible.

Use the JSON output from `verify_project.py` for exact final test counts and
failures. The verifier's integration tests disable optional demonstration fitting
to isolate import/save/coordinator behavior; dedicated learning experiments test
demonstration quality separately.

## Remaining verification boundaries

CUDA execution and throughput require the target Linux GPU PC. Native viewer
interaction requires a display. Long-run stage promotion and retention require
multi-seed policy evaluation; an untrained random-policy smoke test or successful
teacher does not show that the learned policy can perform that skill. No result
in this document certifies real motor operation or full-table mechanical reach.
