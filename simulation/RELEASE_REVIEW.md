# Simulation release review — 14 December 2026

## Release status

This is a reviewed simulation **release candidate**, not a claim of complete curriculum convergence or physical-machine readiness. The audit covers the supplied simulation package. The local workspace is not a Git checkout, so no commit or remote push has been made. See the verification report and the subsystem audit documents for exact scope and results.

## Confirmed defects corrected

- Slow incoming pucks could be classified as an attack opportunity solely because their speed was below the attack threshold. Incoming direction and a stable control interval now govern the transition. Defense-only drills cannot enter setup/strike. The demonstrator follows the same defensive state.
- Interception selection assumed immediate travel at the estimated approach speed. It now incorporates the curriculum's paddle speed and acceleration limits. A reachable point is not necessarily reachable before a puck arrives; deadline misses remain visible.
- Motor commands could move their Cartesian setpoints farther than the planned speed allowed. A command-path displacement limit now applies across movement and game modes. Ordinary speed limiting is distinguished from geometric command rejection in the reward/diagnostics.
- Invalid paths exposed a distant target to the policy. They now expose a hold reference and an invalid-guidance flag. This does not override the learned policy or guarantee physical braking.
- The progression could require a PPO block even after accepted demonstrations produced a passing policy. It now subjects that policy directly to independent readiness and retention checks, preserving all success thresholds. STOP/resume preserves pending readiness work.
- Checkpoint export/replay could copy a pointer from a newer generation than the files being copied. Snapshot selection is now coherent; legacy exports without transactional snapshots require the writer to stop.
- Solo replay incorrectly expected an opponent model; replay also needs to refresh saved settings when changing checkpoints. Both paths are covered by regression tests.
- Browser polling could overlap or wait indefinitely. Bounded requests and retry behavior prevent one stalled request from permanently occupying the controls.
- Malformed pending reward requests and diagnostic files could terminate training or break the status endpoint. They are rejected/quarantined or ignored with diagnostic reporting.

The subsystem audit documents describe additional fixes and the specific tests. Geometry, measured motor ratings, goal definitions, and promotion thresholds were not relaxed to produce passing results.

## Behavioral evidence and limits

The original four seeded slow-defense reproductions now clear the puck, including seed 103, which previously exited the table. This is a **demonstrator** test, not a trained-policy success rate.

A fresh nearby policy previously passed 64/64 held-out evaluations. After 8,192 PPO steps it retained 32/32 successes, but after 16,384 steps it fell to 24/32. That is direct evidence that additional PPO does not necessarily improve an already successful policy. The new readiness path avoids forcing such updates before testing for promotion. Separate-seed evaluation and earlier-skill retention remain mandatory.

The all-stage audit collects 16 physical demonstration attempts per stage, retains only genuinely successful episodes, and replays an accepted example when available. A low demonstration yield is reported as a limitation, not converted into success. Collection, fitting, and learned-policy evaluation are distinct measurements. Later shooting and stop-return stages still require longer learning experiments; no end-to-end unattended completion is asserted.

The local machine supports CPU validation and JAX/MJX CPU checks. Actual CUDA throughput, 256-world GPU operation, Linux service persistence, camera calibration, and the user's saved training run require testing on the deployment PC. The simulator still uses provisional masses, damping, contact response, and servo-loop gains; nameplate torque/power are not a measured dynamic calibration.

## Completed software verification

- **185 unit/regression tests passed**, including actual local HTTP requests and both physical defense/controlled-return reproductions.
- **12 isolated CPU integration checks passed**, including real optimizer updates, checkpoint transfer, save/resume, league and factorial execution.
- **3 actual MJX/JAX CPU integration checks passed**, covering movement, game, and hybrid workers with save/resume.
- All inline HTML scripts and the shared request helper passed Node syntax/runtime checks.
- The separate vision package passed **18 offline tests**, including real OpenCV processing of synthetic BGR/BGRx pixels. Its report states the camera/hardware limits separately.

`VERIFICATION_CPU.json`, `VERIFICATION_MJX_CPU.json`, and `CACHE_VERIFICATION.json` contain machine-readable evidence. The command-cache optimization produced identical observation/reward hashes in five paired deterministic profiles. Profile timings were collected with concurrent verification running, so they are not an isolated throughput benchmark.

## Reproduce before pushing

From the updated simulation folder on the deployment PC:

```bash
uv sync --extra train
uv run --extra train python verify_project.py --integration --output verification-cpu.json
```

For the separately installed MJX environment:

```bash
.venv-mjx/bin/python verify_project.py --mjx-device gpu --output verification-gpu.json
```

These checks use temporary run folders. They do not train or overwrite the user's saved model. GPU compilation can take time; the verifier records failure/timeout rather than calling an unexecuted check a pass. Review the JSON output, not just the final command prompt. See `requirements-mjx-training.txt` and the GPU setup documentation if the environment is not already installed.

Stop and save existing training before replacing program files. Keep a backup of `runs/`. Extract the package into the repository's simulation directory, preserving run data and including the new shared JavaScript asset. Restart the dashboard after installation:

```bash
uv run --extra train python training_ui.py
```

Recognized prior progression snapshots are backed up before migration and have readiness remeasured. An unrecognized source/runtime mismatch is rejected rather than silently treated as equivalent training.

This package contains source and verification tooling, not a trained champion. Review `git status` and the code diff in the actual repository, run the checks there, and commit the verified source and reports. Do not commit virtual environments, temporary runs, or model archives unless deliberately managed as project assets.

## Why these verification methods

[Stable-Baselines3's RL guidance](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html) recommends separate evaluation, multiple runs, and quantitative experiments rather than assuming reward or more steps imply better behavior. [Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560) explains why seed variation and reproducible experimental reporting matter. Accordingly, this release reports task outcomes, physical failures, demonstrations and learned-policy tests separately. Passing unit tests establishes software contracts; it does not establish training convergence or real-hardware safety.

## Completed behavioral samples

| Stage | Accepted physical demonstrations / 16 | Replayed accepted example |
|---|---:|---|
| nearby | 16 | Yes |
| wider | 16 | Yes |
| approach | 16 | Yes |
| moving_approach | 16 | Yes |
| defense_slow | 14 | Yes |
| defense_fast | 12 | Yes |
| contact | 5 | Yes |
| contact_moving | 3 | Yes |
| straight | 4 | Yes |
| straight_moving | 1 | Yes |
| bank | 5 | Yes |
| bank_moving | 1 | Yes |
| control_return | 1 | Yes |

These counts reveal remaining shooting/stop-return weaknesses. They are not neural-policy scores. See `RELEASE_BEHAVIORAL_EVIDENCE.json` for rejection reasons.

Fresh nearby seeds 43 and 44 achieved 60/64 and 63/64 held-out successes. Seed43 passed independent readiness checks; seed44 was blocked for excessive overshoot on a separate set despite its high success rate. The earlier seed42 policy passed160/160 readiness evaluations. All reported nearby evaluations had zero arm/physics failures.
