# UI, replay and operations review — December 14, 2026

This review covers the application layer of the simulation release. It is not evidence that a policy has learned every skill or that the physical robot is ready.

## Confirmed defects corrected

1. **Solo replay accessed an absent opponent.** The CPU replay viewer requested side 1 observations even when a solo drill has no second arm. Solo playback now predicts only the learner action. A real environment regression check exercises the corrected step.
2. **Frozen replay could copy the wrong checkpoint pointer.** A save occurring between snapshot selection and copying `CURRENT.json` could leave the replay pointing to a generation that was never copied. The frozen copy writes the pointer for the selected generation and retries if pruning removes its files.
3. **GPU export mixed generations.** Exports now derive the model and compatibility metadata from one captured committed snapshot. Older GPU runs without committed generations must be stopped before export.
4. **Replays could retain outdated physics or curriculum.** When a checkpoint's configuration changes, saved-policy replay recreates its reference environment. GPU replay loads the committed model and its matching settings together.
5. **A corrupt progression manifest prevented all progression status from loading.** Invalid manifests now produce visible error messages while healthy runs remain available. Non-object auxiliary JSON falls back to an empty record.
6. **Requests could leave the interface waiting indefinitely.** A shared request helper bounds both header and response-body waits, deduplicates concurrent status requests, and clears its timer after success or failure. A timeout explicitly says training may still be running and recommends checking status before retrying a command. It does not stop training.
7. **The stop-and-return drill was absent from manual selectors.** Both CPU and GPU selectors now expose all six full-play/solo choices.
8. **A separately launched factorial study could be missed by the active-trainer check.** Active nested study locks now block another trainer from launching through the dashboard.
9. **A service run-name prefix could match a different run.** Stop validates the complete `--run-dir` argument, so `model` cannot inadvertently match `model-old`.
10. **Factorial models omitted their physics-proxy flag.** Promoted models now preserve `planar_proxy=True`; study code fingerprints include the puck-avoidance and joint-travel dependencies.
11. **Disk-write errors could stop log draining.** Dashboard log collection keeps draining process output when logging fails, avoiding a blocked child pipe during a storage fault. This does not repair a failed disk or make checkpoints writable.
12. **Old-model warnings flooded the terminal during polling.** Status discovery suppresses repetitive compatibility warnings; explicit model loading continues to report them.

## Files reviewed

| Area | Reviewed files |
|---|---|
| Dashboard and reward API | `training_ui.py`, `reward_ui.py`, `training_panel.html`, `reward_panel.html` |
| GPU controls | `gpu_panel.py`, `gpu_panel.html` |
| Automatic progression controls | `progression_panel.py`, `progression_panel.html`, `progression_supervisor.py` |
| Services and telemetry | `operations_panel.py`, `operations_panel.html`, `training_service.py`, `performance.py` |
| Experiments | `factorial_panel.py`, `factorial_panel.html`, `factorial_training.py` |
| Replay and live viewing | `watch_skills.py`, `watch_hybrid.py`, `play_policy.py`, `replay_skill_example.py`, `live_training.py` |
| Supporting analysis | `latest_model.py`, `training_analysis.py`, new `panel_requests.js` |

The trainer and physics reviews are recorded separately. Reading a file does not imply that every possible execution path has been exercised.

## Verification performed

- **25 focused unit/integration checks passed:** `check_training_ui`, `check_release_ui`, `check_operations`, `check_unattended`, and `check_latest_model`.
- Actual loopback HTTP served five dashboard pages and their shared JavaScript. Token/origin restrictions, invalid names, reward submission and ZIP export were exercised.
- A concurrent-publication test verifies that a frozen replay keeps the selected model and pointer together. Export tests verify matching model/state aliases rather than merely checking archive names.
- A real solo environment took a replay step without requesting the missing opponent.
- All HTML inline scripts passed JavaScript syntax parsing. `node check_panel_requests.cjs` also checks simultaneous polling, independent response readers, a stalled response body, timer cleanup and recovery on the next request.
- `check_gpu_panel.py` passed launch/resume argument, discovery, reward-queue, stop/save and export checks.
- `check_factorial_training.py` completed a real 512-step CPU PPO experiment and six held-out evaluation cases, checkpoint promotion, and interrupted-job exclusion. Its GPU orchestration branch used CPU-backed test worlds; it was **not** CUDA validation.

## Remaining hardware checks

This pass did not interact with the native MuJoCo windows on the user's Linux desktop, execute actual Linux systemd/login persistence, or perform GPU training on the GTX 1070 Ti. Service command generation and ownership guards were tested with controlled substitutes. Actual restart after logout/reboot, graphical replay and CUDA throughput still require that PC. No week-long endurance or competition-level performance claim is made.
