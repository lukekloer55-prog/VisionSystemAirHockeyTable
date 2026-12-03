# Paddle trajectories and factorial experiments

Install the flat package into your existing simulation folder after stopping and saving training. Keep the runs folder. Restart `uv run --extra train python training_ui.py` and refresh the browser. This package extends the staged-play update.

## Timed paddle paths

Movement and game training both have Smooth paddle trajectory guidance (0 off / 1 on), enabled by default. Movement uses a timed path to its final target with zero terminal velocity; success still requires reaching and settling at that final target. Existing 36-input checkpoints can be loaded, but the target/velocity guidance now describes a timed path and requires further training. Keep the old checkpoint and train a separately named run for comparison.

The planner creates a cubic path from the current paddle state to the current stage target. Setup, interception, control and recovery paths approach with zero final paddle velocity; strike paths accelerate toward the requested contact/follow-through speed, limited by distance, speed and acceleration. Strike follow-through is committed; its stage deadline accommodates the planned path duration. Moving targets can trigger replanning outside the strike stage. The planner exposes position, target velocity and remaining arrival time in the existing observation features.

Blue points show the paddle path; a pink arrow shows desired paddle velocity. Green remains the puck prediction and orange the outgoing shot. The viewer reports stage, desired paddle speed and arrival time. Live sampled viewers receive the trainer's path rather than reconstructing a different plan.

New position/velocity tracking costs are integrated per simulated second. There is no bonus for visiting individual points or looping through them. Existing contact, shot, goal, defensive and failure rewards remain active. The analysis panel includes mean trajectory position/velocity errors and the new reward contributions.

The complete cubic curve is bounded by Cartesian speed/acceleration limits. Seventeen sampled positions are checked against table boundaries and inverse-kinematics travel/angle restrictions. Sampled motor motion can lengthen the trajectory to respect configured command slew. If a valid path cannot be formed, the existing tactical guidance remains available and the trajectory receives no tracking reward. An infeasible interception arrival is flagged instead of overriding speed limits.

These are simulation guidance limits, not a certified inverse-dynamics or collision-avoidance controller. Sample checks do not prove continuous joint feasibility. Actual motor torque/power limits remain enforced by the simulator; the planner cannot promise that a real servo will track a requested path. Defaults are simulation tuning values, not newly measured motor specifications.

## Full factorial studies

Click **Full factorial experiments** at the top of either training page. Select a saved starting model and choose a study name. Default design:

- Trajectory position cost: 0.5 / 2.0.
- Planned outgoing puck speed: 0.8 / 1.5 m/s (this is NOT guaranteed paddle contact speed).
- Shot-alignment reward: 0.5 / 2.0.
- Three training seeds: 8 combinations x 3 = 24 runs.
- 262,144 training steps per run: 6,291,456 steps total.
- Ten evaluation episodes per case: 60 per run, 1,440 total.

All jobs start from an immutable copy of the same weights and optimizer state. Training settings and physical servo settings come from that source checkpoint, except the tested factors and balanced solo drill mixture. Keep trajectory guidance enabled in the source when testing its tracking costs. Training worlds must be divisible by four so defense, straight, bank and hit-angle drills are equally represented. Budgets must be divisible by 128 x world count; no silently rounded training budgets are compared.

Study execution order is randomized reproducibly. Every combination uses the same training-seed set. Jobs run sequentially in isolated processes; GPU jobs use MJX physics and CPU PPO, CPU jobs use CPU physics/PPO. Stop other training first. Compilation time is included in wall time but does not reduce the step budget.

Evaluation disables learning and uses fixed guidance/settings and fixed held-out launch seeds, independent of the tested training rewards. Six cases: defense, stationary straight shots, moving straight shots, stationary banks, moving banks, and hit-angle shots. This measures transfer to a common guided test suite; it is not a full opponent league championship. Reports include balanced success, failures, contact rates, shot speed/angle, interception error and outcomes. Evaluation has a 30-simulated-second guard per attempt, counted as a failed attempt if reached; it does not change first-to-seven league rules.

The report ranks combinations by mean balanced success, with failures as the tie-breaker. It shows seed variability, main effects (high minus low), and pairwise interaction contrasts. Effect/ranking values are on success rate, not raw training reward. A complete design with at least three seeds and a uniquely highest mean success rate can suggest settings for further validation; tied results do not produce a recommendation. rankings from unfinished studies are provisional. Seed ranges are descriptive, not confidence intervals. Small experiments cannot establish statistically significant improvements; validate promising settings on additional seeds and real league games.

Stop study preserves completed jobs. Interrupted jobs restart from the baseline on resume, ensuring every scored job gets the full budget. Code, baseline or runtime changes require a new study. Study settings are frozen; do not manually edit study.json. A failed job stops the study and its error appears in Study output. Completed results are in `runs/experiments/STUDY/report.json`; individual jobs retain detailed result.json and model checkpoints.

Use **Copy checkpoint to training runs** to select a completed replicate explicitly. It becomes available in the normal Start from trained model selector, without overwriting old models. The experiment does not automatically replace your model or apply reward settings.

## Command line alternative

From the simulation folder, after installing GPU dependencies:

```sh
.venv-mjx/bin/python factorial_training.py --study runs/experiments/trajectory-study --source runs/YOUR_SAVED_RUN --config factorial_example.json
```

Resume the same study (do not provide --source again):

```sh
.venv-mjx/bin/python factorial_training.py --study runs/experiments/trajectory-study
```

For CPU execution, set backend to cpu and worlds to 4 in a copy of the example config and use `uv run --extra train python` instead. The web page also supports this choice.

## Validation

Tests cover curve endpoints and derivative bounds, strike acceleration, workspace rejection/replanning, observation compatibility, full factorial balance, validation, synthetic main/interaction effects and partial-result protection. A real CPU PPO smoke trial trains exactly 512 steps, evaluates all six cases, exports a usable checkpoint, and excludes interrupted jobs. Coordinator and request-handler checks cover completed-job resume, integrity guards, state/stop and path validation. The exported checkpoint also resumes in the normal CPU trainer. GPU adapter orchestration is checked with CPU-backed test worlds. Existing game/league and GPU-panel checks remain passing. Target-PC CUDA execution, rendered browser layout and long-run improvement are not claimed by these checks.
