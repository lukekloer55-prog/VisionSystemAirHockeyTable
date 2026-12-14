# Air hockey simulation and training

For the current reviewed release, start with [RELEASE_REVIEW.md](RELEASE_REVIEW.md).
It separates completed software verification from remaining learning and hardware
validation. The dated subsystem audit reports supersede older development notes.

The current trainer uses a shared 36-input, two-action PPO policy for movement,
puck approach, defense, controlled contact, shots, and self-play. It supports
CPU simulation and an experimental MJX/JAX backend with a planar contact proxy.
See [SKILLS_TRAINING.md](SKILLS_TRAINING.md) for manual training and
[AUTOMATIC_PROGRESSION.md](AUTOMATIC_PROGRESSION.md) for automatic skill progression.
This software does not send commands to real motors or use live camera pixels.

Launch the movement/self-play browser control panel with `uv run --extra train python training_ui.py`. It includes reward sliders, mode selection, start/resume, stop/save, model reuse and result downloads.

Automatic progression starts with nearby movement, then wider movement,
stationary/moving puck approach, defense, controlled contact, straight/bank shots,
and stop-and-return before self-play. Separate evaluation and prior-skill retention
checks determine promotion. Training reward or elapsed steps alone do not establish
readiness. See [ALL_SKILL_TEACHING.md](ALL_SKILL_TEACHING.md) for demonstration-assisted
learning and [HANDS_FREE_PROGRESSION.md](HANDS_FREE_PROGRESSION.md) for unattended use.

## Verify an installation

From the simulation folder, run the source/configuration and unit checks:

```bash
uv run --extra train python verify_project.py --output verification-report.json
```

Add `--integration` for isolated CPU learning/save/resume, transfer, parallel worker,
league, and factorial checks. Inside the prepared MJX environment, add
`--mjx-device gpu` for explicit MJX GPU integration checks. `--mjx-device cpu` tests
MJX on the CPU; it does not validate CUDA. Reports preserve failures and test output.
Native viewer interaction, long-run learning quality, and physical hardware require
separate validation. More worlds can improve throughput while also changing rollout
batch size and learning behavior; measure both speed and skill retention.

Stop/save training and back up complete run folders before replacing program files.
Keep `runs`, `.venv`, and `.venv-mjx`; restart the panel after updating source.
Geometry uses a 9.5-inch servo-axis setback. Masses, mounting height, contact response,
and controller gains remain simulation assumptions, not measured servo dynamics.

## Legacy rally trainer

The following `train_policy.py` workflow is the older, separate 25-input rally task.
It is not the automatic progression trainer. See TRAINING_SETUP.md for this workflow.

From the simulation repository folder:

```bash
uv run --extra train python check_training.py
uv run --extra train python train_policy.py --reward-ui --render --steps 300000
```

The second command opens a MuJoCo training window and a browser with reward sliders. Click **Apply at next batch** to change scoring. Output is saved in a new timestamped `runs/rally-...` folder printed in the terminal. No existing run is overwritten.

The full-rally task requires a new policy. Old 20-observation defender checkpoints cannot be resumed in this 25-observation task. Keep those files; they are not deleted.

For the original arm movement demonstration, see PLOTCLOCK_SETUP.md and run `uv run python plotclock_demo.py`. For the table/puck demonstration, run `uv run python table_demo.py`. Neither demo starts training.

This package does not modify the camera tracker or send real motor commands.


### Rename a saved run
Select a saved run in the training panel, enter its **Run display name** under Saved results, and click **Rename run**. The display name is saved in `run_details.json` and included in exported results. The folder name, checkpoints, model weights and background service paths stay unchanged.

To continue movement training in self-play, use **Use model in new run**, choose self-play and a new folder name, and start. The new run records the source training stage in its checkpoint history. Rename the new run to a descriptive name such as `Robot v1 - movement + self-play`. Existing runs do not gain retroactive history.


### Parallel CPU simulations and live demonstration
Set **Parallel CPU simulations** in the panel to 2 or 4 to start. Each spawned process owns an independent MuJoCo simulation, with distinct random seeds; their experience trains one PPO policy. Self-play candidates still train against the same frozen champion and are compared using paired, side-swapped matches. Match evaluation remains sequential.

Check **Show every simulation in its own live window** to open one native window per worker on the training desktop. Arrange these windows side by side. They show the actual training workers, not checkpoint replays. Workers pause during PPO updates and winner matches; a separate match window may open during evaluation. Closing any worker window requests a save and stops all workers.

For speed, leave the checkbox unchecked: no viewer is created and no frames are rendered. Stop/save and resume to switch rendering or worker count. The background service resumes the saved worker count and always omits rendering. `Watch saved model` is a separate optional replay.

CLI demonstration:
```bash
uv run --extra train python train_skills.py --mode movement --run-dir runs/new-arms-movement --num-envs 4 --render
```
After stopping, resume without rendering:
```bash
uv run --extra train python train_skills.py --mode movement --run-dir runs/new-arms-movement --resume --num-envs 4
```
Use a new run with the updated geometry; older-arm checkpoints are intentionally incompatible. The default without a worker setting is one worker (or the saved count on resume). `--rounds 0`, the default, runs until stopped. Counts are total experience across workers, not steps per worker. PPO collects full 256-step rollouts per worker, so checkpoint and round step limits can be rounded upward to that batch size. Stop requests can save partial progress earlier. Increasing workers also increases rollout batch size and changes optimization behavior; speed and learning improvement are not guaranteed to scale together.

Each worker uses one PyTorch CPU thread; the learner defaults to one thread. Compare the logged **Training throughput: ... total steps/s** for 1, 2 and 4 workers with rendering off. Startup, checkpoint writes and winner matches add overhead outside that measured learning-block rate. Leave CPU/memory headroom and avoid exceeding available logical CPUs. No GPU is required for these workers.


## Parallel league mode
The panel now offers **League - parallel candidates + older champions**. Separate candidates learn concurrently, then undergo frozen head-to-head and historical-opponent evaluation. Start with two candidates and two or four total simulations. Leave live windows unchecked for headless training. See [LEAGUE_TRAINING.md](LEAGUE_TRAINING.md) for promotion, checkpoint, archive and background-service behavior.


## Experimental MJX-JAX benchmark
See [MJX_BENCHMARK.md](MJX_BENCHMARK.md) for the physics-only benchmark. Actual GPU
training is a separate workflow documented in [MJX_TRAINING.md](MJX_TRAINING.md) and
[GPU_LEAGUE.md](GPU_LEAGUE.md). The GPU path uses a planar contact approximation;
CPU benchmark agreement does not establish hardware accuracy or CUDA performance.


## Whole-half movement targets
Movement target sampling uses the selected curriculum stage and the reachable arm
workspace. Boundary clearance, assembled elbow branch, joint limits, and the minimum
arm angle constrain the available targets. A full-table drawing does not establish
full mechanical reach. See [FRONT_CORNER_REACH.md](FRONT_CORNER_REACH.md) and
[NEAR_EDGE_APPROACH.md](NEAR_EDGE_APPROACH.md) for the reach and routing changes.


## GPU play and league
The shared GPU page supports movement, self-play tournaments and historical leagues. See GPU_LEAGUE.md for heroic champion rankings, --performance, and unattended Linux service setup. GPU game physics and CPU worlds use the experimental planar proxy.

## Tactical training update (2026-11-30)
See [TACTICAL_TRAINING.md](TACTICAL_TRAINING.md) for the original tactical update,
then [ALWAYS_GUIDED.md](ALWAYS_GUIDED.md) and [SOLO_TRAINING.md](SOLO_TRAINING.md) for
the current shared-guidance and solo-drill behavior. Older feature notes describe
their release at the time and should not override the current code or validation report.
