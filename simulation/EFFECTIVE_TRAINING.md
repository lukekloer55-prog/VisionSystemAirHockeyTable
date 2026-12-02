# Training drills and diagnostics

Stop/save, replace program files (retain runs and Python environments), restart
training_ui.py and refresh the browser. Existing checkpoints remain usable; no
observation/action dimensions or servo physics changed. Existing runs retain
full-half/full-play practice unless you explicitly change the new controls.

## Movement
Choose Movement, then Movement stage in Training rewards:
1 Nearby reachable targets (within 18 cm of the starting paddle).
2 Wider reachable targets (within 40 cm).
0 Full own half (original target distribution, including unreachable regions).
Apply rewards for a saved run; start a new run to use settings immediately.
Stages are selected manually, not automatically promoted. Practice until target
successes dominate timeouts/failures before widening the target distribution.
The last two stages should be judged across several batches, not one lucky run.

Braking penalty applies within 15 cm of the target and increases with squared
excess speed above target_speed_limit_m_s. It is time-scaled and capped at 5 m/s
excess speed for numerical robustness. Settling earns a small time-scaled reward
only inside the target tolerance and below the speed limit. The main reach reward
still requires holding there for target_hold_seconds. Both strengths are editable.

## Game practice
Use Self-play and choose Practice under Training rewards:
1 Defense: puck starts across the center, moving towards your goal. Start at
0.4 m/s and increase Defense drill incoming puck speed as blocking improves.
2 Straight shots: stationary puck on your half, direct-shot-only advice.
3 Bank shots: stationary puck on your half, side-bank-only advice.
0 Full play: normal balanced serves and unrestricted shot planning.
Shot drills automatically supply tactical observations and alignment rewards.
These settings are now solo drills with no opponent; see SOLO_TRAINING.md for updated launch and success rules.
These drills change serves/advice, not actions: the learner must execute the shot.
League and self-play evaluation use ordinary serves and unrestricted shot planning.
League games remain first to seven actual goals without a rally clock.
Changes to game rewards/practice apply at the existing competition boundary.

## Why episodes end
Both dashboards show counts for up to 500 recent finished training episodes per
active optimizer: target_reached, goal_scored, goal_conceded, timeout, table_exit,
linkage_separation, invalid_physics, escape. GPU and CPU worlds contribute to the
same optimizer counts. Concurrent CPU league optimizers have separate files;
counts are combined, not overwritten. Updates every five seconds and on training
batch completion. Entries expire after two minutes without updates. Counts are
training outcomes, not league win rates. When both arms fail, the first reported
failure is used. Center crossing remains a penalty, never a reset by itself.

## Full-training GPU throughput benchmark
Stop other training and close live viewers. In simulation, run:

.venv-mjx/bin/python benchmark_training.py --gpu-counts 64 128 256 --cpu-counts 0 4

Each configuration runs in a fresh process, compiles/warms up for one rollout,
then measures two complete PPO rollouts and updates. It saves training-benchmark.json
and prints the fastest successful configuration. This can take several minutes
per configuration. It never loads or changes saved models. Set the winning counts
in the webpage and compare throughput again on your actual run. This is a short
benchmark, not a stability/thermal endurance test or a guarantee of learning speed.
The default measures movement; --mode game includes two-arm game physics but uses
an idle opponent, so it underestimates full self-play opponent-inference costs.
It uses the nameplate profile and full joint travel, a fresh 64x64 policy, 256-step
rollouts, five PPO epochs. A different saved policy/profile can rank differently.

Validation: targeted rewards/drills/backward-compatible controls/diagnostics tests,
existing center-crossing/skills/first-to-seven tests and GPU panel API checks.
CUDA hardware throughput has not been measured in this Windows workspace.
