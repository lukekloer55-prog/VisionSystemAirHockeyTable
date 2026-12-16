# Successful demonstrations and progressive speed

This update adds verified simulation demonstrations to movement, puck approach,
defence, controlled contact, straight shots, bank shots, self-play and league
training. Automatic progression coordinates teaching, PPO practice, independent
tests, speed increases and retention checks. Demonstrations are numeric state/action
sequences, not screenshots that the policy must interpret.

## Install on the training PC

1. Stop and save training, then stop the training UI server in its terminal.
2. Keep a backup of the simulation directory and saved runs.
3. Extract `plotclock-all-skills-teaching.zip` **into the existing simulation
   directory**, replacing the program files. The ZIP has a flat layout; it does
   not contain your models, environments or CAD assets. Preserve those files.
4. Restart from that directory:

   ```sh
   cd ~/robotics/airhockey-sim/simulation
   uv run --extra train python training_ui.py
   ```

5. Open Automatic progression. Leave successful demonstrations and adaptive speed
   enabled. Resume a compatible saved progression or start a new one.

This is a downloadable update, not a Git push. `git pull` alone cannot install it.
Recognized prior progression versions are backed up before migration and remeasured.
Unrecognized code/runtime/geometry changes still require investigation; compatibility
checks are not bypassed. An older completed progression receives the new stop-and-return
stage before handing off to a separately named self-play run.

## What the learner does

For each automatic skill/speed level, a geometric simulation teacher attempts actual
episodes under the same actuator physics and command guards. Only physically successful
episodes become examples. Failures, timeouts, excessive blocked commands and insufficient
outgoing shot speed are rejected. Controlled-angle contact must satisfy the contact task;
an accidental goal does not substitute for it.

The actor learns the successful motor commands by supervised imitation, then continues
PPO practice. Later collection rounds include short learner-controlled prefixes followed
by successful teacher recoveries. Earlier examples are mixed in to reduce forgetting.
An independent comparison must show improvement before replacing the saved policy, and
earlier skills must remain acceptable. A rejected or interrupted teaching trial preserves
the committed model. No teacher controls the policy during evaluation.

Some first-round moving-shot and stop-return examples use slower incoming pucks to provide
foundation skills. This is recorded in each example. PPO and promotion tests retain the
configured task distribution. If no good examples are found, the trainer reports that
and continues PPO; it never relabels a failed demonstration as success.

New manual movement, solo, self-play and league runs also attempt teaching once. Manual
resumes preserve their policy and skip repeating this bootstrap. The command-line option
`--no-teach-examples` disables it. Automatic progression manages the speed ladder;
standalone manual training retains the speed settings selected by the user.

## Speed progression

Default levels are:

| Level | Planned paddle speed cap | Planned acceleration cap |
| --- | --- | --- |
| Initial | 0.65 m/s | 1.5 m/s² |
| Intermediate | 1.075 m/s | 2.75 m/s² |
| Final | 1.5 m/s | 4.0 m/s² |

The UI exposes the final caps. Each level requires repeated passing checks and a fresh-seed
audit before the next increase. Accuracy, settling time, arm-failure limits and overshoot
checks do not loosen. Baselines reset when difficulty changes, avoiding comparisons of
different speed levels. Moving-shot incoming speeds also increase with the level.

Movement rewards include a bounded bonus for faster **successful, settled** arrivals.
Fast misses do not receive that bonus. Physical torque, power, joint and command limits
remain enforced; a planned speed cap is not a guarantee of actual speed. Raising it can
increase overshoot and completion time. A level that fails its audit must continue learning.

## Stop, control, then return

The added final drill requires three events: touch an incoming puck, hold its speed below
the configured settling threshold on the learner's side for a short interval, then make
a separate strike that returns it across the centre with sufficient outgoing speed.
A simple bounce or accidental goal cannot satisfy this sequence. Straight and bank-shot
drills remain separate tasks, including stationary and moving pucks.

## Watch and export examples

Use **Watch successful example** in Automatic progression to replay a recorded teacher
episode. This is distinct from replaying the learned policy. Archives include the reset
seed, observations, motor actions, exact curriculum, physical settings, learner recovery
prefix and opponent actions when applicable. A headless replay check is available:

```sh
.venv-mjx/bin/python replay_skill_example.py --archive runs/RUN/demonstrations/nearby-speed-0.npz --check
```

Use the appropriate training Python environment on CPU installations. The normal run
export includes demonstration archives. Demonstration steps are displayed separately
from on-policy PPO experiences.

## Validation and limits

The automated checks cover promotion at all three speed levels, independent audits,
interruption preservation, rejected examples, resume migration, stop-and-return sequencing,
saved-example replay, and existing control/progression behaviour. Manual coordinator
integration has also been exercised for CPU, GPU-adapter movement, solo and league paths.
The MJX adapter was smoke-tested on CPU for finite movement and stop-return observations
and rewards; this workstation did not validate CUDA performance.

A real fresh-policy nearby-movement test improved from 0/32 to 64/64 successes on separate
evaluation seeds without arm failures. Higher-speed tests also showed that success alone
is insufficient: settling oscillations can still fail the overshoot gate. These results
do not establish that the full curriculum will converge or run faster on the GTX 1070 Ti.

Harder demonstration generators have lower success rates. Their rejected attempts remain
visible and are not used as teaching targets. Bank aiming uses a provisional compensation
heuristic verified by actual simulated outcomes, not a calibration of real-table restitution.
The full self-play/league learning outcome and physical robot performance remain to be
measured. Preserve checkpoints and judge progress by independent task outcomes, not loss
or training reward alone.
