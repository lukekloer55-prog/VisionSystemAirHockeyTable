# Movement teaching: approach, brake and hold

The reported run collected about 54.7 million PPO experiences, rolled back 78 times,
and reached a best saved success of 46.9%. Its latest evaluation succeeded in 6/32
trials; 15 failures reached the target but did not remain settled. Continuous retry
was not sufficient to teach this task.

## What changes

Continuous progression now starts nearby movement with simulated demonstrations.
On an existing recognized stage-one run, Resume performs the same teaching trial.
The old checkpoint is backed up before software migration. The existing champion
and best model remain untouched while a separate candidate is trained.

1. A kinematic teacher follows the existing planned path, including its zero-speed
   endpoint. It supplies normalized joint-position commands, while the same physical
   servos, torque limits and command guards still execute those commands.
2. The neural policy learns from 48 teacher episodes. Two additional rounds collect
   states visited by the learner and label corrective commands with the teacher.
   This addresses mistakes that do not appear in clean demonstrations.
3. A separate 32-episode validation set selects the best candidate round. A further
   evaluation on the normal stage test accepts the candidate only if its measured
   quality improves and mechanical failures and command restrictions are within limits.
4. The accepted policy continues PPO at learning rate 0.00003, zero entropy bonus,
   and target KL 0.02. Initial exploration around the taught controller is limited
   to a standard deviation no greater than exp(-5) in normalized action units.
   This deviation remains trainable; it is not a hard motor speed limit.
5. Normal repeated promotion checks and a fresh-seed audit still apply. Teaching
   alone never promotes a stage. Another trial is permitted at the next recovery
   cycle if the stage remains stalled.

The teacher is absent during all evaluations and normal policy operation. This is
neural-network training from examples, not replacing evaluation actions with IK.
The 36 input meanings, puck state, trajectory lines, motor-action interpretation,
physics, rewards, success distance, hold duration and success-rate thresholds are
unchanged. Only the first nearby-movement stage receives this new teaching phase.

## Overshoot measurement correction

Previously any change of error-vector direction could count as another overshoot,
even for millimetre-scale jitter within the accepted 15 mm target disk. The counter
now records a crossing only between outside-disk errors. The two-crossing limit is
unchanged. Saved best policies are re-evaluated under this measurement before
comparison, and passing confirmations reset. This is a measurement change and is
reported separately from the learning improvement.

## Using the update

1. Stop and save training; stop the web server or unattended service before replacing files.
2. Extract the complete update into the simulation folder. Preserve `runs`, virtual
   environments, the STEP model and local generated model files.
3. Restart `uv run --extra train python training_ui.py`.
4. Resume the existing automatic progression. Old continuous configurations default
   to teaching enabled. New runs have a visible teaching checkbox. Bounded mode does
   not automatically run demonstrations.
5. Watch `Movement teaching`: collecting, fitting and validating are distinct phases.
   Teaching simulation steps are counted separately from PPO experiences.

Stop during teaching retains the committed champion. An interrupted teaching trial
restarts on resume; partial candidate fitting is not installed as a checkpoint.
For background/reboot operation, stop the dashboard-owned trainer after saving and
use Performance & unattended operation, as described in HANDS_FREE_PROGRESSION.md.

## Verification and limits

The real CPU benchmark used the same nameplate servo settings, planar simulation,
observation layout, nearby target distribution and settling criteria as progression.
It collected 12,679 teaching steps across three rounds. The trained candidate reached
and settled at 128/128 targets across two held-out sets, with no mechanical failures
or restricted commands. Its initial overshoot statistic still exceeded the gate;
it was not considered ready on success rate alone. After three PPO blocks of 8,192
experiences each, each 32-episode test had 100% success; the overshoot statistic was
1, 0 and 0 respectively. These tests reused the same 32 test targets across blocks.

A coordinator integration test reused that genuinely trained demonstration checkpoint,
then performed real PPO updates and real evaluations. It passed three 32-episode
checks plus a fresh 64-episode audit and promoted to wider movement after 24,576
PPO experiences. The test deliberately stopped when stage two began. A separate
four-world native MJX test on its CPU backend reached all four targets using the
learned policy; this is a small compatibility check, not a CUDA learning benchmark.

This is evidence that the revised method can learn nearby movement; it is not proof
of all twelve stages, every training seed, physical-robot readiness or week-long
GPU learning stability. The user's existing 54.7-million-step checkpoint was not
available here. Actual CUDA execution must be verified on the training PC.

Run the optional fresh-policy CPU learning benchmark without changing any saved run:

```sh
uv run --extra train python check_movement_learning.py --output movement-learning-report.json
```

## Educational reference

Collecting corrective labels on states visited by the learner follows the principle
of dataset aggregation in imitation learning. This implementation is a small,
bounded adaptation and does not claim the paper's theoretical guarantees:
Ross, Gordon and Bagnell (2011), *A Reduction of Imitation Learning and Structured
Prediction to No-Regret Online Learning*, https://proceedings.mlr.press/v15/ross11a.html.
