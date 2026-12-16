# Continuous, hands-free simulation training

The movement-teaching update adds simulated demonstrations before initial nearby
movement PPO training. See MOVEMENT_TEACHING.md for its learning evidence, resume
behaviour and separate teaching-step counts. Older continuous runs enable it by default.

## Start once, then monitor when convenient

1. Stop and save the old trainer, then stop its web server. Install all files from
   this update into the simulation directory, preserving runs and virtual environments.
2. Restart `uv run --extra train python training_ui.py` and open Automatic progression.
   Resume the saved progression or create a new one. Continuous mode is enabled by default.
   Old manifests without this option also default to continuous; existing learned weights remain.
3. After the first checkpoint, click Stop & save and wait for Stopped. Open Performance &
   unattended operation, select that progression, and click Start unattended operation.
4. Enable logout/reboot persistence on that page. Linux may require authentication once.
   Disable automatic sleep in the PC settings. These are setup steps on the training PC;
   the development machine cannot enable the remote PC's service for you.
5. The service now runs independently of the webpage server. Closing the browser or server
   does not stop this service. Reopen the dashboard to inspect the run. Use Stop, save &
   disable restart to end unattended operation. A progression-page Stop also leaves a
   persistent STOP marker, which prevents retries and boot-time restart until an explicit start.

A normal service shutdown or reboot requests a graceful save without creating that persistent
STOP marker. The enabled service can therefore resume after boot. Ctrl+C and the dashboard's
Stop action are deliberate stops and cancel automatic retries.

No scheduled end date is imposed. Power failure, unavailable storage, broken dependencies,
or incompatible files can prevent learning; a running supervisor is not proof of progress.

## What happens when learning stalls

The limits are now budgets per recovery attempt, not a lifetime training limit. Default
values remain 262,144 experiences per block, 40 blocks per attempt, and 12 blocks without
meaningful improvement. If an attempt exhausts its budget, the coordinator restores an
independent copy of the best stage checkpoint and begins another attempt with new training
seeds. It preserves the best checkpoint while training the active candidate.

Ordinary plateaus rotate four bounded optimizer profiles:

| Strategy | Learning rate | Entropy coefficient |
|---|---:|---:|
| Steady refinement | 0.0001 | 0 |
| Gentle exploration | 0.0001 | 0.002 |
| Fine adjustment | 0.00003 | 0 |
| Renewed learning | 0.0003 | 0.001 |

Repeated simulated arm failures or high command restriction use careful recovery at
0.00003 with zero entropy bonus. No motor limits, guards, time limits or success gates
are relaxed. These profiles are engineering trials, not established optima. They repeat
with new experience rather than guaranteeing eventual convergence.

Within an attempt, moderate regressions get one recovery block; severe or repeated
regressions restore the stage best and halve learning rate down to 0.00001. A new recovery
attempt may deliberately raise that rate again to avoid retrying forever at its floor.
Continuous PPO training uses a target-KL threshold of 0.02 to cut short overly large
optimization updates. This is an approximate update limiter, not a performance guarantee.

Reward recommendations remain bounded and tested separately. The first two blocks after
a recovery do not start new reward trials, helping separate optimizer changes from reward
changes. Restoring a policy restores its optimizer state and matching reward weights.
Changing reward weights reuses the physics environments instead of recompiling MJX.

## Advancement and memory

Every stage still needs repeated success, low mechanical failures, acceptable guard use,
and applicable settling checks. Prior skills are retested and rehearsed when necessary.
A separate fresh-seed audit is required before promotion. Training reward alone cannot
promote a model. After all solo stages, self-play continues indefinitely with saved opponents.

This is bounded sequential hyperparameter experimentation around a protected best model,
not a full asynchronous population-based training implementation. It neither resets the
whole learned network nor silently changes the observation format or normalization.

## Process recovery and persistence

The progression supervisor owns a lock across training and retry waits. It launches the
trainer from the saved manifest and committed checkpoint. Crashes and launch failures retry
after 30, 60, 120, 240, then at most 300 seconds. Long running sessions reset crash backoff.
Thirty minutes without a trainer heartbeat triggers termination and restart. Self-play has
its own activity check, so a responsive parent cannot indefinitely hide a stalled child.
Initial compilation is included in this allowance; unusually slow hardware can configure
the supervisor's `--stall-seconds` option, while the self-play activity limit remains 30 minutes.

An explicit STOP is never cleared by automatic retries. The supervisor first allows saving,
then escalates termination if a process fails to respond. Hard termination can lose work
since the last committed checkpoint. Snapshots, logs and decision history are bounded;
one fixed milestone per passed stage and migration backups are also retained.

Full/read-only storage and incompatible runtime/code are reported, not repaired or bypassed.
The supervisor waits and retries so transient conditions can clear. Persistent faults need
intervention. There is no automatic deletion of models or automatic dependency upgrade.

Known earlier releases migrate with a verified, atomically published backup. Unknown source
changes, changed observations, geometry or runtime still reject resume. New source fingerprints
normalize CRLF/LF so ordinary Git line-ending conversion does not change their meaning.

## Reading the page

- Experience count and experience/second show actual collection.
- Recovery cycle and strategy show which attempt is active.
- Best saved success is separate from the latest tested policy's result.
- Timeout reasons distinguish failure to reach, excessive arrival speed, and failure to hold.
- Supervisor status distinguishes active training from a delayed retry after a fault.
- The trainer output and saved event log retain the failure details.

Continuous means the system keeps attempting recovery until stopped; it does not mean
every minute improves the model. Persistent lack of improvement remains visible.

## Evidence and limitations

Tests cover continuous recovery without promotion, preservation of the best checkpoint,
mechanical recovery, manual STOP, real subprocess crash/retry, simulated watchdog expiry,
launch failure, service command construction and known-release migration. Systemd routing
is tested with mocks because the development host is Windows. Native Linux service operation,
CUDA performance, a complete learned curriculum and week-long endurance require validation
on the training PC. The previous short CPU experiments did not establish learning success.

## Training principles used

Independent evaluation, multiple seeds, adequate experience budgets and measured tuning are
recommended by the installed SB3 version's documentation:
https://stable-baselines3.readthedocs.io/en/v2.7.1/guide/rl_tips.html

Population-based training motivates preserving useful weights while exploring hyperparameter
schedules. This implementation uses a simpler sequential bounded search, without claiming
the paper's empirical results apply here: https://arxiv.org/abs/1711.09846

Linux service lifecycle and restart behavior follow:
https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html
