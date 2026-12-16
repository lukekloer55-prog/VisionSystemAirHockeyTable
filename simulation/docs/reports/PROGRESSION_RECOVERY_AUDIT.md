# Progression recovery audit - December 8, 2026

## Changes included

- Moderate policy regressions get one recovery block. Severe regressions roll back immediately.
- Each rollback halves the next learning rate down to 0.00001. The schedule and optimizer
  rate survive checkpoint save/load and cannot be reset by restoring an older best model.
- No success gates, physical settings, task durations or learned observation meanings changed.
- The original progression release and first recovery release can migrate by exact source
  fingerprint, provided runtime, geometry and schema still match. Other revisions are rejected.
- Migration backups are copied, hash-verified and atomically published. A partial or altered
  backup is not trusted. Original committed snapshots are not rewritten by migration.
- Reward-only changes reuse the physics environment; contact-angle assignments are preserved.
- The page shows learning rate, rollback count, plateau budget, best saved success, and the
  latest tested policy's timeout categories and closest distance. A rejected policy's scores
  are explicitly distinguished from the restored checkpoint.

## Validation and interpretation

1. Regression suite: **69 tests passed** covering progression decisions, real PPO save/resume, rate persistence, migration,
   interrupted-backup handling, fixed gates, retention, movement observations/trajectories,
   reward changes, league rules, source transfer and factorial/analysis checks.
2. Independent inverse-kinematics controller: 64 nearby targets using progression CPU physics,
   the same trajectory guidance and unchanged success conditions. All 64 reached and settled;
   mean completion 1.477 simulated seconds, worst final distance 11.98 mm.
   This proves feasibility for these tested CPU targets, not learned-policy or GPU performance.
3. Real fresh-policy training: 24,576 CPU transitions (three 8,192-transition blocks), with
   32 deterministic evaluations after each block. Success was 0/32 in all three evaluations.
   Command restriction was high and the protective stop was reached. The diagnostic harness
   initially asserted four complete blocks; that assertion was corrected to permit the
   intended early protective stop. This was a harness assumption, not a trainer crash.
4. A separate lower-initial-exploration experiment also ran 24,576 transitions and failed
   to establish target-reaching. It was NOT adopted as a production default and does not
   modify existing model parameters. One seed and short budgets are insufficient to compare
   learning methods reliably; these blocks are much shorter than the default 262,144.
5. Native MJX adapter tested on the CPU backend: batched stepping, independent episode resets,
   reward-only update without rebuilding physics, PPO update, save/load and resumed update.
   This is not a native CUDA test or a solver-parity study.
6. Real CPU self-play handoff: both candidates trained, paired match completed, checkpoint
   saved and resumed. Deliberately short matches do not demonstrate playing strength.
7. All Python files parse; progression-page JavaScript passes Node syntax checking. Dashboard
   request handlers were tested directly. No claim of full browser visual inspection.

## Limits and next evidence needed

Software checks and controller feasibility do not establish that the learned policy converges.
The user's trained checkpoint and GPU runtime were not available locally. Neither an overnight
training run, full curriculum completion, week-long endurance, nor physical hardware transfer
has been verified. Use the progression page's Download checkpoint & report action to provide
the actual stalled checkpoint for a matched evaluation of champion versus best, timeout causes,
and training/evaluation backend differences. Keep the run and backup rather than starting over
solely because of the short fresh-policy experiments above.

## Installation

Stop and save training; wait for completion. Stop the dashboard server. Extract the full
update into the simulation folder, replacing program files but retaining runs and virtual
environments. Restart `uv run --extra train python training_ui.py`, select the existing saved
progression, and Resume. Known releases migrate with a verified backup; an unrecognized
fingerprint or changed runtime is reported instead of silently bypassed.
