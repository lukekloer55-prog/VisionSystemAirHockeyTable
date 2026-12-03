# Consistent observations, transfer and arm command checks

Movement and game policies now use the same 36-input contract (plotclock-consistent-v3-obs36). Slots 0..3 always contain the real puck position/velocity in the player's frame. They never substitute the movement destination. Paddle/joint/command and opponent slots remain consistent. Guidance slots 26..29 hold the desired paddle waypoint and velocity, and 30..31 the task interaction/destination point. Task identity remains explicit. Movement exposes goal-cover coordinates, destination and path validity even without a shot objective.

Movement includes a visible puck which does not collide with the paddle during approach practice. New Movement stages in both dashboards:

0 full-half targets (may include unreachable targets), 1 nearby reachable targets, 2 wider reachable targets, 3 approach a stationary puck from behind, 4 approach a slowly moving puck. Stage 4 compares settling velocity to the moving target velocity. Afterwards use existing solo hit-angle / straight / bank drills for real contact. Approach practice does not teach contact dynamics by itself. Existing time limits remain.

Starting a new run from a saved checkpoint inherits common arm tuning: narrow-angle and arm-failure penalties, command-guard cost, joint-travel and center-crossing costs, trajectory settings, and planned paddle speed/acceleration limits. Task-specific goal/shot rewards remain those selected for the new task. Dashboard servo/travel defaults no longer silently replace saved physical settings; these checkboxes apply to untrained starts. After starting, inspect the applied settings and use Apply rewards to change inherited curriculum values deliberately. Explicit CLI physical-profile overrides remain available.

Both CPU and MJX paths now use the same kinematic command filter before applying servo torque. It respects command slew, samples intermediate motor commands, checks linkage closure geometry, minimum tip angle, table bounds and branch continuity, then shortens or rejects an invalid command. Holding the last command is the fallback. Rejected/restricted commands receive a small per-second penalty and are counted in analysis guard_fraction. The centre-line rule remains a reward penalty, not a hard midfield barrier.

This is NOT a certified hardware safety controller. It screens sampled commanded geometry, not all continuous configurations, collisions, inertial motion or joint velocities. Torque/power constraints and physics failures still exist; a moving arm can still overshoot a safe command. It reduces one source of collapse without guaranteeing that collapse cannot occur. No physical motors are commanded by this package.

Old 24/36-input checkpoints can warm-start, but old Movement input semantics differ. They are not behaviorally equivalent after transfer; retraining is required. Keep old checkpoints and use a new named run. All weights still fine-tune, so forgetting remains possible. Existing factorial studies cannot resume across this code change: keep their reports and create a new study.

Install: stop/save, copy the package files into simulation while keeping runs, restart the webpage server and refresh. For the new model, start Movement Nearby, progress to Wider, then stages 3 and 4 before controlled contact and shots. Do not jump directly to maximum shot speeds to test the new guard.

Validation includes shared input semantics, both approach stages, guard acceptance/rejection and slew, inherited arm tuning on both panels, movement path/settling regressions, existing game/league tests, a short CPU PPO train/save/reload cycle and a solo coordinator transfer/resume test with CPU-backed worlds. Native CUDA and physical hardware behavior were not tested here.
