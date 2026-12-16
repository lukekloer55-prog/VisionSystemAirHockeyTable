# Guidance and movement review — 14 December 2026

Reviewed `skills_env.py`, `play_sequence.py`, `paddle_trajectory.py`, `puck_avoidance.py`, `skill_teacher.py`, `command_guard.py`, and `tactics.py`. The companion physics review covers model construction, dimensions, rated actuator limits and native/proxy integration. Observation, reward and termination paths were traced through both CPU and shared MJX code. Native rendering methods were read; a human GUI replay was not exercised on the Linux PC.

## Corrections

The attacking-speed threshold no longer overrides the direction of an incoming puck. General play requires a stable slow puck before setup; a puck still drifting toward the goal qualifies only after actual contact has slowed it below the control threshold. Untouched incoming pucks remain defensive targets. Defense-only practice stays in intercept/control/recover. The teacher follows the same approach rule but preserves an already committed stroke through contact instead of abandoning follow-through. Contact and strike remain intentional-contact stages; setup and recovery retain puck-clear routing.

The interception predictor formerly tested distance against speed multiplied by time. This assumed instantaneous acceleration and could disagree with the curriculum's actual motion limits. It now uses the smaller of the estimated approach speed and planned speed, and the planner's rest-to-rest speed/acceleration timing approximation. This is an estimate, not an exact model-predictive controller: actual moving-linkage dynamics, joint conditioning and collisions can still make an interception fail. Infeasible deadlines remain reported.

The ordinary trajectory reference is held at the current paddle position whenever the path is invalid, with zero reference velocity and a false validity flag. The full curved planner retains puck/paddle combined-radius clearance and rechecks the remaining curve every control frame. Its workspace checks are sampled; no continuous collision-proof physical safety guarantee is made.

Command-path screening now bounds Cartesian command displacement per control step. This limits the requested motion, not the measured physical paddle velocity. Normal speed clipping does not falsely count as a geometrically unsafe command. A learned policy can still choose ineffective actions; hard physical failures remain terminated and counted, not hidden by extending episodes or loosening gates.

Repeated CAD link-length/angle recovery is cached because geometry is immutable during the process. Policy observations no longer allocate the rendered trajectory point list; viewer snapshots still contain it. Neither optimization changes the observation schema or rewards.

## Reproductions

`check_defense_regression.py` covers slow incoming directions, stable control before attack, defense-only contact, teacher/state consistency, invalid guidance observations, acceleration-aware interception selection, and normal command limiting versus penalties. Its physical seed 103 test reproduces the former table-exit case and now requires a genuine defensive clearance. A separate physical stop-return reproduction requires both sustained puck control and a subsequent sufficiently fast return; merely touching or rebounding does not pass.

The original four launch seeds100–103 all produced `defense_save` after timing correction. The broader sixteen-attempt slow-defense sample improved from11 accepted demonstrations to14; varied-defense improved from9 to12. These are geometric demonstrator outcomes and do not establish learned-policy performance. Failed episodes remain excluded from training examples.

Diagnostic trials increased provisional servo damping and added teacher velocity feedback. Neither established a sufficient general correction; those experimental changes were not retained. Motor ratings and PD gains therefore remain unchanged in this release. The acceleration-aware interception correction addresses a verified inconsistency without claiming that the actuator model is calibrated.

## Remaining learning limitations

Defensive demonstrations still sometimes fail; shooting demonstrations have lower yields. All thirteen progression stages are exercised in the collection audit and accepted demonstrations are replayed, but successfully producing a few examples does not establish that a neural policy has mastered those stages. Three independent nearby-policy initialization tests and the readiness/retention tests are reported separately. There is no end-to-end autonomous-curriculum convergence claim.

The 8.3-inch suggested setback was never confirmed as the actual mounting measurement; the existing 9.5-inch geometry remains. Changing geometry or hardware dynamics requires a new validated configuration, not silently changing the interpretation of saved checkpoints.
