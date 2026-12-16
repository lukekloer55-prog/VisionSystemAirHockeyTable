# Complete curved approach guidance

This update supersedes the short waypoint legs in PUCK_CLEARANCE_PATHS.md.
Approach, setup and recovery references now show one complete cubic curve from
the paddle to the final task/interception target. The reference does not stop
at intermediate polygon vertices. Intentional interception/control/strike
phases retain their contact behaviour.

The planner tests full-route curved candidates on either side of the puck,
preferring the previous side to reduce flicker. It checks continuous cubic
clearance analytically and samples arm workspace feasibility. Paddle-centre
clearance includes both body radii, a 10 mm planning margin, and the short
moving-puck envelope described in the preceding update. When no complete
feasible curve exists, it reports that condition and holds the reference;
it does not substitute a straight path through the puck.

Every control frame rechecks the remaining curve and the connection from the
actual paddle to its next reference. Small endpoint updates deform the curve
without restarting its clock. A newly blocked curve replans immediately rather
than waiting for a waypoint or a 5 cm target change. The curve's smooth clock
provides zero relative endpoint velocity; physical moving-target velocity can
be followed at arrival. Conservative derivative bounds limit planned speed and
acceleration. Existing sampled joint-slew checks and physical limits remain.

The shared CPU/MJX guidance and setup demonstrator use this route implementation.
Existing learned policies can still deviate: guidance is not a hard collision
constraint. A short linear puck envelope cannot guarantee future rebound
clearance or physical-hardware performance. Workspace feasibility is sampled,
not a continuous proof of link collision clearance.

## Validation

- 91 regression tests passed. New tests cover the full endpoint, continuous
  curve clearance, speed/acceleration bounds, small moving endpoint updates
  without clock resets, immediate obstacle updates, and blocked routes.
- Three native-physics obstruction trials succeeded without puck contact:
  stationary puck, +0.04 m/s sideways puck, and -0.04 m/s sideways puck.
  Minimum centre separations were 98.14, 100.19 and 103.02 mm respectively,
  compared with 85.85 mm physical contact separation. They completed in
  105, 142 and 108 control steps. These are controlled trials, not guarantees.
- Teacher collection: stationary approach 15/16 successes (one timeout), moving
  approach 16/16 successes. Straight shots 4/16 accepted successes; ten arm
  failures, one timeout and one nonqualifying goal were rejected. Successful
  examples replayed successfully. These are demonstration results, not learned
  policy evaluation. Shot reliability still needs work.
- Two-world MJX CPU smoke checks for moving approach and stop/return produced
  finite observations/rewards for eight steps each. CUDA throughput and full
  automatic curriculum convergence were not tested here.

## Install

Stop and save training; stop the UI server. Back up the simulation directory.
Extract `plotclock-complete-curved-approach.zip` into the existing simulation
directory, preserving runs, environments and CAD files. Restart:

```sh
cd ~/robotics/airhockey-sim/simulation
uv run --extra train python training_ui.py
```

Resume the existing saved automatic progression. The preceding puck-clearance
release is recognized; weights are retained, readiness is remeasured, and fresh
teaching is enabled. Demonstration version 5 excludes older route examples from
rehearsal without deleting their archives. Observation dimensions and physical
geometry are unchanged. No new model is required. This is a local ZIP update,
not a Git push.
