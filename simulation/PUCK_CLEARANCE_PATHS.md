# Puck-clear approach paths

Non-contact approach, shot setup and recovery guidance now routes the paddle
around the puck. The excluded area for the paddle centre is the puck radius plus
the paddle radius plus a 10 mm planning margin. This accounts for both bodies,
not only a point travelling outside the puck outline.

The shared guidance uses reachable detour waypoints and checks the entire cubic
curve, including its bends. It also checks the connection from the actual paddle
position to its next reference. If a smooth curve clips the excluded area, a
straight waypoint leg replaces it. If no feasible route exists, the reference
holds position rather than directing a cut through the puck. The final target
remains the final target; intermediate waypoints do not redefine success.

For moving pucks, a conservative circular envelope covers the next 0.1 seconds
of straight-line puck travel and is recalculated each control step. It does not
predict all future rebounds. Interception, controlled contact and striking are
intentional-contact phases and are exempt. The geometric shot demonstrator also
checks setup curves and its moving-puck setup override.

These are simulation guidance and demonstration changes, not a hard collision
constraint on learned motor actions. A policy can deviate from its reference.
The 10 mm planning margin is not a certified physical clearance. Real hardware
requires tracking-error and latency allowances and independent protection.

## Validation

- 87 regression tests passed, including seven puck-clearance tests. The seven
  focused tests were repeated after adding the actual-position connection check.
- A native-physics obstruction trial put the puck between the paddle and its
  setup goal. The demonstrator reached the target in 120 control steps, with
  minimum centre distance 94.87 mm versus 85.85 mm physical contact distance.
  The puck did not move. This is one controlled trial, not a universal guarantee.
- Demonstration collection succeeded in 16/16 stationary approach attempts and
  15/16 moving approach attempts; one moving attempt failed the arm check and
  was rejected. Successful examples replayed successfully. These are teacher
  outcomes, not measurements of a trained policy's competence.
- MJX CPU smoke tests produced finite observations/rewards in two worlds over
  eight steps each for moving approach and stop-and-return. CUDA performance
  and full curriculum convergence were not tested on this computer.
- A straight-shot demonstration audit still produced one accepted, replayable
  success from 16 attempts, matching the earlier audit's accepted count. Four
  attempts timed out, seven failed the arm check, and four goal outcomes did not
  satisfy success criteria. Shot demonstration yield remains poor; this routing
  update does not establish reliable shooting or solve that existing limitation.

## Install and resume

Stop and save training, stop the UI server, and back up the simulation directory.
Extract `plotclock-puck-clearance-paths.zip` into the existing simulation
directory, keeping saved runs, Python environments and CAD assets. Restart:

```sh
cd ~/robotics/airhockey-sim/simulation
uv run --extra train python training_ui.py
```

Resume the saved automatic progression. The preceding front-corner release is
recognized, learned weights are retained, readiness is remeasured, and teaching
eligibility resets. Demonstration archive version is now 4: older archives stay
on disk but are excluded from rehearsal. Observation size and physical geometry
are unchanged. The model still needs training with the revised guidance.

This archive is a local update package, not a Git push.
