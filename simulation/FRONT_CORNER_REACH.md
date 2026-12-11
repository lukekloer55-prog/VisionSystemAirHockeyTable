# Front-corner reach correction

The supplied diagram shows outward elbow configurations. The simulator already
has 23 inch proximal links, approximately 28.049 inch distal links, and 18 inch
servo spacing. Its servo axes are 9.5 inches behind the table edge, whereas the
diagram labels 8.3 inches. No mounting dimension was changed without confirmation.
The table model is 41.3125 by 77 inches, with its centre line 38.5 inches from the
front edge; the diagram's 77.5 inch total-length label is another discrepancy.

The inverse-kinematics implementation claimed to preserve the assembled elbow
branch but actually selected whichever angular solution lay closest to the home
motor angle. Near the left-front corner that selected the opposite elbow branch.
At a tested point 18.77 inches left of centre and 1.89 inches above the front edge,
the old solution had a distal-link angle of approximately 18.6 degrees, rejected
by the existing 35 degree guard. The consistent outward solution has an angle of
approximately 128.6 degrees and passes that guard with the same dimensions.

The fix chooses the branch from the signed orientation of each assembled chain.
It preserves the home pose and maintains branch continuity across the front half.
It does not lower singularity limits, remove command guards, enlarge the table,
or allow the paddle centre to cross a rail. The paddle radius still requires
clearance from the exact edge/corner shown in a point-based reach drawing.

## Verification

Three focused tests cover unchanged home pose, branch continuity and link closure
across 505 sampled positions, and front-corner validity under the existing angle
guard. The existing 71 regression tests pass.

Four physical trajectory trials (left/right corners, native and planar-proxy
simulation) reached targets 5 mm inside the paddle-centre boundary. All completed
with about 11.46 mm final error in 9.3 simulated seconds, using a 0.25 m/s planned
speed cap and 0.5 m/s² acceleration cap. Direct motor-angle sweeps failed; they are
not valid substitutes for a controlled paddle path. These checks do not establish
fast interception performance, real-hardware clearance, or full coverage of the
diagram's entire semicircle. Link and mounting collisions are not fully modelled.

## Install and resume

Stop and save training, stop the UI server, and back up the existing directory.
Extract `plotclock-front-corner-reach.zip` into the simulation directory, keeping
saved runs, Python environments and CAD assets. Restart:

```sh
cd ~/robotics/airhockey-sim/simulation
uv run --extra train python training_ui.py
```

Resume the saved automatic progression. The preceding continuous-target-tracking
release is recognized, a backup is preserved, readiness is remeasured and teaching
eligibility resets. Older demonstration archives remain on disk but are excluded
from rehearsal. Existing learned weights are retained; they still need practice
in the newly available configurations. This ZIP is not a Git push.

Moving the servo row forward by 1.2 inches would shift the geometric forward reach
by that amount. It does not uniformly enlarge the near-edge workspace and is not
a substitute for correcting branch selection. Use the actual measured servo-axis
setback when updating the physical geometry.
