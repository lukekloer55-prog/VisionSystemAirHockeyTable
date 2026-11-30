# Defensive play and guided shot training

This update applies to CPU self-play, CPU league, and the shared CPU/MJX GPU
trainers. Movement training remains whole-half target training. It does not send
commands to physical motors.

## Start from the webpage

1. Stop and save your current trainer. Upload this package's contents into the
   repository's `simulation` folder, pull it on the training PC, and restart
   `uv run --extra train python training_ui.py` from that folder.
2. Create a **new run**, choose Self-play or League, and select an existing model
   under **Start from model** if desired.
3. In Reward settings, select **Guided shots: straight + banks** under Play mode.
   Autonomous play uses the same defensive rewards without trajectory inputs.
   This play-mode choice is available on both the CPU and CPU + GPU pages.
4. Leave **New stage: nameplate servo profile** checked to use the updated motor
   ratings and faster simulation controller. Uncheck it to retain source physics.
   Resuming an existing run always keeps its saved motor settings.
5. Start training. Watch saved model / Watch live training displays the overlays.
   The existing unattended-operation page works with either play mode.

No dependency reinstall is needed if the previous package already works.

## What earns rewards

All game settings below are adjustable from the webpage. Positive coefficients
are magnitudes; distance/time costs are subtracted.

| Control | Behavior |
| --- | --- |
| Goal / conceded goal | Reward scoring, penalize conceding |
| Goal-cover distance | Return near the own goal while the puck is in the opponent half; track a predicted return or the goal-to-puck line |
| Attack target distance | Approach the scoring contact position while the puck is in the own half |
| Puck behind paddle | Penalize leaving the puck closer to the own goal than the paddle |
| Tactical progress | Reward approaching the previous step's target, penalize moving away; target changes alone earn no credit |
| Idle away from target | Penalize near-zero paddle speed when more than 8 cm from the target; correctly waiting at the defensive position is exempt |
| Useful contact / shot alignment | Reward useful outgoing contact, and contact aligned with a clear suggested shot; both share the finite contact bonus budget |
| Own-shot forward progress | Reward signed puck progress toward the far goal after own contact; stop credit after an opponent contact |
| Bank goal bonus | Bonus only on a scored goal following own contact and an observed side-rail contact |

Arm-travel, narrow-link, elapsed-time and physical-failure costs remain adjustable.
Each nonterminal distance/time term is scaled by elapsed simulation time where
appropriate. No reward design guarantees that training will discover the intended
strategy; compare goal rate, conceding rate and videos, not reward alone.

## Guided shots

The planner compares direct, left-bank and right-bank paths to three positions in
the opponent goal. It predicts five possible contact times across the adjustable
look-ahead horizon, including incoming side-wall bounces. It accounts for puck and
paddle radii and goal-post clearance. A short constant-velocity forecast of the
opponent paddle scores how open each route is. “Opponent” means the other paddle,
not a second puck.

The policy receives a paddle-center contact target, proposed normal strike velocity,
predicted puck contact position/time, route type, estimated clearance, a readiness
flag, and a defensive position. It still controls the two motor targets and must
learn how to reach and execute the shot. The planner does not teleport the paddle,
force a collision, or award a goal for merely reaching a suggested point.

Viewer legend: **magenta X** = proposed paddle-center contact position (or defensive
target), **orange path** = proposed puck route, **cyan segment** = outgoing direction.
The overlays are recomputed on sampled live states and are ideal suggestions.

Readiness uses a configurable straight-line paddle approach-speed estimate, not
full constrained inverse dynamics. Wall restitution is idealized; the real contact
solver is not perfectly elastic. Opponent forecasts are capped at 0.35 seconds.
Suggestions can fail because of arm reach, acceleration, changing opponent action,
collisions or timing. A blocked/late suggestion remains an approach target but its
readiness flag is false. No precise shot guarantee is implied.

The observation vector expands from 24 to 36 values. Previous 24-input MLP
checkpoints load automatically: the old weights are retained and the 12 new input
columns start at zero. The migration resets Adam optimizer moments once. It does
not reset the learned policy or timestep count. Older packages cannot load the
new 36-input checkpoints; keep original run downloads before updating.

## Actual motor and simulation tuning

The supplied November 30 motor photograph identifies **80AST-A1C02430-110V**:
750 W, 2.39 N.m, 8.0 A, IP65. The driver photograph identifies
**HL-T3DL-V30A-RABF-B**, 110 VAC, maximum output current 15 A.
750 W / 2.39 N.m implies approximately 2997 RPM; the profile uses nominal 3000 RPM,
pending confirmation from motor parameter P-207. Direct drive is retained from the
previous mechanical specification. Peak torque and rotor inertia were not supplied.
The 15 A driver label does not establish a verified peak motor torque.

The attached *T3D Full Manual V2.3, English* distinguishes P-075 speed limit,
P-207 motor rated speed, and internal/external torque limits. PDF page 100
(printed page 91) states P-060/P-061 acceleration settings apply to speed mode,
not position mode. This simulation therefore does not treat their 100 ms default
as a measured position-mode step response.

The new profile uses 2.39 N.m continuous torque, a 750 W mechanical power ceiling,
and inhibits further motor acceleration beyond nominal rated speed while allowing
braking. It changes command slew from 0.75 to **8 rad/s**, with Kp=25 and Kd=0.4.
These slew/gain values are provisional simulation tuning, not measured real-driver
settings and not the motor's rated shaft speed. Loaded acceleration still follows
torque, inertia, constraints and contact. Link/paddle masses and rotor inertia
remain the previous estimates. No assumed peak-torque boost is applied.

`servo_nameplate.json` records the source and assumptions. `settings_nameplate.json`
is a complete Settings configuration. CLI trainers accept `--servo-profile nameplate`
for a new run; resume rejects a profile change.

## Validation and limits

Tests cover direct and bank geometry, opponent clearance, defensive and idle
rewards, legacy model migration with unchanged initial actions, continued PPO
learning, motor torque bounds, and construction of viewer overlay geometry.
An offscreen MuJoCo image was rendered and checked. CPU game regressions and
the league save/resume coordinator passed. MJX plus a spawned CPU worker passed
on the JAX **CPU backend**, including the new servo profile and guided observations.
Actual CUDA performance, long-run reward behavior and physical motor matching are
not validated by those tests. The local HTTP roundtrip test is blocked by the
Windows sandbox's socket permissions; controller tests and UI script checks passed.
