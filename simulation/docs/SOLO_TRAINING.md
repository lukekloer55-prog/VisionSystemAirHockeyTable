# Solo defense and attacking practice

Install this full update while trainers are stopped. Keep runs and Python
environments. Restart training_ui.py and refresh the browser.

Choose Self-play / solo practice, then under Training rewards choose Solo practice:
1 Solo defense: a new puck spawns at a random position on the far half and is
launched toward a random point inside your goal. Speed is uniform between the
minimum and maximum launch speeds (new defaults 0.2 to 1.5 m/s). Source and goal
positions produce varied approach angles. A save requires paddle contact followed
by clearing the puck across the center toward the far half. A missed goal, escape,
timeout or arm/physics failure ends the attempt without save credit. A slow shot
gets enough episode time to reach the goal. Save percentage counts all completed
defense attempts, including faults/timeouts, in recent diagnostics.
2 Solo straight shots: randomized puck location on your half, direct-goal advice.
3 Solo bank shots: randomized puck location, left/right-bank goal advice. Success
requires contact, a side-wall bounce after contact and a goal. A direct goal earns
no goal reward here. Straight practice likewise rejects bank goals.
4 Solo hit speed + angle: configured outgoing angle, measured from forward toward
the opposite goal (positive toward right). Each attempt ends after first contact;
reward increases with outgoing speed and alignment with the pre-contact direction.
Shot reward is weight * max(0,cos(error))^4 * min(speed/planned_speed,2). Thus faster
wrong-way hits do not earn speed credit. Success requires <=15 degrees error and
at least half the planned speed. Speed reward is capped to avoid chasing unstable
physics. The first contact also earns this quality reward in straight/bank drills.

Attack modes mix stationary and moving pucks. Stationary fraction defaults to 0.5;
0 means all moving, 1 all stationary. Moving launches use random direction and
speed within the same launch bounds. Pucks start clear of the paddle.

All four drills have one active learner and no opponent in play. The opponent is
hidden and collision-disabled below the table; its state slots remain only for
checkpoint compatibility. CPU and GPU training skip opponent inference and solo
competition matches. The latest learner becomes the saved model each training
round. Saved full-game policies can initialize a new solo run, and solo policies
can initialize a new full-play run. The 36-input policy layout is unchanged.

Create a NEW run to switch between full play and solo training, selecting the
previous model under Start from trained model. Within a solo run, switch drills
using Apply rewards at the existing training boundary. League accepts full play
only; use a new full-play run from the trained solo policy for league games.
The prior Defense/straight/bank settings become these real solo drills on reload.

Tactical guidance covers the goal while the puck is on the opponent half and
switches to interception/attack when it enters the robot half. This is reward
and observation guidance, not a forced action or a guarantee of learned behavior.
Center crossing remains a penalty instead of a reset. Table exits/linkage faults
still terminate. Attack and ordinary training retain episode time limits; first-
to-seven league evaluation still has no rally clock.

Use 256 GPU worlds and 0 CPU worlds on the PC where that benchmark was fastest.
View the drill with Watch live training or Replay saved model. Reopen viewers
after changing drill settings. Save percentage appears under Why episodes end.

Tests: randomized goal-threatening launches, speed/direction reward ordering,
stationary/moving distribution, hidden/nonacting opponent, clearance-only saves,
bank-goal requirements, center-line tactical switch, save percentage; existing
movement, skills and first-to-seven checks. Real PPO solo coordinator saves and
resumes using CPU-backed test worlds. CUDA hardware is not available for testing
on the target Linux training PC from this session.
