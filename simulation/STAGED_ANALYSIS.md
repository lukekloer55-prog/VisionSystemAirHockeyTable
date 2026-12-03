# Staged play and training analysis

Install these files into the existing simulation folder, keeping your runs folder. Stop and save training first, then restart training_ui.py and refresh the browser. The package is flat: its files belong alongside skills_env.py, not inside another nested folder.

## Explicit sequence

Game environments on both CPU and MJX use the same state machine:

1. Intercept: cover the goal or move to a reachable point on the predicted incoming puck path.
2. Control: after contact, retain defensive guidance until the puck is on the own half and below the configured attack-speed threshold for 0.12 simulated seconds.
3. Setup: approach the planned shot position. Hold within 6 cm of a valid target for 0.10 seconds before committing. An already stationary puck on the own half can enter setup directly, so a missing prior contact does not block pursuit.
4. Strike: freeze the chosen shot direction/contact and guide the paddle through that contact. Retain follow-through for 0.18 seconds after contact, with an overall 0.45-second strike limit.
5. Recover: return toward home goal cover. A new incoming threat can interrupt recovery. These stage limits change guidance; they do not restart the rally.

A fast incoming threat interrupts setup. Failed control falls back to recovery after 1.5 seconds; recovery returns to interception within 1.2 seconds. Setup targets still track moving pucks; the shot is frozen only at strike commitment. These timings are simulation defaults, not verified physical servo timing specifications.

The state machine supplies guidance and rewards still train the joint policy. It does not force the joints along a guaranteed trajectory. The existing 36-value observation and checkpoint format are retained. Start a separately named run from your best checkpoint to compare against the previous policy; old checkpoints need further training with the changed guidance. Movement mode retains its target-reaching task.

Live GPU/CPU sampled viewers display the actual stage and sampled advice, including a locked strike target. Saved-policy replays run a new simulated episode and display its stage; they are not recordings of the original episode.

## Analysis panel

Both training pages include Training analysis & reward recommendations near the reward controls. Completed episodes record contacts, shot direction error, idle time away from targets, stage occupancy, reachable interception coverage, recovery distance, movement settling speed, and reward contributions. Recent outcome counts remain visible separately.

The analyzer retains up to 500 episodes per reporting optimizer, uses matching curriculum settings for suggestions, and excludes episodes whose rewards changed mid-episode. It requires at least 30 measured completed episodes. Older runs collect these measurements only after restarting training with this update. More than 20% arm/physics failures suppress reward suggestions in favor of investigating mechanics/controller behavior.

Rules can suggest small increases to tactical progress, attack pursuit, shot alignment, defensive positioning, or movement braking. Each suggestion explains its evidence and shows the old/new value within the existing slider limits. These are heuristics, not causal conclusions or an automatic reward optimizer. Sparse contacts or a zero reward budget can require other changes; no suggestion guarantees improvement.

Click Load this suggestion to put ONE proposed value into the controls, then click Apply rewards to queue it through the existing training workflow. Nothing applies automatically. Keep a checkpoint and compare the same drill and speed settings before making another change. Samples with older settings do not offer applyable suggestions. Samples remain readable when stopped and are marked stale after two minutes without reporting.

## Verification

Behavioral checks cover stage ordering, control dwell, stationary-puck pursuit, strike commitment, recovery interruption, observation purity, live snapshot round-trip, evidence thresholds, settings isolation, failure suppression, terminal measurements, and both browser-panel load/bounds behavior. Existing guidance, solo-drill, movement, skills, and first-to-seven league tests pass. A short real PPO solo-coordinator checkpoint/resume smoke test passes with CPU-backed test worlds. Native CUDA execution and long-term learning improvement are not validated on the target PC by this package.
