# Always-guided, defense-first training

All game/solo observations now include the existing 12 tactical inputs at all
times. The obsolete autonomous/guided switch is removed. Movement observations
remain unchanged. Old shot_guidance values are accepted but no longer disable
guidance. Input size stays 36, so checkpoints load; an autonomous checkpoint still
needs additional training to adapt to the now-active tactical inputs. Preserve
its original run and create a new guided run from that model.

Defend first, including after a fast incoming puck crosses the middle. Attack
setup is used only for a puck on the robot half below control_speed_m_s (default
0.45 m/s) after paddle contact, or for a stationary puck below 0.05 m/s. Fast shots
or a puck on the far half restore defense. This guides the policy through targets
and rewards; it does not force the paddle to obey or guarantee successful control.

The green viewer path predicts current puck travel with constant speed, side/end
rail reflections, and termination at the goal mouth. It cannot predict future
opponent contacts, friction changes or measurement error. A green cross marks
an estimated reachable own-half interception. Orange remains the desired outgoing
shot, magenta the paddle target. Live sampled views transfer control-state flags
and label DEFEND/ATTACK. Predictions use at least 1.5 seconds of lookahead.

Interception reward = rate * control_dt * max(0,1-distance/0.15m), paid only near
a reachable future point before puck arrival. Reachability uses the current arm
geometry and estimated approach speed; this is an estimate, not a trajectory
feasibility guarantee. Default rate 2 reward units/second; total cap 2 per episode.
Stationary pucks receive no path reward, and failures receive no interception
credit. Both controls are available under Training rewards. Existing target/goal
rewards remain primary. CPU and MJX share this reward calculation.

Install while stopped, restart training_ui.py, refresh the page and create a new
run using your existing model. Choose full play or a solo drill as before. Use
256 GPU / 0 CPU on the PC where this measured fastest. Guidance is always active
in training and replay. Real hardware should feed the same planner from measured
puck/paddle positions and velocities; this update does not implement camera noise
training or modify physical motor control.

Validated: defense-control-attack transitions, bounce/goal paths, stationary and
unreachable exclusions, reward budget, solo drills, API controls and syntax.
Target Linux CUDA hardware is not available for validation in this session.
