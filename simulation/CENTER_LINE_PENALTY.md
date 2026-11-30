# Center-line overshoot: penalty, no reset

Crossing the center line no longer causes arm_failure in SkillsEnv. This applies
to movement, CPU/GPU self-play, league training, league games and their viewers.
The learner receives -center_crossing_cost * control_dt * overshoot_metres.
Overshoot starts when the paddle edge crosses the line, matching the previous
boundary. Default 20 reward units per metre per second; adjust the common
Paddle beyond center line / metre / second slider. No positive credit is awarded
for the opponent crossing. Existing runs receive the new default on reload.

Whole-table outer edges, linkage separation and invalid physics still end a
rally. Goals and movement target success retain their usual behavior. League
games remain first to seven actual goals, with no evaluation rally time limit.
Movement targets remain on the robot half. No motor or geometry limits changed.

Stop and save; install program files retaining runs and environments; restart
training_ui.py and refresh the page. Resume the saved run to use this behavior.
Reward sliders update at the existing learning-batch/competition boundaries.
Older pending reward edits missing only the new field receive its default.

Validation: four targeted tests covering both modes, return to own half,
opponent crossing, outer boundaries and disabled penalty; six existing skill
checks covering goals, rewards, opponents and saving. Both CPU and MJX use this
same finish_step reward/termination logic. Actual CUDA hardware not tested here.
