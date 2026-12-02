# First-to-seven league games

Install the package contents into simulation, retaining runs and both virtual
environments. Restart training_ui.py, refresh the browser and select League.
This applies to CPU League and GPU/hybrid League. Self-play tournament mode
retains its existing rally-count rules; create a new League stage to switch.

League evaluation now plays until one policy scores seven actual goals.
Only outcome=goal scores. Arm failures, escapes and invalid physics reset the
rally without awarding a goal. Physical validity checks and motor limits remain.
League evaluation has no elapsed rally/game limit. Training rollouts retain
bounded episodes for learning; these limits are not servo speed limits.
If neither policy scores, the game can remain in progress indefinitely. Stop
and save remains available. This cannot guarantee tournament throughput for
untrained policies that fail repeatedly or never score.

Each completed rally saves league_game.json, including scores, failures and the
next serve index. Interrupted rallies replay from their serve; completed goals
are preserved. Both download exports include the score file. The browser shows
the current/last game score, and the GPU live viewer shows evaluation states.
League standings award one point per won game. Existing saved leagues keep
weights and training progress but re-evaluate any unfinished tournament's old
rally-count results under the new scoring rules on first resume.

Validation: five goal-game tests (side mapping CPU/GPU adapters, goal-only scoring,
stop/resume, 6-6 to 7-6, old/new servo profiles past an elapsed rally limit,
promotion points); five existing league rule tests; real PPO coordinator test
through two rounds and resume using CPU test worlds and scripted evaluation
goals. CUDA hardware and a week-long run have not been tested locally.
