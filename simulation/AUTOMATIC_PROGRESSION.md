# Automatic training progression

Continuous runs now begin nearby movement with demonstration-assisted learning.
See MOVEMENT_TEACHING.md for the algorithm, measured results and update instructions.

Automatic progression now defaults to continuous operation. Existing policy weights, physics and rewards are retained on recognized upgrades. Ordinary manual training modes are unchanged. See HANDS_FREE_PROGRESSION.md for the updated operating procedure.
It starts a fresh 36-input policy and trains nearby movement, wider movement,
stationary-puck approach, moving-puck approach, slow defense, varied-speed defense,
stationary contact direction, moving contact direction, stationary straight shots,
moving straight shots, stationary bank shots, moving bank shots, stop-and-return,
then self-play.

**Updating an existing progression?** Stop and save first. After installing the
update and restarting the server, select the saved run and resume it. The trainer
verifies a backup on recognized upgrades. Game drills recheck the current policy
and any saved best policy before learning continues. An older combined failure
percentage cannot establish why an episode ended.

## Install and start

Stop and save existing training. Extract the complete update into your simulation
folder, replacing source files while keeping `runs` and your virtual environments.
Restart the webpage server and refresh:

```bash
cd ~/robotics/airhockey-sim/simulation
uv run --extra train python training_ui.py
```

Choose **Automatic training progression — start to self-play** at the top of either
training page. Give the fresh model a new name. GPU defaults to 256 worlds + 0 CPU
worlds, the user's previously fastest benchmark configuration. CPU-only supports
1–32 worlds (limited by available cores in the page). GPU requires the existing
`.venv-mjx` environment; there is no silent fallback. Extra CPU worlds share the
active policy. More worlds do not necessarily mean faster learning.

Click Start fresh progression. No source model is used: this curriculum is intended
to learn the consistent observation contract from the ground up. All stages retain
the same physical settings and policy parameters. Only the task and approved reward
weights change. Existing manually trained models remain available on the normal pages.

## Fixed training contract

The initial physics uses the existing nameplate profile (2.39 N.m, 750 W, simulated
Kp 25, Kd 0.4, command slew 8 rad/s), full +/-pi motor command range and the planar
contact proxy shared with MJX. Those gains are simulation tuning, not measured servo
dynamics. They are NOT automatically adjusted. A model that repeatedly encounters
mechanical failures restores the best available checkpoint and uses a conservative recovery trial; it does not increase pursuit rewards or relax mechanical gates.

Advisory paddle paths start at 0.65 m/s and 1.5 m/s². With adaptive speed enabled,
each drill has three levels up to the configured maxima (defaults of 1.5 m/s and
4 m/s²). Each level requires promotion checks. The shot-speed target is 1 m/s.
These are conservative starting choices, not proven optimal settings or guaranteed
actual paddle speeds. The movement task requires 0.30 seconds within 15 mm and below
0.12 m/s relative speed. Moving-puck approach has no paddle collision, as before.
Contact drills use five desired angles (-45, -22.5, 0, 22.5, 45 degrees) distributed
across training worlds and evaluation episodes. Bank/straight success uses the
existing actual goal/contact/bounce conditions, not proximity to a displayed line.

## How promotion works

Default training blocks contain 262,144 environment transitions. Each block is
followed by 32 deterministic evaluation episodes in CPU reference physics with the
same planar proxy and fixed curriculum. Evaluation does not train the policy, adapt
reward weights, or consume training random seeds. GPU solver agreement is still an
empirical validation requirement; the CPU reference check is deliberately separate.

Required success is 90% for nearby movement, 85% for wider movement and approaches,
80% for defense and stationary contact, 75% for moving contact and stop-and-return,
and 70% for straight and bank shots. Restricted commands must stay at or below
25% in all drills. Movement additionally
requires <=2 target crossings at the 90th percentile and mean successful completion
within 80% of the episode limit. Target crossings count consecutive near-target
error vectors whose dot product changes to negative; this is a simple overshoot
indicator, not a complete frequency-domain stability analysis.

### Failure checks

Every arm or physics failure still ends the episode, counts as unsuccessful
and receives its original penalty. The dashboard shows two comparisons.

| Evaluation | Total failure limit | Other requirements |
|---|---|---|
| Movement and approaches | 2% | No invalid physics or unknown causes |
| Simulated game drills | 10% | Larger or faster exits and linkage separations combined must stay at or below 2%. No invalid physics or unknown causes |
| Strict comparison for every drill | 2% | No invalid physics or unknown causes |

Only a paddle edge at most 2 mm past the rail with an outward speed at most
0.10 m/s qualifies as a minor table exit. At corners both rails must qualify.
An episode with linkage separation cannot count as a minor exit. The thresholds
are simulation training choices. A passing result gives no clearance for hardware.

With 32 episodes, three minor exits fit within 10% and four exceed it. One
linkage separation or larger or faster exit exceeds 2%. With 64 episodes, at
most six total failures can pass, including at most one larger or faster exit
or linkage separation. See **Last gate decision → Checks and failure details**
for the stage, speed level, measured limits, retention results, failure counts
and example seeds. The decision remains visible while another block runs.

These finite-sample proportions are engineering gates, not statistical guarantees.
Default promotion needs three consecutive passing checks. Each also retests ALL
earlier skills at the same physical/task settings with a 10-percentage-point success
tolerance and unchanged mechanical/settling gates. A forgotten skill schedules a
rehearsal block before further promotion. A fresh set of 64 audit episodes must pass
the current skill before advancement. Reward recommendations never use that audit.
Repeated reference seeds make regressions comparable; fresh audits reduce, but do
not eliminate, adaptive overfitting to the tests. There is no claim of full-table
reachability or physical readiness based on these simulated gates.

## Automatic reward trials

The existing recommendation engine examines up to 500 completed training episodes,
requiring at least 30 with matching settings. Only one approved shaping weight changes
at a time, by at most 20%, and only when the stage is not passing:

| Weight | Allowed automatic range |
|---|---|
| Braking cost | 0.5–8 |
| Tactical progress | 1–8 |
| Puck pursuit | 0.1–2 |
| Shot alignment | 0.5–4 |
| Defensive positioning | 0.5–8 |

The next block tests the adjustment. If success falls by over ten percentage points,
failure rate rises over two points, or the composite comparison score drops over 0.10,
the policy, optimizer and weights are restored. The rejected setting is not retried in
that stage. Retained trials mean 'did not exceed the regression threshold', not proven
causal improvement. Learning noise can still affect decisions.

When comparing two passing game policies for rollback, the trainer excludes
minor exits from the mechanical regression calculation. They still cost reward,
reduce success and lower checkpoint quality. A policy that passes the current
skill takes priority over one that misses its gates. Earlier skills and the
fresh audit still have to pass before a speed increase or promotion.

Separately, a moderate
regression against the best current-stage policy gets one additional training block
to recover, without new reward trials or promotion. Two consecutive regressed checks
trigger rollback. A success/composite drop over 0.30, mechanical failure increase over
two percentage points, or restricted commands over 50% triggers immediate rollback.
Every policy or reward rollback halves the next PPO learning rate, starting at 0.0003
and stopping at a floor of 0.00001. The current rate is saved and shown on the page;
restoring an older best checkpoint cannot reset it to the original aggressive rate.
Budgets and all promotion gates remain unchanged. This avoids identical-rate retries;
it does not guarantee that a timeout-heavy policy will improve.
Reward-only changes reuse the existing physics environments and MJX compiled function;
task-stage changes still create the appropriate environment. Contact-direction targets
are retained when updating shaping weights.

Goal rewards, success definitions, failure penalties, guard settings, physical limits,
episode durations and promotion thresholds cannot be loosened by the optimizer.
Training reward is never the promotion score. The comparison score combines success,
failures, restricted commands and overshoot; it does not replace the explicit gates.
The page lists every change and rollback. Continuous recovery may trial bounded learning-rate/entropy settings independently of reward tuning. Disable automatic reward trials before creating
a new run if a fixed-reward experiment is desired. Saved configurations are immutable.

## Budgets, stopping and resuming

Default recovery limits: 40 blocks per attempt or 12 blocks without meaningful comparison-score improvement. Three consecutive evaluations with >20% mechanical failure or >50% restricted commands also trigger recovery. In continuous mode, restore the best available policy, start another bounded optimizer trial and keep training the same skill. No stage is bypassed. With continuous mode explicitly disabled, these limits instead save and stop with needs_attention.

Stop & save works during training and evaluation. PPO checkpoints are committed at
completed update boundaries (approximately every minute when rollouts permit), after
blocks, and at curriculum decisions. A stop can save partial rollout experience in
the step counter without a corresponding PPO update. On resume a new block begins;
unfinished evaluation is repeated and training environment/RNG state is not restored
bit-for-bit. An interrupted block still counts toward the stage budget. Crash recovery
uses the last committed snapshot and can lose work after that checkpoint.

Keep three recent snapshots, a current-stage best policy, a reward-trial rollback
policy when needed, and one milestone per passed stage. Logs/decision history are
bounded. At least 512 MiB free disk is checked before progression snapshots. Avoid
changing code/runtime during a progression: resume validates a source fingerprint,
package versions, geometry and observation schema. Restoring the original software
or starting a separate manual run from the checkpoint is required after mismatch.
The continuous update recognizes the original progression release and both recovery releases, including their exact known Linux line-ending variants, by source fingerprint only,
and still requires identical runtime, geometry and observation schema. Before migrating
those releases it copies and verifies the committed snapshot before atomically publishing
`before-recovery-update-<snapshot hash>` inside the run directory. An incomplete or
changed backup is rejected rather than trusted. Resume the saved progression after installing the
update; a fresh model is not required. Unknown source revisions remain rejected.

Browser closure does not stop training. For server-independent operation, stop and save, then select the saved progression on Performance & unattended operation and start its dedicated Linux service. Enable user lingering there for logout/reboot persistence. The service runs progression_supervisor.py, which retries failures with backoff and honors STOP. Ordinary page-launched training still stops when its server closes. Keep the PC powered and prevent sleep. No seven-day soak test or native CUDA validation was performed on the development host.

## Self-play handoff and visualization

After all thirteen solo gates, the coordinator creates `YOUR-RUN-selfplay`, initialized
from the trained checkpoint and fixed physical settings. It resumes this child on
later launches. The existing candidate/champion self-play trainer runs indefinitely;
this is self-play, not an automatic switch into the separate historical league mode.
Reward auto-tuning ends at the solo curriculum boundary: self-play retains the final
weights and existing champion selection. A solo gate pass means ready to ATTEMPT
self-play, not fully trained for all opponents or ready for real motors.

The parent page forwards stop/save requests and displays the child's log. Open the
regular CPU or GPU arena to see that child's tournament metrics. Child failure is
reported rather than hidden; resume uses its committed checkpoint. Graceful stopping
is attempted for 60 seconds, followed by termination and (after 90 seconds) killing
a nonresponsive child. On Linux its process group is terminated too. Hard termination
can lose uncommitted work; no system can promise recovery from disk failure.

Replay checkpoint opens a frozen saved snapshot on the training PC, using matching
proxy physics. Close/reopen to see a newer snapshot; it is not live training video.
Download checkpoint & report exports current policy/rollback models, configuration,
status and event logs. Stage milestones and the separate self-play folder are not
inside this download: back up the whole run directory plus its self-play sibling to
retain every stage. Existing general export/view controls still work for checkpoints.

The readiness panel distinguishes the latest evaluated policy from the best saved
policy, because the last evaluation may belong to a rejected checkpoint. Movement
timeouts are split into never reaching the target tolerance, entering it only above
the speed limit, or entering slowly but failing to hold position. Mean closest and
final distances are recorded. These diagnostics do not change rewards or success gates.

## Validation

`check_progression.py` exercises config/gate validation, immutable objectives,
bounded reward recommendations, all stage environments, a real deterministic CPU
evaluation, real PPO train/save/resume, rollback, rehearsals, synthetic promotion
and self-play launch, and direct authenticated dashboard handlers. Promotion tests
inject known evaluation outcomes; they demonstrate orchestration, not successful
learning. Real CUDA, native viewer interaction, long learning runs and seven-day
endurance require testing on the training machine.

Development validation completed: 14 progression tests, 29 existing staged/game/
league regression tests, five consistent-control tests and five movement-trajectory
tests passed. A separate real CPU test initialized self-play from a progression-format
checkpoint, trained both candidates, completed a paired match, saved and resumed for
another round. These deliberately short matches ended in draws and do not demonstrate
playing skill. All Python sources parsed; dashboard JavaScript passed syntax checking.
The page handlers were exercised directly without claiming a live browser or native
viewer inspection. The full update archive was checked for ZIP integrity.
