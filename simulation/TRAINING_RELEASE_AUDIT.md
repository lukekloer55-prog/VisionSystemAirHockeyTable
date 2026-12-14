# Training and checkpoint audit — 14 December 2026

This audit covers the training coordinator, learner construction, demonstrations,
CPU/MJX adapters, checkpoint transactions, transfer, and evaluation. It is a
software review with bounded simulation experiments, not a claim that every
curriculum stage converges or that the physical robot is ready.

## Confirmed defects and changes

| Defect | Change | Verification |
|---|---|---|
| A learned demonstration policy had to undergo another full PPO block even when it already met the task gates. An observed nearby policy fell from 100% to 75% success after additional PPO. | A passing demonstration policy, or the retained original if it already passes, receives independent readiness checks before further PPO. The same success, failure, guard, overshoot and time gates apply, along with earlier-skill retention. | New readiness tests; the learned seed-42 policy passed 160 fresh episodes without a teacher. |
| Stopping during this new audit could otherwise lose the pending verification and force PPO on resume. | Persist pending readiness in the committed checkpoint; resume repeats its independent checks. | Real coordinator/save/load test interrupts the audit, resumes, and promotes with zero extra PPO experience. |
| GPU self-play evaluation alternated sides by local worker index, so one or an odd number of workers biased assignments. | Alternate by global rally index and retain paired serve seeds. | One- and three-worker evaluator regression tests; equal policies playing a side-biased fake arena produce balanced scores. |
| GPU movement weights and physical/reward metadata were separate mutable files. | Commit champion and state with `Store`/`CURRENT.json`; `latest.zip`, `mjx_run.json` and `curriculum.json` remain compatibility mirrors. Resume and import prefer committed state. | Real PPO import/update/save/resume using a CPU adapter; stale mirror settings deliberately changed and verified not to alter resumed physics. |
| CPU league import could use default physical settings instead of its source model's settings; CPU imports could silently lose the MJX planar contact representation. | Inherit saved physical settings when no override is requested, inherit arm profile, and carry the contact representation into CPU workers and evaluators. | Import tests and worker geometry check. CPU physics remains CPU; this preserves the modeled contacts, not a claim of bit-identical integrators. |
| Malformed queued rewards could poison every restart. | Parse inside the transaction; record rejection and quarantine bad requests. GPU paths also quarantine malformed requests. | Broken JSON, lists and null requests rejected; a following valid update applies successfully. |
| A reward recommendation's minimum could exceed the advertised 20% adaptation bound. | Apply the 20% ceiling after considering the recommendation minimum. | A requested minimum of 100 remains capped at 2.4 from a weight of 2.0. |
| Malformed checkpoint JSON could cause uncontrolled mapping/type errors in UI and import. | Validate pointer/state objects and snapshot paths at `Store.load`. | Invalid types, traversal names and non-object states rejected with `ValueError`. |
| Polling old model metadata repeatedly printed migration warnings. | Add optional quiet metadata loading; actual import still warns by default. | UI status calls use quiet loading. |

The latest near-edge source fingerprint is recognized for resume only with the
same runtime, geometry and observation schema. Upgrade snapshots are copied and
verified before continuation. Measurement version is 9; demonstration version is
7, preventing old demonstration archives from silently re-entering rehearsal.

## Readiness checks

For a demonstration-assisted policy that passes the initial evaluation, the
coordinator runs the configured number of fresh checks (normally three of 32
episodes) and a larger final audit (normally 64 episodes). Every check must pass.
Prior stages are also evaluated with their retention gates. No teacher acts in
these evaluations. Failure continues normal training; STOP preserves the policy
and pending verification. Passing increments the speed level or promotes the
stage exactly as the PPO path does, with a milestone checkpoint first.

The ordinary PPO and rollback path remains available. This change prevents an
unnecessary update from destroying an already demonstrated skill; it does not
prove that subsequent PPO updates or later-stage transfer can never regress.

## File review inventory

| Files | Reviewed responsibilities |
|---|---|
| `train_progression.py`, `progression.py` | Stage configuration, immutable gates, rollout/evaluation boundaries, rollback isolation, reward trials, recovery, speed promotion, STOP/save/resume, self-play handoff and source/runtime migration. |
| `skill_demonstrations.py`, `movement_demonstrations.py`, `teach_bootstrap.py` | Successful-episode filtering, learner-state prefixes, actor fitting, validation selection, archive/rehearsal contracts, cancellation and clone isolation. The old movement-only fitting helper remains for its historical learning test; production uses verified `fit_skills`. |
| `train_skills.py`, `train_league.py`, `train_gpu_league.py`, `train_mjx_movement.py` | Policy and optimizer loading, source transfer, worker counts, pool freezing, candidate phases, match selection, callbacks and checkpoint consistency. |
| `parallel_training.py`, `hybrid_movement.py`, `mjx_movement.py` | Worker startup, common observation/action interfaces, CPU/GPU combination, opponent pools, terminal observations, truncation flags, automatic resets and host/device synchronization. |
| `training_callbacks.py`, `policy_compat.py`, `model_source.py`, `skills_controls.py` | Legacy checkpoint callbacks, obs24-to-obs36 migration, source metadata, reward transactions and validation. |

CPU tests exercise actual optimizer updates and committed saves. Tests that use
a CPU adapter for GPU coordinator logic are explicitly not CUDA tests. Local
JAX/MJX CPU checks can validate the adapter and data contract, but GPU throughput,
CUDA compatibility, long unattended operation on the user's PC, and end-to-end
mastery of all stages require separate evidence.

## Evidence files

Nearby movement results (nameplate simulated settings, CPU reference physics,
64 held-out episodes per learned policy):

| Policy initialization seed | Held-out successes | Arm/physics failures | Separate readiness result |
|---|---:|---:|---|
| 42 | 64/64 | 0 | Passed all four checks, 160/160 successes. |
| 43 | 60/64 | 0 | Passed all four checks, 157/160 successes. |
| 44 | 63/64 | 0 | Blocked on the third check: overshoot 90th percentile 2.9 exceeded the limit of 2, despite 30/32 successes. |

Seeds 43 and 44 started from new untrained policies, whose baseline success was
0/32. Seed 42 was the previously trained audit policy, re-evaluated through the
new readiness path. These results demonstrate both improvement and a gate that
continues to reject inadequate settling; they do not promise every initial
policy will immediately pass. The eight focused release regression tests and
21 progression tests passed. The overall project suite is recorded separately.

Development results are recorded in `work/readiness-release.json`,
`work/release-learning-seeds/learning-43.json`,
`work/release-learning-seeds/learning-44.json`,
`work/release-training-tests.log`, and `work/audit-progression-tests.log` in the
development workspace. The release report should summarize their completed
results; these development paths are not installed application requirements.

The nearby movement experiments assess a small initial skill and cannot be
generalized to defense, shots, self-play or physical hardware performance.
