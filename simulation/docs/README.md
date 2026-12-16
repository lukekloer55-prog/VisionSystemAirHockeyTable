# Simulation guides and reports

Start with the [training panel](../README.md) for current commands. Run examples from `simulation/`. The feature notes record how individual versions worked. Older ZIP instructions and test results refer to their original releases.

| For questions about | See |
| --- | --- |
| What the model learns next | [Automatic progression](../AUTOMATIC_PROGRESSION.md) |
| Why a high save rate might still fail a stage | [Promotion checks](../PROGRESSION_UPDATE.md) |
| How the paddle slows near a rail | [Braking and recovery](../RAIL_UPDATE.md) |

## Training and progression

- [Movement and continuous self-play](SKILLS_TRAINING.md)
- [Continuous, hands-free simulation training](HANDS_FREE_PROGRESSION.md)
- [Successful demonstrations and progressive speed](ALL_SKILL_TEACHING.md)
- [Training drills and diagnostics](EFFECTIVE_TRAINING.md)
- [Solo defense and attacking practice](SOLO_TRAINING.md)
- [Defensive play and guided shot training](TACTICAL_TRAINING.md)
- [Always-guided, defense-first training](ALWAYS_GUIDED.md)
- [Staged play and training analysis](STAGED_ANALYSIS.md)
- [Paddle trajectories and factorial experiments](TRAJECTORIES_FACTORIAL.md)
- [Parallel league training](LEAGUE_TRAINING.md)
- [First-to-seven league games](LEAGUE_FIRST_TO_SEVEN.md)

## Compute and saved models

- [GPU and shared CPU + GPU movement training](MJX_TRAINING.md)
- [Shared CPU + GPU movement training](HYBRID_TRAINING.md)
- [GPU self-play, league and unattended operation](GPU_LEAGUE.md)
- [MJX-JAX compatibility experiment for the GTX 1070 Ti](MJX_BENCHMARK.md)
- [Continue from the latest trained run](LATEST_MODEL_DEFAULT.md)
- [Use a GPU-trained model on the CPU](CPU_MODEL_TRANSFER.md)
- [Movement model import fix](MODEL_IMPORT_FIX.md)

## Arm geometry, motion and guidance

- [PlotClock arm simulation](PLOTCLOCK_SETUP.md)
- [Expanded joint travel](JOINT_TRAVEL.md)
- [Front-corner reach correction](FRONT_CORNER_REACH.md)
- [Near-edge approach correction](NEAR_EDGE_APPROACH.md)
- [Consistent observations, transfer and arm command checks](CONSISTENT_CONTROL.md)
- [Approach, braking and holding a target](MOVEMENT_TEACHING.md)
- [Movement trajectory update](MOVEMENT_TRAJECTORIES.md)
- [Continuous target tracking across training](CONTINUOUS_TARGET_TRACKING.md)
- [Puck-clear approach paths](PUCK_CLEARANCE_PATHS.md)
- [Complete curved approach guidance](COMPLETE_CURVED_APPROACH.md)
- [Center-line overshoot and penalties](CENTER_LINE_PENALTY.md)

## Manual and legacy workflows

- [Manual training, saved runs and parallel workers](MANUAL_WORKFLOWS.md)
- [Legacy rally trainer setup](TRAINING_SETUP.md)

## Reviews and validation

- [December 14 release review](reports/RELEASE_REVIEW.md)
- [Training and checkpoint audit — 14 December 2026](reports/TRAINING_RELEASE_AUDIT.md)
- [Physics and installation audit — 2026-12-14](reports/PHYSICS_VALIDATION.md)
- [Guidance and movement review — 14 December 2026](reports/GUIDANCE_RELEASE_AUDIT.md)
- [UI, replay and operations review — December 14, 2026](reports/UI_OPERATIONS_AUDIT.md)
- [Progression recovery audit - December 8, 2026](reports/PROGRESSION_RECOVERY_AUDIT.md)
- [Initial validation results](reports/VALIDATION.md)

## Recorded results

These JSON reports describe earlier test runs. The two verification logs use `%USERPROFILE%` in place of the local Windows home directory. Run [the verification suite](../README.md#verify-the-installation) to measure the current checkout.

- [ALL_SKILL_TEACHING_AUDIT.json](reports/ALL_SKILL_TEACHING_AUDIT.json)
- [CACHE_VERIFICATION.json](reports/CACHE_VERIFICATION.json)
- [MOVEMENT_TEACHING_AUDIT.json](reports/MOVEMENT_TEACHING_AUDIT.json)
- [RELEASE_BEHAVIORAL_EVIDENCE.json](reports/RELEASE_BEHAVIORAL_EVIDENCE.json)
- [VERIFICATION_CPU.json](reports/VERIFICATION_CPU.json)
- [VERIFICATION_MJX_CPU.json](reports/VERIFICATION_MJX_CPU.json)
