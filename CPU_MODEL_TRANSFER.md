# Use a GPU-trained model on the CPU

Copy the entire saved run folder into simulation/runs. Open the main CPU page
(the address without /gpu), click New run, then choose Start from model.
GPU movement models appear with a GPU/CPU model label. Name a new run and start.
GPU self-play and league snapshot champions are also available as source models.
The old run remains unchanged; this creates a new CPU training stage.

MJX movement uses a planar collision approximation. CPU training uses the CPU
SkillsEnv physics, so evaluate the transferred policy and allow further learning.
Geometry and physical-settings checks remain enforced. Old 24-input policies
are migrated by policy_compat. A GPU or JAX installation is not needed to load
these learned weights on the CPU. Copy latest.zip AND mjx_run.json for GPU
movement, or the entire snapshot run folder for self-play/league.

Verification: source listing and UI launch arguments, real PPO CPU continuation,
saved checkpoint/lineage, unchanged source, and mismatched-geometry rejection.
