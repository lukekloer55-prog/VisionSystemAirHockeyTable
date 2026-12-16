# Air hockey simulator

The trainer uses MuJoCo to simulate a five-bar arm, a paddle and a puck. A shared PPO policy maps 36 observations to two motor commands. CPU training runs on the training computer. The optional MJX backend uses a planar contact approximation to run many worlds in parallel.

## Open the training panel

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/) installed.

```sh
cd simulation
uv run --extra train python training_ui.py
```

Use the local address printed in the terminal. Leave the server running while the browser is closed. All commands in the guides assume the working directory is `simulation/`, even when the guide is in `docs/`.

| Goal | Action |
| --- | --- |
| Train from scratch | Choose **Automatic progression** and **Start fresh progression**. |
| Continue an existing model | Under **Saved progression**, choose your run and select **Resume saved progression**. |
| Practice a specific skill | Open the [manual training guide](docs/SKILLS_TRAINING.md) or [solo drills](docs/SOLO_TRAINING.md). |
| Run unattended | Follow [continuous operation](docs/HANDS_FREE_PROGRESSION.md) after saving a checkpoint. |
| Use the GPU | Check [MJX installation](docs/MJX_TRAINING.md) and [hybrid training](docs/HYBRID_TRAINING.md) before starting a GPU run. |
| Compare models | See [league play](docs/LEAGUE_TRAINING.md) and [GPU leagues](docs/GPU_LEAGUE.md). |

## How a run advances

[Automatic progression](AUTOMATIC_PROGRESSION.md) starts with nearby targets, then adds wider movements, puck approach, defense, controlled contact, straight shots, bank shots, stop-and-return and self-play. [Demonstrations](docs/ALL_SKILL_TEACHING.md) provide successful examples. Separate evaluations test the learned policy and previously learned skills.

If the success rate looks high but the stage stays the same, open **Last gate decision → Checks and failure details**. Review the failure counts and example seeds. A high save rate can coincide with too many table exits. The [gate guide](PROGRESSION_UPDATE.md) explains the limits. The [rail update](RAIL_UPDATE.md) describes the braking and recovery behavior already included in this checkout.

## Protect saved models

Use **Stop & save** and wait for the trainer to stop before changing program files. Back up the entire `runs/<run-name>/` folder. Keep the model, optimizer and metadata together. Leave `.venv/`, `.venv-mjx/` and `runs/` on this machine. See [manual workflows](docs/MANUAL_WORKFLOWS.md) for replay, renaming and older rally models.

## Verify the installation

From `simulation/`, run the standard checks.

```sh
uv run --extra train python verify_project.py --output verification-report.json
```

Add `--integration` for CPU training, save and resume, import, worker, league and experiment checks. The MJX tests run in the separate MJX environment with `--mjx-device cpu` or `--mjx-device gpu`. Use the GPU option to verify CUDA on the target machine.

[Simulation guides and test reports](docs/README.md) document the measured geometry, experimental settings and validation limits. The simulator does not use live camera images or drive the physical motors.

[Project overview](../README.md) · [Vision system](../vision/README.md)
