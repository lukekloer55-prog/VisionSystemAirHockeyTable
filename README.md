# Air hockey robot

This project has two applications. The **vision system** measures puck motion on a physical table. The **simulator** trains a five-bar robot arm to defend and shoot on a virtual table. Each application runs independently. The trainer uses simulated observations, and neither program sends commands to the physical motors.

| I want to… | Start here |
| --- | --- |
| Track a puck with the Jetson camera | [Vision setup and calibration](vision/README.md) |
| See direct and bank shot options | [Shot planner](vision/SHOT_PLANNER_SETUP.md) |
| Train a model or resume a saved run | [Simulation control panel](simulation/README.md) |
| Understand promotion checks and recovery | [Automatic progression](simulation/AUTOMATIC_PROGRESSION.md) |
| Review experiments and verification results | [Simulation guides and reports](simulation/docs/README.md) |

## Quick start

Run each example from the top of the repository on the corresponding computer.

### Training PC

With [uv](https://docs.astral.sh/uv/) installed, launch the CPU training panel.

```sh
cd simulation
uv run --extra train python training_ui.py
```

Open the local URL printed in the terminal. Choose **Automatic progression** to start a new model or resume one from `simulation/runs/`. The [simulation guide](simulation/README.md) covers the optional MJX backend, saved models and troubleshooting.

### Jetson

Check the camera software and prediction math without opening a video stream.

```sh
cd vision
python3 check_usb.py
python3 usb_tracker.py --self-test
```

Then choose a [camera profile](vision/README.md#choose-a-camera-profile) that matches the connected device. Calibrate before using the on-screen prediction.

## Updating an older checkout

The active applications now live in `simulation/` and `vision/`. The [previous layout](https://github.com/lukekloer55-prog/VisionSystemAirHockeyTable/tree/66604b2d4a77ef316cfac0a6fd5e18c077b54e1d) preserves the older root trainer, the trainer previously bundled with vision and the earlier camera scripts.

- If you already work in `simulation/` or `vision/`, keep using those folders. The cleanup leaves the active trainer and camera code unchanged.
- Before updating a training PC, use **Stop & save**, wait for the trainer to stop and back up the complete run folder. Runs created at the repository root stay in `runs/`. Check compatibility before copying an older run into `simulation/runs/`. Keep the original and avoid overwriting a run with the same name.
- If you ran the camera from the repository root, see [using existing calibration files](vision/README.md#existing-calibration-files). Local calibration files and checkpoints stay on the computer that created them.

[License](LICENSE)
