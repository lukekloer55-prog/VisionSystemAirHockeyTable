# Vision system

The tracker uses OpenCV to locate the yellow puck, correct the camera perspective and estimate the puck’s motion in table coordinates. It draws predicted wall reflections and possible shot paths. The overlays help an operator inspect the tracking and shot geometry.

Run the commands below from `vision/` on the Jetson. Use the system Python with NumPy and a GStreamer-enabled OpenCV build. The camera diagnostics and exposure controls use `v4l2-ctl` from `v4l-utils`.

## Check the software

```sh
python3 check_usb.py
python3 usb_tracker.py --self-test
```

The first command uses simulated camera responses. The second checks trajectory prediction and shot geometry. Both work without a connected camera.

## Choose a camera profile

Run `v4l2-ctl --list-devices` to find the USB device. The two USB launchers have different default paths. Override the path with `--usb-device /dev/videoN`, replacing `N` with your device number.

| Camera | Launch command | Default configuration |
| --- | --- | --- |
| Jetson USB with hardware decoding | `python3 usb_1080p.py` | `/dev/video0`, 1920 × 1080 MJPG, BGRx, profiling enabled |
| USB with software decoding | `python3 usb_tracker.py` | `/dev/video1`, 1280 × 720 MJPG |
| CSI | `python3 airhockey_shot_tracker.py` | CSI source with the full-table tracker |

Both USB profiles request 120 frames per second. Check the delivered frame rate with a 20-second capture before judging tracking speed.

```sh
python3 usb_1080p.py --test-camera --test-camera-seconds 20
```

For the software profile, substitute `usb_tracker.py`. If the hardware decoder is unavailable, try `python3 usb_1080p.py --usb-decoder software` at the same resolution. See [USB setup](USB_120FPS_SETUP.md), [profiling](USB_PERFORMANCE_SETUP.md) and [camera-free validation](USB_VALIDATION.md).

## Calibrate and track

1. Fix the camera in position with all four corners visible. Select the tracker window and press **C** to recalibrate.
2. Place the puck at each corner, click its center in the raw view and press **1** for far left, **2** for far right, **3** for near right and **4** for near left. Press **Enter** after all four points.
3. Verify the corrected view against known positions on the table. Press **S** to save settings. **H** cycles direct and bank shots, **G** sets the goal opening and **Q** quits.

The [shot planner guide](SHOT_PLANNER_SETUP.md) explains calibration, color settings and how to read the overlays.

## Existing calibration files

The full-table tracker uses `usb_table_calibration.json` for USB, `full_table_calibration.json` for CSI and `shot_goal.json` for goal overrides. To reuse files saved at the old repository root with the same camera profile, supply explicit paths. For example, if both files exist for the software USB profile, run

```sh
python3 usb_tracker.py --config ../usb_table_calibration.json --goal-config ../shot_goal.json
```

Recalibrate after moving the camera or changing the capture geometry. The [standalone calibrated tracker](AIRHOCKEY_SETUP.md) uses a separate rectangle and calibration format. To open an existing root calibration with that tracker, run `python3 airhockey_calibrated.py --config ../table_calibration.json`.

[Project overview](../README.md) · [Simulation and training](../simulation/README.md)
