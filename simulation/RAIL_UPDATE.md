# Air hockey simulation · December 16 rail update

## Continue an existing run

1. On the training PC, use **Stop & save** and wait until the trainer and its supervisor have stopped. Keep a separate copy of the checkpoint if possible. Close the training server with Ctrl+C in its terminal.
2. Save **airhockey-rail-update.zip** in **Downloads** on that PC. Leave the file zipped. In the terminal, run the following commands.

```sh
cd ~/robotics/airhockey-sim/simulation
python3 ~/Downloads/airhockey-rail-update.zip
```

3. Wait for **installed and verified**. If you see a version mismatch, keep your existing files and the list of file names from the message. The installer checks the December 14 and December 15 reviewed versions and refuses to overwrite unrecognized changes. It backs up replaced files in a hidden folder beginning with `.before-rail-update-`. It leaves the runs and Python environments in place.
4. Start the panel again.

```sh
uv run --extra train python training_ui.py
```

5. Open the new panel link, select **Automatic progression**, choose your existing run under **Saved progression** and click **Resume saved progression**. Check for **Game rail braking enabled**. If the page looks unchanged, hard refresh it with Ctrl+Shift+R.

The first compatible resume backs up the saved checkpoint. A game-stage run rechecks the saved policies under the new controller before training continues. Allow time for the checks. The current stage keeps its speed level and starts a new confirmation streak. Earlier skills, the existing model and the experience count carry over.

## What changed

The reported slow-defense evaluation saved 28 of 32 shots. Four episodes ended with the paddle crossing a rail. The 2% limit on major exits and linkage failures allows zero such failures in a 32-episode check. The success threshold and the mechanical limits still apply independently.

- The game controller now reserves room to brake according to the paddle's outward speed and its distance to the rail. It checks the planned correction against the arm geometry and existing motion limits. Corrections count as restricted commands.
- During solo defense, the paddle waits farther inside the table and slows its retreat when there is no timed interception. Fast incoming shots have a lateral fallback when no timed intercept is reachable.
- Repeated high-save blocks that fail mechanical checks now trigger a recovery attempt after three qualifying blocks. Continuous training can retry with a refreshed learning rate and fresh examples when demonstrations are enabled. Earlier game demonstrations are excluded from rehearsal under the new controller.
- The panel shows the failed checks and more example seeds. Compare the major exit count and restricted commands as well as saves. A passing check still needs confirmation and the later independent tests.

## Verification scope

The update was exercised in local simulation with repeated incoming-shot scenarios, deliberately aggressive commands and a separate learned policy. The installer and resume checks use isolated copies. Actual results depend on your checkpoint, hardware and training history. The update does not establish readiness for physical operation.
