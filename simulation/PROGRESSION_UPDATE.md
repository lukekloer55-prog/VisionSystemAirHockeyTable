# Automatic progression update • December 15, 2026

## Resume the same model

1. Click **Stop & save** and wait until training has stopped. Stop the web
   server with Ctrl+C. If you use a dedicated training service, stop it too.
2. Save `airhockey-progression-update.zip` in Downloads on the training PC.
   In a terminal, run these commands from the existing installation.

   ```fish
   cd ~/robotics/airhockey-sim/simulation
   python3 ~/Downloads/airhockey-progression-update.zip
   ```

   The installer recognizes the December 14 reviewed simulation. It checks the
   training sources first, saves copies of changed files and leaves `runs` and
   virtual environments alone. If it reports a version mismatch, keep the original
   installation and saved runs. Do not force a partial upgrade.
3. After the installer reports success, restart the server.

   ```fish
   uv run --extra train python training_ui.py
   ```

4. Refresh the training page. Open **Automatic progression**, choose the existing
   entry under **Saved progression**, and click **Resume saved progression**.
   The trainer verifies a backup of the checkpoint on a recognized upgrade.
   Any change in the saved runtime, geometry or observation schema blocks resume.

## Read the result

During a game drill the first review replays reference cases with the current
policy and the saved best policy if available. Completed stages and experience
counts carry over. The current confirmation streak starts over because earlier
checks did not record why the arm failed. A qualifying policy goes straight to
independent tests, including earlier skills, before more PPO updates.

Open **Last gate decision → Checks and failure details**. Compare the stage,
speed level and episode count with the current activity. Passing a speed level
can raise the speed while keeping the same drill name. The report identifies
the blocking check and shows example seeds for affected episodes.

For slow defense, 28 saves in 32 episodes clears the 80% success requirement.
Three minor table exits can pass the game training check. Four cannot.
One linkage separation or larger or faster exit also blocks that 32-episode
check. All exits still end the episode with the existing failure penalty.
Unknown causes and invalid physics always block advancement. See
`AUTOMATIC_PROGRESSION.md` for exact limits and the separate strict comparison.

These checks apply only to simulated training. They do not validate real hardware.
