# Movement trajectory update

Standalone Movement now uses the same timed paddle trajectory system as game training. Enabled by default, with controls on both CPU and GPU pages. The path accelerates during travel, brakes toward zero endpoint velocity and retains the existing target-position, speed and hold-time completion conditions. Position/velocity tracking costs are charged per simulated second, not for collecting individual points.

Blue points show the path; the pink arrow shows target velocity. Both live sampled worlds and saved-policy replays display movement trajectories and arrival information. Tracking errors appear in the analysis details. CPU, hybrid CPU workers and MJX worlds share the environment logic.

Sampled paths must satisfy inverse-kinematics, joint-travel, angle and table checks. An unreachable final target retains ordinary target guidance without inventing a valid path or awarding trajectory credit. The full-half movement curriculum still includes unreachable targets; use Nearby or Wider movement stages for reachable practice. This is guidance, not a guarantee the learned policy completes every movement. Existing episode time limits remain.

Stop/save training, install these files alongside skills_env.py while keeping runs, restart the webpage server, and refresh. In Movement rewards, leave Smooth paddle trajectory guidance at 1. Old checkpoints retain the 36-input shape and load, but need further training with the newly active trajectory inputs. A new named run from your saved model preserves a comparison checkpoint. Set trajectory guidance to 0 to disable it.

This update changes experiment code fingerprints: existing factorial studies should be preserved as historical results; start a new study rather than mixing code versions. The factorial suite remains the six game-drill evaluation cases; this update does not add a separate movement factorial design.

Verification: movement path endpoints/zero terminal speed, observation purity, tracking costs, legacy controls, impossible-target fallback, live snapshot round-trip, MuJoCo overlay geometry, target hold completion, existing game/league checks, and a short CPU PPO train/save/reload/continue cycle. Native CUDA execution and real hardware tracking have not been validated here.
