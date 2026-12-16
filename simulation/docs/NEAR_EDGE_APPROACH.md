# Near-edge approach correction

The viewer message "no complete puck-clear curve" did not distinguish a failed
curve search from an unreachable target. A reproducible near-edge case had a
valid target and a valid corridor, but the normal-offset cubic search missed it.
The planner now uses a polygon route to seed additional full cubic candidates
when the initial search fails. It still follows one complete curve to the final
target, never separate stop-and-start polygon legs.

Physical verification exposed a second issue: routes could pass too close to the
175-degree distal-link configuration limit, and simulated tracking drift could
carry the paddle beyond the near edge. Non-contact approach/setup planning now
reserves three degrees from both existing tip-angle bounds. This tightens route
selection; physical geometry, joint limits and failure checks are unchanged.

The planner reports separate reasons for an invalid endpoint, invalid current
paddle position, target inside puck clearance, or no complete curve found.
Some bottom-centre points remain excluded by the existing arm-configuration
limits. This update does not promise every table position is reachable.

## Verification

- A 15-point near-edge geometric audit previously rejected two reachable
  left/right targets. The added search found routes to both; the two genuinely
  invalid centre targets remained rejected.
- Native and planar-proxy simulated approaches to left/right targets at x =
  +/-0.18 m, y = -0.9179 m all reached the target after adding the planning
  margin. These targets are 10 mm inside the paddle-centre table boundary.
- All four physical trials completed in 10.7 simulated seconds at a conservative
  0.25 m/s planned speed cap and 0.5 m/s² acceleration cap. Final target error
  was approximately 11.34 mm, minimum puck/paddle centre separation 96.39 mm
  versus 85.85 mm contact distance, and the puck stayed stationary. This does
  not establish high-speed interception performance.
- Regression tests include both edge routes, dense curve workspace samples,
  puck clearance and separate failure reporting. This is simulation validation,
  not physical-hardware certification or proof of policy convergence.

## Install and resume

Stop/save training and stop the UI server. Back up the simulation directory.
Extract `plotclock-near-edge-approach.zip` into the existing simulation directory,
preserving runs, environments and CAD assets. Restart the server and resume the
saved automatic progression. No new model is required.

The preceding complete-curved-route release is recognized. Learned weights are
retained; readiness and teaching eligibility are refreshed. Demonstration version
6 prevents earlier route examples from being rehearsed; their files are retained.
This ZIP is a local update package, not a Git push.
