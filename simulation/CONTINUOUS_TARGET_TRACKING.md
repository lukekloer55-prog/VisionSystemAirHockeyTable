# Continuous target tracking across training

Moving destinations now update the shared path reference every control step,
including movements smaller than the previous 5 cm replanning threshold. The
existing curve follows the destination without restarting its clock at every
small update. After arriving, the reference retains the destination's velocity
instead of requesting a stop at an outdated endpoint.

This shared behaviour applies to movement, approach, interception, setup and
recovery guidance in solo drills, self-play and league, through CPU and MJX
environments. A stationary destination still has zero final velocity. A committed
strike keeps its planned follow-through; changing its direction every frame would
interfere with hitting the puck. A large target jump, invalid path or substantial
velocity change triggers replanning rather than translating an unsafe path.

The slowly moving-puck drill uses measured puck velocity. Other changing guidance
destinations update the end of the curve continuously without treating changes
in a predicted interception point as physical puck velocity. Physical motor
limits and command guards remain active.
Movement settling is assessed against the current endpoint and relative velocity.
Progress rewards still compare to a fixed pre-step target, so puck motion alone
cannot earn progress credit. Accuracy, hold duration, speed promotion and success
thresholds have not been relaxed.

## Update and resume

Stop and save the run, stop the UI server, and back up the simulation directory.
Extract `plotclock-continuous-target-tracking.zip` into the existing simulation
directory, replacing program files but preserving runs, environments and assets.
Restart the UI and select the saved automatic progression:

```sh
cd ~/robotics/airhockey-sim/simulation
uv run --extra train python training_ui.py
```

The previous all-skills release is recognized for resume, with a backup before
migration. Saved weights are retained, readiness is remeasured, passing-check
counts reset, and teaching eligibility resets so corrected examples can be
generated. Older demonstration archives are excluded from rehearsal; they are
not deleted. Manual resumes retain learned weights, but manual teaching still
only runs when creating a new run. This fix does not instantly retrain an existing
policy or guarantee that it will complete the curriculum.

## Verification

Focused checks cover small moving-target updates across shared guidance phases,
non-restarting path clocks, continued target velocity, stationary settling,
committed strike behaviour, observation/endpoint consistency and known-release
resume. Existing regression tests cover training coordination and physical limits.

In the initial moving-puck teacher audit using the same 16 seeds, successful
approaches increased from 1/16 to 15/16. These are demonstration-controller
outcomes, not a claim about the user's saved policy. The saved successful example
replayed correctly. Historical `ALL_SKILL_TEACHING_AUDIT.json` results describe
the preceding release; they are not a fresh all-mode learning benchmark for
this update. CUDA performance and full unattended convergence remain unverified.

A separate learned-policy experiment improved moving-approach success from
23/64 to 44/64 after successful-example teaching. Two arm failures in the latter
evaluation exceed the 2% failure gate, so this candidate must not be promoted.
This is evidence of improvement, not completion or a replacement for testing the
user's own saved model.

The small same-seed defence-teacher audit regressed from 12/16 accepted examples
in the preceding release to 8/16 with continuous guidance (six arm failures and
two excessively restricted attempts were rejected). Universal guidance is therefore
not established as an across-the-board learning improvement. Failed examples are
excluded and promotion gates remain in place. Compare defence evaluations before
committing to a long unattended run; the prior installation and run backup remain
the rollback option. This limitation is not a result measured on the user's model.
