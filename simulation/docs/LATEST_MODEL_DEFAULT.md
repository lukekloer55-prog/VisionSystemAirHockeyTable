# Continue from the latest trained run

Both CPU and GPU panels remember successful training launches (new or resumed).
Once that run has an available checkpoint, Start from trained model selects it.
The source points to the run, so the next stage loads its latest saved champion
or movement checkpoint, not a frozen copy from the time the dropdown changed.

Stop and save before creating the next stage. Choose New run, change the training
method, and give it a distinct name. CPU New run now preserves the source choice.
The remembered run is shared across both panels and survives server/browser
restarts. On first installation, the most recently saved available run is selected.
A launch with no checkpoint does not replace a usable source. Existing model
files and run lineage are unchanged. Manual older-model or untrained selections
are respected during polling until another training launch supplies a new default.

Install program files while stopped, retain runs and environments, restart
training_ui.py and refresh. Includes all previous guidance and solo-drill updates.
Validated with source-selection tests, browser selection/polling checks, Python/
JavaScript syntax checks, and existing GPU dashboard API tests.
