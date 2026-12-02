# Movement model import fix

GPU league/self-play runs publish both CURRENT.json and mjx_run.json. The
importer now prioritizes CURRENT.json and the committed champion/state.json.
Movement accepts matching movement, self-play and league champions as a new
training stage. Original checkpoints remain untouched. GPU and CPU importers
share mode/schema/geometry validation. Resume retains its saved mode.

New movement manifests store full JSON geometry. Legacy geometry hashes accept
LF/CRLF line-ending differences only; genuine dimension differences are rejected.
Unsupported schemas and missing committed model files are rejected.

Install this full package into simulation, retain runs and virtual environments,
restart training_ui.py and refresh the browser. Choose New run, Movement, a new
name, and the old model under Start from trained model. Do not resume the failed
new run. All first-to-seven League changes are included.

Validation: real PPO transfer and continued learning/save for all three source
modes through CPU-backed test worlds, unchanged original checkpoint, copied
physical settings, committed champion selection, line-ending handling, and
rejection of changed geometry. Actual CUDA execution not available locally.
