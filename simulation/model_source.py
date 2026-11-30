"""Read CPU or MJX movement checkpoints without importing JAX or CUDA."""
import hashlib
import json
from pathlib import Path
from dataclasses import asdict
from airhockey_env import Settings
from skills_env import SCHEMA, LEGACY_SCHEMA


def load_source(run):
    run = Path(run)
    if not (run / 'mjx_run.json').exists():
        from train_skills import Store
        state, folder = Store(run).load()
        model = folder / 'champion.zip'
    else:
        meta = json.loads((run / 'mjx_run.json').read_text())
        geometry = Path(__file__).with_name('plotclock_geometry.json')
        if meta.get('schema') != 'mjx-movement-experimental-v1':
            raise ValueError('Unsupported GPU checkpoint schema')
        if meta.get('geometry_hash') != hashlib.sha256(geometry.read_bytes()).hexdigest():
            raise ValueError('GPU checkpoint arm geometry differs from this installation')
        size = meta.get('observation_size', 24)
        if size not in (24, 36):
            raise ValueError('Unsupported GPU observation size')
        lineage = meta.get('lineage') or []
        if isinstance(lineage, dict):
            lineage = [lineage]
        state = dict(schema=SCHEMA if size == 36 else LEGACY_SCHEMA,
                     geometry=json.loads(geometry.read_text()), mode='movement',
                     settings=asdict(Settings(**meta.get('settings', {'action_angle_rad': .30})).validate()),
                     curriculum=meta.get('curriculum', {}), lineage=lineage,
                     total_steps=0, source_backend=meta.get('backend', 'MJX'))
        if (run / 'progress.json').exists():
            state['total_steps'] = json.loads((run / 'progress.json').read_text()).get('total_steps', 0)
        model = run / 'latest.zip'
    if not model.is_file():
        raise ValueError('No complete saved model in this run')
    return state, model
