"""Read CPU or MJX movement checkpoints without importing JAX or CUDA."""
import hashlib
import json
from pathlib import Path
from dataclasses import asdict
from airhockey_env import Settings
from skills_env import SCHEMA, PREVIOUS_SCHEMA, LEGACY_SCHEMA, compatible_schema


def uses_planar_proxy(state):
    """Preserve the contact representation when transferring between CPU and MJX."""
    return bool(state.get('planar_proxy') or state.get('source_backend') or state.get('backend')=='mjx-league-v1')


def geometry_matches(meta, geometry_file=None):
    geometry_file = geometry_file or Path(__file__).with_name('plotclock_geometry.json')
    raw = geometry_file.read_bytes()
    if 'geometry' in meta:
        return meta['geometry'] == json.loads(raw)
    # Older movement manifests stored only byte hashes. Accept only known
    # newline encodings of these same bytes, never an arbitrary old hash.
    lf = raw.replace(b'\r\n', b'\n')
    return meta.get('geometry_hash') in {
        hashlib.sha256(data).hexdigest() for data in (raw, lf, lf.replace(b'\n', b'\r\n'))
    }


def load_source(run,warn=True):
    run = Path(run)
    # League/self-play also publish mjx_run.json, but CURRENT selects the
    # transactionally committed champion and its full geometry metadata.
    if (run / 'CURRENT.json').exists() or not (run / 'mjx_run.json').exists():
        from train_skills import Store
        state, folder = Store(run).load()
        model = folder / 'champion.zip'
    else:
        meta = json.loads((run / 'mjx_run.json').read_text())
        geometry = Path(__file__).with_name('plotclock_geometry.json')
        if meta.get('schema') != 'mjx-movement-experimental-v1':
            raise ValueError('Unsupported GPU checkpoint schema')
        if not geometry_matches(meta, geometry):
            raise ValueError('GPU checkpoint arm geometry differs from this installation')
        size = meta.get('observation_size', 24)
        if size not in (24, 36):
            raise ValueError('Unsupported GPU observation size')
        lineage = meta.get('lineage') or []
        if isinstance(lineage, dict):
            lineage = [lineage]
        state = dict(schema=meta.get('observation_contract',PREVIOUS_SCHEMA) if size == 36 else LEGACY_SCHEMA,
                     geometry=json.loads(geometry.read_text()), mode='movement',
                     settings=asdict(Settings(**meta.get('settings', {'action_angle_rad': .30})).validate()),
                     curriculum=meta.get('curriculum', {}), lineage=lineage,
                     total_steps=0, source_backend=meta.get('backend', 'MJX'),planar_proxy=True)
        if (run / 'progress.json').exists():
            state['total_steps'] = json.loads((run / 'progress.json').read_text()).get('total_steps', 0)
        model = run / 'latest.zip'
    if not compatible_schema(state.get('schema')) or state.get('mode') not in ('movement','selfplay','league'):
        raise ValueError('Unsupported source mode or observation schema')
    if not geometry_matches(state):
        raise ValueError('Source arm/table geometry differs from this installation')
    state = dict(state)
    if warn and state.get('schema')!=SCHEMA:print('Older observation contract: weights can warm-start, but movement now observes the real puck; retraining is required.',flush=True)
    state['settings'] = asdict(Settings(**state['settings']).validate())
    lineage = state.get('lineage') or []
    state['lineage'] = [lineage] if isinstance(lineage, dict) else lineage
    if not model.is_file():
        raise ValueError('No complete saved model in this run')
    return state, model
