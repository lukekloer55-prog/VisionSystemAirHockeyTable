"""Focused resume trust-boundary tests; no learning or hardware is required.

The reviewed-source constant below was independently reconstructed from the
fingerprint() file list inside plotclock-reviewed-release-candidate.zip. That
release normalizes CRLF to LF before hashing, including on Windows.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import train_progression as runner


REVIEWED_RELEASE_SOURCE = '5cdf586d993ef2d6273aa2ab5bab64c88f89b104720e59d1f2cb5bf48c0b2864'
# This digest cannot be emitted by that release's normalized fingerprint().
REVIEWED_ARCHIVE_RAW_DIGEST = '6b463d9263442691b490804a9173f6c92a5d40b334447ce35e896214ed7486dd'
CURRENT_SOURCE = 'a' * 64
GEOMETRY = {'pivots': {'left_base': [-.2286, 0.], 'right_base': [.2286, 0.]}}
SCHEMA = 'plotclock-consistent-v3-obs36'
RUNTIME = {'python': '3.12.12', 'numpy': '2.3.0', 'mujoco': '3.17.0',
           'stable-baselines3': '2.7.1', 'torch': '2.7.1+cpu',
           'jax': '0.12.1', 'jaxlib': '0.12.1'}


def state(source=REVIEWED_RELEASE_SOURCE):
    return {'geometry': deepcopy(GEOMETRY), 'schema': SCHEMA,
            'progression': {'runtime': deepcopy(RUNTIME), 'code_hash': source,
                            'stage': 4, 'confirmations': 2,
                            'speed_levels': {'4': 1}, 'passed': [{'stage': 0}]}}


class ResumeTrust(unittest.TestCase):
    def test_reviewed_release_is_explicitly_recognized_without_mutating_state(self):
        saved = state()
        before = deepcopy(saved)
        self.assertTrue(runner.validate_resume(saved, GEOMETRY, SCHEMA, CURRENT_SOURCE, RUNTIME))
        self.assertEqual(saved, before, 'Validation must not preempt the verified backup')

    def test_identical_code_is_not_a_migration(self):
        self.assertFalse(runner.validate_resume(state(CURRENT_SOURCE), GEOMETRY, SCHEMA,
                                               CURRENT_SOURCE, RUNTIME))

    def test_unrecognized_or_unemittable_hash_is_rejected(self):
        for digest in ('0' * 64, REVIEWED_RELEASE_SOURCE[:-1] + '5',
                       REVIEWED_RELEASE_SOURCE + ' ', REVIEWED_ARCHIVE_RAW_DIGEST):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                runner.validate_resume(state(digest), GEOMETRY, SCHEMA, CURRENT_SOURCE, RUNTIME)

    def test_runtime_mismatch_never_bypasses_checks_even_for_current_source(self):
        for source in (REVIEWED_RELEASE_SOURCE, CURRENT_SOURCE):
            for key in RUNTIME:
                changed = RUNTIME | {key: 'different-runtime'}
                with self.subTest(source=source, package=key), self.assertRaises(ValueError):
                    runner.validate_resume(state(source), GEOMETRY, SCHEMA, CURRENT_SOURCE, changed)
            for changed in ({k: v for k, v in RUNTIME.items() if k != 'jax'},
                            RUNTIME | {'jax': None}, RUNTIME | {'extra-package': '1'}):
                with self.subTest(source=source, runtime=changed), self.assertRaises(ValueError):
                    runner.validate_resume(state(source), GEOMETRY, SCHEMA, CURRENT_SOURCE, changed)

    def test_geometry_and_schema_mismatch_are_rejected_before_source_match(self):
        changed_geometry = deepcopy(GEOMETRY)
        changed_geometry['pivots']['left_base'][0] -= .001
        for source in (REVIEWED_RELEASE_SOURCE, CURRENT_SOURCE):
            with self.subTest(source=source, field='geometry'), self.assertRaises(ValueError):
                runner.validate_resume(state(source), changed_geometry, SCHEMA, CURRENT_SOURCE, RUNTIME)
            with self.subTest(source=source, field='schema'), self.assertRaises(ValueError):
                runner.validate_resume(state(source), GEOMETRY, SCHEMA + '-changed', CURRENT_SOURCE, RUNTIME)

    def test_existing_explicit_lf_sources_still_require_matching_runtime(self):
        for source in runner.KNOWN_LF_SOURCES:
            with self.subTest(source=source):
                self.assertTrue(runner.validate_resume(state(source), GEOMETRY, SCHEMA,
                                                      CURRENT_SOURCE, RUNTIME))
                with self.assertRaises(ValueError):
                    runner.validate_resume(state(source), GEOMETRY, SCHEMA, CURRENT_SOURCE,
                                           RUNTIME | {'python': '3.13.0'})


class UpgradeBackup(unittest.TestCase):
    def test_backup_preserves_all_model_versions_and_does_not_repoint_current(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            folder = run / 'snapshot-previous'
            folder.mkdir()
            payloads = {'state.json': json.dumps(state()).encode(),
                        'champion.zip': b'active-policy-with-optimizer',
                        'best.zip': b'separate-fallback-policy-with-optimizer',
                        'rollback.zip': b'pre-reward-trial-policy-with-optimizer'}
            for name, payload in payloads.items():
                (folder / name).write_bytes(payload)
            pointer = b'{"snapshot":"snapshot-previous"}'
            (run / 'CURRENT.json').write_bytes(pointer)
            backup = runner.preserve_upgrade_snapshot(run, folder)
            self.assertEqual({p.name for p in backup.iterdir()}, set(payloads))
            for name, payload in payloads.items():
                self.assertEqual((backup / name).read_bytes(), payload)
                self.assertEqual((folder / name).read_bytes(), payload)
            self.assertEqual((run / 'CURRENT.json').read_bytes(), pointer)
            self.assertEqual(runner.preserve_upgrade_snapshot(run, folder), backup)
            # A published backup must survive independent later source mutation.
            (folder / 'champion.zip').write_bytes(b'new-active-policy')
            self.assertEqual((backup / 'champion.zip').read_bytes(), payloads['champion.zip'])
            with self.assertRaises(ValueError):
                runner.preserve_upgrade_snapshot(run, folder)

    def test_backup_identity_uses_original_state_before_fingerprint_migration(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            folder = run / 'snapshot'
            folder.mkdir()
            encoded = json.dumps(state(), sort_keys=True).encode()
            (folder / 'state.json').write_bytes(encoded)
            (folder / 'champion.zip').write_bytes(b'policy')
            backup = runner.preserve_upgrade_snapshot(run, folder)
            self.assertEqual(backup.name, 'before-recovery-update-' + hashlib.sha256(encoded).hexdigest()[:12])
            restored = json.loads((backup / 'state.json').read_text())
            self.assertEqual(restored['progression']['code_hash'], REVIEWED_RELEASE_SOURCE)
            self.assertEqual(restored['progression']['confirmations'], 2)


if __name__ == '__main__':
    unittest.main()
