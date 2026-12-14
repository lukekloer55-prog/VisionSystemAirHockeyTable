import json
from pathlib import Path
import tempfile
import time
import unittest
from episode_diagnostics import summary


class DiagnosticsIntegrity(unittest.TestCase):
    def test_malformed_process_records_do_not_break_dashboard(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'diagnostics';folder.mkdir()
            valid={'updated':time.time(),'total':2,'counts':{'target_reached':2},'measurements':[]}
            documents=[valid,[],{},dict(valid,updated=float('nan')),dict(valid,counts={'timeout':-2}),
                       dict(valid,total='2'),dict(valid,measurements='bad'),dict(valid,counts=['timeout'])]
            for i,value in enumerate(documents):(folder/f'{i}.json').write_text(json.dumps(value))
            (folder/'truncated.json').write_text('{')
            result=summary(d)
            self.assertEqual(result['recent_counts'],{'target_reached':2})
            self.assertEqual(result['recent_episodes'],2)
            self.assertEqual(result['session_episodes'],2)

    def test_empty_diagnostics_remain_explicitly_stale(self):
        with tempfile.TemporaryDirectory() as d:
            result=summary(d)
            self.assertTrue(result['stale'])
            self.assertEqual(result['recent_episodes'],0)
            self.assertIsNone(result['save_percentage'])


if __name__=='__main__':unittest.main()
