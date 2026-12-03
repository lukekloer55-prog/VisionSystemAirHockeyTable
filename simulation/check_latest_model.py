import tempfile,unittest
from pathlib import Path
from latest_model import remember,preferred
class Tests(unittest.TestCase):
 def test_ready_checkpoint_only(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'old').mkdir();(root/'old'/'latest.zip').write_bytes(b'checkpoint')
   remember(root,'new')
   self.assertEqual(preferred(root,[{'name':'old'}])['name'],'old')
   self.assertEqual(preferred(root,[{'name':'old'},{'name':'new'}])['name'],'new')
   first=preferred(root,[{'name':'new'}]);self.assertEqual(first,preferred(root,[{'name':'new'}]))
   remember(root,'old');self.assertEqual(preferred(root,[{'name':'old'},{'name':'new'}])['name'],'old')
 def test_empty_and_bad_metadata(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);self.assertEqual(preferred(root,[])['name'],'')
   (root/'.latest-training.json').write_text('bad json');self.assertEqual(preferred(root,[])['name'],'')
if __name__=='__main__':unittest.main()
