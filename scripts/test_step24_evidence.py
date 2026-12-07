import json,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import step24_evidence as e
class EvidenceTests(unittest.TestCase):
    def test_archive_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/'a').write_text('abc');(p/'b').write_text('def');z=p/'bundle.zip';m=e.archive(p,['a','b'],z);self.assertEqual(e.verify_archive(z),m)
            with self.assertRaises(ValueError):e.archive(p,['a'],z)
            with self.assertRaises(ValueError):e.verify_archive(z,{'a':'wrong'})
    def test_corruption(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'bad.zip'
            with zipfile.ZipFile(p,'w') as z:z.writestr('a','wrong');z.writestr('EVIDENCE_SHA256.json',json.dumps({'a':'0'*64}))
            with self.assertRaisesRegex(ValueError,'checksum'):e.verify_archive(p)
    def test_selected_manifest_formats(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/'r').write_text('data');h=e.digest(p/'r')
            for m in ({'r':{'sha256':h,'bytes':4}},{'files':{'r':h}},{'outputs':{'r':h}}):
                (p/'manifest.json').write_text(json.dumps(m));self.assertEqual(len(e.selected_manifest(p,'.',('r',))),2)
            (p/'r').write_text('changed')
            with self.assertRaisesRegex(ValueError,'checksum'):e.selected_manifest(p,'.',('r',))
    def test_csv_count(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'a.csv';p.write_text('a,b\n1,2\n3,4\n');self.assertEqual(e.csv_count(p),2)
    def test_path_escape(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/'outside').write_text('no');(p/'root').mkdir()
            with self.assertRaises(ValueError):e.archive(p/'root',['../outside'],p/'x.zip')
if __name__=='__main__':unittest.main()
