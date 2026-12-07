import unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import step24b_runtime_recovery as r
class Tests(unittest.TestCase):
    def setUp(self):
        self.j=r.b.grid()[4080];self.spec=dict(extension_design_sha256=r.DESIGN,job=self.j);self.res=dict(status='failure',exception_type='ValueError',reason='runtime incomplete',attempt=dict(status='runtime_cap',wall_s=180.1));self.z=dict(job=self.spec,identity=r.b.p.object_hash(self.spec),result=self.res,result_sha256=r.b.p.object_hash(self.res))
    def test_runtime(self):r.check_failure(self.z,self.j,r.DESIGN)
    def test_changed_hash(self):
        self.res['attempt']['wall_s']=181
        with self.assertRaises(ValueError):r.check_failure(self.z,self.j,r.DESIGN)
    def test_non_timeout(self):
        self.res['attempt']['status']='completed';self.z['result_sha256']=r.b.p.object_hash(self.res)
        with self.assertRaises(ValueError):r.check_failure(self.z,self.j,r.DESIGN)
    def test_job(self):
        with self.assertRaises(ValueError):r.check_failure(self.z,r.b.grid()[4081],r.DESIGN)
    def test_grid(self):self.assertEqual(self.j['key'],r.KEY);self.assertEqual(len(r.b.grid()[4080:]),912);self.assertEqual(r.b.CAP['A3'],180)
    def test_prepare_and_resume(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);(out/'runs').mkdir();(out/'failures').mkdir()
            d=dict(jobs=r.b.grid(),cap=r.b.CAP,script_sha256=r.digest(Path(r.b.__file__)))
            did=r.b.p.object_hash(d);r.b.p.atomic(out/'design.json',d)
            for j in d['jobs'][:4080]:(out/'runs'/(j['key']+'.json')).write_text(j['key'])
            self.spec['extension_design_sha256']=did;self.z['identity']=r.b.p.object_hash(self.spec)
            live=out/'failures'/(r.KEY+'.json');r.b.p.atomic(live,self.z);original=r.digest(live)
            with patch.object(r,'DESIGN',did):
                first=r.prepare(out);self.assertFalse(live.exists());self.assertEqual(first['failure_sha256'],original)
                self.assertEqual(len(first['completed_before_sha256']),4080);self.assertEqual(r.prepare(out),first)
                self.res['attempt']['wall_s']=900.1;self.z['result_sha256']=r.b.p.object_hash(self.res);r.b.p.atomic(live,self.z)
                with self.assertRaisesRegex(ValueError,'new failure'):r.prepare(out)
                self.assertTrue(live.exists())
if __name__=='__main__':unittest.main()
