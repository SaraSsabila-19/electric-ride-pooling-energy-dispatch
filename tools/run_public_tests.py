"""Run original unit tests except four legacy external graph-fixture tests."""
from pathlib import Path
import unittest,sys
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'scripts')]
def flatten(s):
    for x in s:
        if isinstance(x,unittest.TestSuite):yield from flatten(x)
        else:yield x
alltests=list(flatten(unittest.TestLoader().discover(str(root/'tests/unit'))))
selected=[x for x in alltests if '.TestExistingUTPGraph.' not in x.id()]
print('Explicitly omitted fixture-dependent tests:',len(alltests)-len(selected),flush=True)
raise SystemExit(not unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(selected)).wasSuccessful())
