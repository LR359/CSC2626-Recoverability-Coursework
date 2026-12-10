"""Freeze implementation and processing before matched physical evaluation."""
import argparse
from course_successor_learning.common import ROOT,read,write,sha
from .core_data import BASE,CONFIG,verify_design
from .train_fixed import AMENDMENT


def freeze(kind):
    verify_design()
    names=['core_data.py','core_model.py','core_execute.py','core_audit.py','train_fixed.py','physical_v2.py','freeze_fixed.py',
           'extension_model.py']
    inputs=['CORE_DATASET.json','core_histories.npz','TEACHER_COMPARISON.json','CORE_REPLAY_GATE.json']
    tests=['tests/test_course_successor_students_core.py']
    if kind=='EXTENSION':
        names+=['two_decision.py','extension_data.py','extension_gate.py','aggregation.py']
        inputs+=['EXTENSION_DATASET.json','extension_histories.npz','EXTENSION_REPLAY_GATE.json']
        tests+=['tests/test_course_successor_two_decision.py','tests/test_course_successor_aggregation.py']
    assert read(BASE/'CORE_REPLAY_GATE.json')['pass_']
    if kind=='EXTENSION':assert read(BASE/'EXTENSION_REPLAY_GATE.json')['pass_']
    paths=['course_successor_students/'+n for n in names]+tests+['reports/course_successor_students_v1/'+n for n in inputs]
    receipt=dict(amendment_sha256=sha(AMENDMENT),protocol_sha256=sha(CONFIG),files={p:sha(ROOT/p) for p in paths})
    path=BASE/(kind+'_FIXED_IMPLEMENTATION.json')
    if path.exists():assert read(path)==receipt
    else:write(path,receipt)
    print('Frozen',kind,'fixed-budget implementation',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['CORE','EXTENSION']);freeze(p.parse_args().kind)
