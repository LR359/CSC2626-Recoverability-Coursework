"""Read-only progress summary from completed receipts, never from running logs."""
import collections
from .common import BASE,read,write

def main():
    refs=collections.Counter();jobs=read(BASE/'JOBS.json')
    for j in jobs:
        if (BASE/'runs'/j['tag']/'provenance.json').exists():refs[j['mission17']['split']]+=1
    students=collections.Counter()
    if (BASE/'STUDENTS_JOBS.json').exists():
        for j in read(BASE/'STUDENTS_JOBS.json'):
            if (BASE/'runs'/j['tag']/'provenance.json').exists():students[j['mission17']['stage']]+=1
    result=dict(reference_complete=dict(refs),reference_assigned=1008,
        predictor_fits_complete=len(list((BASE/'models').glob('*/RESULTS.json'))),predictor_fits_assigned=15,
        student_fits_complete=len(list((BASE/'students').glob('*/RESULTS.json'))),student_fits_assigned=12,
        physical_students_complete=dict(students),physical_students_and_baselines_assigned=936,
        datasets={s:(BASE/(s+'_data.json')).exists() for s in ['train','validation','confirmation']},
        confirmation_frozen=(BASE/'CONFIRMATION_FREEZE.json').exists(),packages_ready=(BASE/'RELEASE.json').exists())
    write(BASE/'STATUS.json',result);print(result,flush=True)
if __name__=='__main__':main()
