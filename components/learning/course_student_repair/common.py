from course_successor_learning.common import ROOT, read, write, sha, trace
BASE=ROOT/'reports/course_student_repair_v1'
OLD=ROOT/'reports/course_successor_students_v1'
CONFIG=ROOT/'configs/course_student_repair/protocol_v1.json'

def parent():
    from course_successor_students.train_fixed import verify_phase
    for phase in ['pre','post']:verify_phase(phase)
    return read(ROOT/'configs/course_successor_students/study_v1.json')

def immutable(path,value):
    if path.exists():assert read(path)==value,str(path)
    else:write(path,value)
