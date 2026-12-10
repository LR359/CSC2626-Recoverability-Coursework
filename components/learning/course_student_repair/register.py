"""Register acquisition and decision gates before any new development outcomes."""
import datetime,copy
from .common import ROOT,BASE,OLD,CONFIG,parent,read,sha,immutable
from course_successor_students.core_execute import base_job

def main():
 cfg=parent();groups=[g for g in cfg['development_groups'] if g['split']=='validation']
 protocol=dict(version=1,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  parent_protocol_sha256=sha(ROOT/'configs/course_successor_students/study_v1.json'),
  scope='TRAIN-only student diagnosis, independently checked learner-state validation, one justified matched fitting intervention, conditional fresh confirmation. No timing/controller change.',
  validation_groups=groups,acquisition_models='All nine frozen pre-aggregation fixed600 students; same four validation contexts, regardless of success.',
  checks='All six continuations per reached validation state for complete student-action auditing. Teaching retains the original three-check shortlist and selection rule. Extra three checks are charged diagnostic coverage, not free teacher information.',
  physical_contract='Unchanged cue+1s authority, .65s holds and pending queue, 28s horizon, .02s step, original full safety constraints; exact prefix/controller alignment required.',
  training_data='Original TRAIN and original learner TRAIN only. Validation acquisition labels never enter fitting. Historical TEST is not used for selection or refitting.',
  intervention='Chosen from TRAIN audit in a separate frozen FIT_PROTOCOL.json before reading learner validation outcomes. One intervention, all nine teacher/seed combinations, matched initialization/updates.',
  development_gate=dict(train='All distinct positive learner exceptions and evasions fitted for every seed; original cue and successor agreement must not decrease relative to matched control.',
    validation='All assigned original and learner validation retained. No increase in checked-refuted or unknown selections; learner target agreement improves and no group support fraction worsens. Validation must include at least one positive braking exception with a checked-refuted evasive alternative; otherwise inconclusive, no confirmation.',
    parity='Export maximum probability error <1e-5 and identical decisions.',
    decision='Require the same intervention to pass for all three seeds in each of the three teacher arms. No winning-seed promotion. Failure/inconclusive is a completed negative development result, not permission for an adaptive repair sweep.'),
  confirmation='Only if the gate passes, freeze new nonoverlapping parameter groups and both fitted arms before collecting outcomes. Historical TEST stays frozen. All assignments run.',
  teacher_baseline='Fixed three-check shortlist selected solely on parent TRAIN references, then evaluated on parent validation with identical charged budget; oracle-margin ranking is a diagnostic only.',
  timing_and_stochastic='Explicitly deferred to separate experiments; not claimed solved by this fitting study.')
 assert not CONFIG.exists(),'Already registered'
 immutable(CONFIG,protocol)
 jobs=[]
 for group in groups:
  for arm in cfg['arms']:
   for seed in cfg['seeds']:
    name='%s_seed%d'%(arm['id'],seed);job=base_job(group)
    job.update(tag='sr1_val_'+group['id']+'_'+name,policy=dict(id=name,family='TWO_DECISION',parameters=dict(
      weights=str(OLD/'models_pre_v2'/name/'student_numpy.npz'),plans=cfg['plans'],library=cfg['library'],continuations=cfg['aggregation']['continuation_library'])),
      student_experiment=dict(phase='validation_acquisition',arm=arm['id'],seed=seed,protocol_sha256=sha(CONFIG)))
    jobs.append(job)
 immutable(BASE/'VALIDATION_ACQUISITION_JOBS.json',jobs)
 inherited=read(OLD/'EXTENSION_FIXED_IMPLEMENTATION.json')['files']
 sources=dict(inherited)
 for name in ['common.py','physical.py','register.py']:sources['course_student_repair/'+name]=sha(ROOT/'course_student_repair'/name)
 sources['reports/course_student_repair_v1/VALIDATION_ACQUISITION_JOBS.json']=sha(BASE/'VALIDATION_ACQUISITION_JOBS.json')
 weights={str((OLD/p).relative_to(ROOT)):h for p,h in read(OLD/'PRE_FIXED_STUDENTS.json')['weights'].items()}
 immutable(BASE/'PHYSICAL_FREEZE.json',dict(protocol_sha256=sha(CONFIG),sources=sources,weights=weights,
  reused_physical_behavior='Frozen parent two-decision runner and replay; separate output paths and runtime ports 29910..29940.'))
 print('REGISTERED',len(jobs),'acquisitions and up to',6*len(jobs),'validation diagnostic checks')
if __name__=='__main__':main()
