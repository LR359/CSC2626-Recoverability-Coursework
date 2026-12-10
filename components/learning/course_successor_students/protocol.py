"""Prospective downstream design, fixed before inspecting amended model results.

This registers experiments; it does not claim to implement or complete their
training, physical execution, or the two-decision aggregation extension.
"""
import datetime
from course_successor_learning.common import ROOT,read,write,sha
from course_successor_learning.campaign_v2 import CONFIG as WORLD_CONFIG,FREEZE as WORLD_FREEZE,verify

CONFIG=ROOT/'configs/course_successor_students/study_v1.json'
FREEZE=ROOT/'reports/course_successor_students_v1/STUDY_REGISTRATION.json'


def register():
    verify();assert not CONFIG.exists() and not FREEZE.exists()
    assert not list((ROOT/'reports/course_successor_stage2_v2/models').glob('*/results.json'))
    world=read(WORLD_CONFIG);policies=world['policies'][:6];ids=[p['id'] for p in policies]
    plans=['cue/'+p for p in ids]+['BR/h'+str(h)+'/'+p for h in [.5,1.,2.] for p in ids]
    speeds=[98.91,99.31,99.71,100.11,100.51,100.91]
    seen={r['speed_kmh'] for r in read(ROOT/'reports/course_successor_stage2_v1/REGISTRATION.json')['historical_speed_inventory']}
    seen|={g['ego_speed_kmh'] for g in world['groups']}
    assert not seen.intersection(speeds)
    tests=[dict(id='student_cf%02d_'%i+c,base_group='student_cf%02d'%i,
                ego_speed_kmh=v,right_brake_phase_s=(-.03 if i%2==0 else .03),
                corridor=c,right_rear_delta_m=rear,right_lead_delta_m=lead)
           for i,v in enumerate(speeds) for c,rear,lead in [('occupied',0.,0.),('open',-35.,20.)]]
    cfg=dict(version=1,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        scope='Prospective design, not completed student training or physical evaluation.',
        world_protocol_sha256=sha(WORLD_CONFIG),world_registration_sha256=sha(WORLD_FREEZE),
        arms=[dict(id='equal_label_causal',world_arm='equal_label',future_mode='policy_driven'),
              dict(id='full_causal',world_arm='full',future_mode='policy_driven'),
              dict(id='full_no_propagation',world_arm='full',future_mode='no_propagation')],
        seeds=[17,29,43],reference_student='Separate exhaustive-reference teaching ceiling; not a budget-matched causal arm.',
        library=policies,plans=plans,teacher=dict(check_budget=3,fallback='cue/B',
            ranking='Model margins only; future plans use the named imagined/no-propagation mode. Never actual successor history for cue-time future ranking.',
            checking='Two highest-ranked non-fallback plans plus reserved fallback, all charged. Only resolved nonnegative-margin independently checked plans eligible.',
            selection='Maximum measured progress among eligible checked plans; within 0.1 m choose braking first, then lexical plan ID.',
            no_supported='No positive training target. Record coverage; runtime emits a fixed braking command only as explicit no-support fallback, not a certified supported action.',
            cost='Retrospective lookup; report queries and physical evidence cost, never claim measured online search savings.'),
        student=dict(input='100 public features: existing 99 observation/history features plus latched activation. No scenario ID, privileged state, teacher outcome or future observation.',
            architecture='Linear(100,64), tanh, single-layer GRU(64), categorical linear head over 24 plans.',
            objective='Cross entropy on one checked supported target. Unchecked/unknown outcomes are never negative safety labels; plan-class CE is a teaching objective, not calibrated option safety.',
            cadence_s=.1,forced_cue_update=True,seed_pairing='Student seed matches world-model seed across all three arms.',
            optimizer='Adam',learning_rate=.002,updates=600,batch='All eligible TRAIN contexts per update, same seed and update budget across arms.',
            validation_every=50,selection='Lowest validation CE against common exhaustive supported maximum-progress reference targets; earliest tie. Equal context weights, no test selection.',
            authority='One high-level commitment at the original cue. Each component policy retains closed-loop physical feedback and a timed continuation starts a fresh relative controller. Original 0.65s delay, pending queue and 28s horizon retained.',
            export_gate='CPU NumPy versus torch probabilities max absolute error <1e-5 and identical selected plan; full request/queue/tracker replay before physical evaluation.'),
        development_groups=[g for g in world['groups'] if g['split'] in ['train','validation']],
        test_groups=tests,test_execution=dict(students=12,contexts=12,student_runs=144,always_brake_runs=12,
            frozen_before_test=True,selection='No per-model winning-seed selection; report all three seeds.',
            raw_filtered='Primary executions use identical low-level physical controller projection in every arm. No oracle high-level runtime filter. Raw candidate classifications versus checked teacher outcomes are reported separately; not claimed as unfiltered physical execution.'),
        aggregation=dict(rounds=1,scope='Separate matched two-decision extension, so genuinely new successor states can affect deployed decisions. It does not retroactively turn the committed-plan experiment into replanning.',
            architecture='Same 100-feature encoder/GRU, initial 24-plan head plus separate six-continuation head.',
            authority='Both pre-aggregation and post-aggregation agents make the cue commitment and exactly one observed-successor decision at cue+1.0s; later scheduled switches are cancelled at that decision. Fresh relative continuation controller, original queue/delay/horizon retained.',
            baseline_training='Train the initial head on the declared cue teacher targets and the successor head on TRAIN BR-prefix 1.0s teacher targets; matched 600 updates and common validation selection.',
            acquisition='All nine non-oracle baseline students execute each of the 12 TRAIN contexts. Retain every assigned learner trajectory, including early failure/unknown. Replay its exact prefix up to 1.0s for independent continuation checks.',
            continuation_library=ids,check_budget=3,fallback='B',
            successor_ranking='Current observed-history margin head for the six immediate continuations at the new state; no actual future suffix information. Same checked-progress rule. Use all three arms as declared, without selecting the best world model.',
            validity='Labels preserve original prefix violations and original terminal horizon. Require prefix/history/queue match; invalid or no-support states remain explicit unknown/no-positive targets.',
            correction='Each arm aggregates its own learner-state checked targets. Train fresh paired seeds on original plus new targets, 50/50 loss weighting by dataset source where both are nonempty; no preferential failed-state selection.',
            updates=600,selection='Same predeclared validation set and CE rule; no new test tuning.',
            evaluation='Execute all nine pre-aggregation and nine post-aggregation students on the same 12 fresh held-out contexts, identical two-decision authority. 216 assigned executions; seed/group-paired differences.',
            required_new_runtime='The existing single-commitment interface does not implement this extension. Freeze its implementation and pass synthetic switch/queue and physical replay gates before acquisition.'),
        reporting=dict(primary=['assigned/qualified/unresolved/contact/support counts','progress among supported qualified episodes plus coverage','teacher proposal support and target disagreement before student training','checks and wall time','paired per-seed and base-group differences'],
            uncertainty='2000 paired independent-base-group bootstrap samples, seed 2026; average model seeds within each group; no sibling pseudoreplication.',
            boundaries='One motorway family, finite controller library, retrospective checking. No general safety guarantee or stochastic-belief-model claim.'),
        stopping='Complete predeclared comparisons even for null effects. Preserve failed attempts; source/processing changes require versioned amendments. Do not adapt plan library or test groups to a winning model.')
    write(CONFIG,cfg)
    write(FREEZE,dict(protocol_sha256=sha(CONFIG),world_protocol_sha256=sha(WORLD_CONFIG),
        design_registered_before_amended_fit_results=True,implementation_status='Existing teacher and committed-plan interfaces only; training and aggregation execution still required.',
        sources={name:sha(ROOT/name) for name in ['course_successor_students/protocol.py','course_successor_students/runtime.py','course_successor_learning/teacher_check.py']}))
    print('Registered matched teacher/student and one learner-state aggregation design before v2 fit results.',flush=True)


if __name__=='__main__':register()
