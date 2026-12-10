"""Complete DEVELOPMENT diagnostic of the already completed first O00 tuner.

No selection rule changes. Preserve all eighty profiles and sixty-four links;
compare correct and swapped B/BR prefixes from the same public query and clock.
"""
import copy
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import time
from unittest.mock import patch
import numpy as np
import torch
from .common import ROOT,BULK,REPORT,dump,sha
from .course_core_preflight import read
from .course_family_development_v1 import FamilyDevelopmentReferences
from .course_anchored_world_v1 import CourseAnchoredWorld
from .joint_snapshot_parameter_profiles_v1 import validate_joint_snapshot
from .search_decision_authority_v1 import decision_schedule
from .course_joint_selection_v1 import inventory,observed_score
from .course_recovery_evaluation_metrics_v1 import summary
from . import course_recovery_development_evaluator_v2 as evaluator
from .matched_prefix_diagnostic_v1 import prefix_pairs,swapped_rows,paired_group_error

OUT=BULK/'complete_motorway_tuner_development_v1'
REG=REPORT/'COMPLETE_MOTORWAY_TUNER_DEVELOPMENT_REGISTRATION_V1.json'
TARGET=REPORT/'COMPLETE_MOTORWAY_TUNER_DEVELOPMENT_V1.json'


@torch.no_grad()
def main():
    assert not OUT.exists() and not REG.exists() and not TARGET.exists()
    disk=shutil.disk_usage(BULK);assert disk.free-32*2**20>=disk.total*.2
    free,cap=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,power.limit','--format=csv,noheader,nounits'],text=True).strip().split(','))
    assert free>=8192 and cap==450.
    reader=FamilyDevelopmentReferences('motorway');mapping=prefix_pairs(reader.table['profiles'],reader.linked['links'])
    campaign=BULK/'course_joint_campaign_v1';model_reg=campaign/'registrations/tune_motorway_s11_O00_lr0.0001.json'
    r=read(model_reg);folder=Path(r['output']);cp=folder/'pass_010.pt';norm=BULK/'course_joint_normalizer_v1/normalizer.json'
    observed_path=folder/'development_010_observed.json';original=read(observed_path)
    prior_path=REPORT/'FIRST_COURSE_TUNING_AUDIT_V1.json';prior=read(prior_path)
    rules={r['program_key']:r for r in prior['train_majority_rules'] if r['query_kind']=='successor'}
    sources=dict(reader.freeze)
    names=['course_family_development_v1','course_development_reference_reader_v1','course_recovery_development_evaluator_v1',
        'course_recovery_development_evaluator_v2','course_belief_rollout_v7','course_joint_selection_v1',
        'course_recovery_evaluation_metrics_v1','matched_prefix_diagnostic_v1','search_decision_authority_v1',
        'joint_snapshot_parameter_profiles_v1','course_anchored_world_v1']
    for p in [Path(__file__),model_reg,cp,cp.with_suffix('.json'),folder/'COMPLETE.json',Path(r['schedule_path']),norm,
              observed_path,prior_path,REPORT/'COURSE_PACKED_RUNTIME_READBACK_V1.json',
              ROOT/'tests/test_mission22_matched_prefix_diagnostic.py',*[ROOT/'course_mission22_full'/(n+'.py') for n in names]]:
        sources[str(p)]=sha(p)
    # The V2 evaluator changes only the already qualified rollout implementation.
    old=(ROOT/'course_mission22_full/course_recovery_development_evaluator_v1.py').read_text()
    new=(ROOT/'course_mission22_full/course_recovery_development_evaluator_v2.py').read_text()
    assert new==old.replace('from .course_belief_rollout_v4 import rollout','from .course_belief_rollout_v7 import rollout')
    schedules=[]
    for i,l in enumerate(reader.linked['links']):
        query=reader.causal_inputs([i])[0];s=decision_schedule(query['capsule'],l['feedback_interval_s'])
        assert s['prefix_steps']==query['steps']==l['rollout_steps']
        assert abs(s['successor_s']-l['successor_query_s'])<=1.e-9
        schedules.append(s)
    first=reader.table['profiles'][0]
    config=dict(model_registration=str(model_reg),checkpoint=str(cp),normalizer_path=str(norm),width=464,latent=64,
        query=dict(family='motorway',history=first['history']),purpose='engineering_tuning_only',training_release=False,sources=sources)
    sources[first['history']['path']]=first['history']['sha256']
    saved=torch.load(cp,map_location='cpu',weights_only=False);binding=validate_joint_snapshot(config,saved)
    OUT.mkdir();dump(REG,dict(status='REGISTERED_COMPLETE_FIRST_TUNER_DEVELOPMENT_DIAGNOSIS',sources=sources,binding=binding,
        profiles=80,initial_profiles=16,successor_profiles=64,independent_base_groups=8,causal_paths=64,
        native_steps=sum(s['prefix_steps'] for s in schedules),clock_schedules=schedules,
        prefix_pairs={str(k):v for k,v in mapping.items()},acceptance=dict(head='support_logits',threshold=0.),
        model_inference='Deterministic latent mean, matching the registered final DEVELOPMENT evaluator; distinct from previous 32-sample TRAIN diagnostic',
        primary_contrast='Imagined successor minus no propagation, paired equally within independent base groups',
        secondary_contrast='Correct-prefix imagination minus swapped-prefix imagination at the same initial history and decision clock',
        controls=['actual observed successor','unchanged TRAIN-majority binary rule'],bootstrap_draws=2000,bootstrap_seed=22061,
        head_readback_absolute_tolerance=1.e-5,storage_reserve_mib=32,power_cap_w=450,
        learning_rate_selection_unchanged=True,new_tuning_trials=0,training_release=False,scientific_fit_credit=0,
        confirmation_accessed=False,created_unix=time.time()))
    start=time.monotonic()
    try:
        torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False);torch.set_float32_matmul_precision('highest')
        torch.cuda.set_per_process_memory_fraction(2.5*2**30/torch.cuda.get_device_properties(0).total_memory)
        normalizer=read(norm);model=CourseAnchoredWorld(normalizer,width=464,latent=64).cuda().eval();model.load_state_dict(saved['model'])
        final_features={};native_records=[];original_rollout=evaluator.rollout;calls=[]
        def capture(model,capsule,definition,normalizer,steps,**kwargs):
            i=len(calls);l=reader.linked['links'][i];assert steps==schedules[i]['prefix_steps']
            assert definition==l['initial_program']['program']['definition'] and kwargs=={'sample':False}
            result=original_rollout(model,capsule,definition,normalizer,steps,**kwargs)
            if result['valid_steps']:
                assert abs(result['records'][-1]['next_time_s']-(capsule['query_s']+result['valid_steps']*.02))<=1.e-9
            final_features[f'link{i:03d}']=result['features'][:,-1:].cpu().numpy()
            native_records.append(dict(link_index=i,schedule=schedules[i],
                **{k:v for k,v in result.items() if k not in ['features','final_state']}))
            calls.append(i)
            dump(OUT/'PROGRESS.json',dict(status='EVALUATING_ALL_REGISTERED_DEVELOPMENT_LINKS',completed_links=len(calls),required_links=64))
            if len(calls)%8==0:print('CAUSAL_LINKS',len(calls),64,flush=True)
            return result
        cpu=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone()
        with patch.object(evaluator,'rollout',capture):
            evaluation=evaluator.evaluate_all({'motorway':model},reader,normalizer,dict(head='support_logits',threshold=0.))
        assert len(calls)==64 and torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
        assert [r for r in evaluation['rows'] if r['mode'].startswith('observed_')]==original['evaluation']['rows']
        score=observed_score(evaluation,inventory(reader.table,'motorway'));assert score==original['selection_score']
        assert all(torch.equal(value.cpu(),saved['model'][name]) for name,value in model.state_dict().items())
        # Persist inference output before computing new diagnostic contrasts.
        ep=OUT/'evaluation.json';dump(ep,evaluation)
        fp=OUT/'final_features.npz';np.savez_compressed(fp,**final_features)
        rp=OUT/'native_records.json.gz'
        with gzip.open(rp,'wt') as f:json.dump(native_records,f,allow_nan=False)
        swapped=swapped_rows(evaluation,reader.linked['links'],mapping)
        causal=[x for x in evaluation['rows'] if x['mode'] in ['no_propagation','imagined_successor']]
        all_rows=causal+swapped
        modes={mode:summary([r for r in (evaluation['rows']+swapped) if r['mode']==mode])
               for mode in ['observed_initial','observed_successor','no_propagation','imagined_successor','swapped_prefix']}
        contrasts=[paired_group_error(all_rows,'imagined_successor',other) for other in ['no_propagation','swapped_prefix']]
        control=[]
        for row in evaluation['rows']:
            if row['mode']!='imagined_successor':continue
            rule=rules.get(row['program_key']);accepted=rule['accepted'] if rule else False
            control.append(dict(assignment=row['assignment'],base_group=row['base_group'],program_key=row['program_key'],
                reference_status=row['reference_status'],reference_classified=row['reference_classified'],
                control_accepted=accepted,model_accepted=row['accepted'],rule_missing=rule is None))
        control_metrics=dict(assigned=len(control),missing_rules=sum(x['rule_missing'] for x in control),
            retained_supported=sum(x['control_accepted'] and x['reference_status']=='SUPPORTED' and x['reference_classified'] for x in control),
            false_admitted=sum(x['control_accepted'] and x['reference_status']=='REFUTED' and x['reference_classified'] for x in control),
            model_decision_mismatches=sum(x['model_accepted']!=x['control_accepted'] for x in control if not x['rule_missing']))
        reader.verify()
        for p,h in sources.items():assert sha(p)==h,p
        dump(TARGET,dict(status='COMPLETE_FULL_MOTORWAY_TUNER_DEVELOPMENT_DIAGNOSIS',sources=sources,
            registration_sha256=sha(REG),artifacts={str(p):sha(p) for p in [ep,fp,rp]},metrics=modes,contrasts=contrasts,
            swapped_rows=swapped,control_rows=control,control_metrics=control_metrics,
            profiles=80,causal_links=64,independent_base_groups=8,candidate_mode_rows=len(evaluation['rows']),
            causal_paths_complete=sum(x['complete'] for x in evaluation['paths']),native_steps=sum(x['valid_steps'] for x in evaluation['paths']),
            observed_evaluation_matches_original_exactly=True,selection_score_unchanged=True,model_state_unchanged=True,
            caller_rng_unchanged=True,scientific_fit_credit=0,new_tuning_trials=0,training_release=False,
            confirmation_accessed=False,scope='Complete DEVELOPMENT diagnostic of one unselected tuning checkpoint. No final objective comparison, teacher release or confirmation claim.',
            elapsed_s=time.monotonic()-start,created_unix=time.time()))
        print({mode:{k:v[k] for k in ['margin_mae_conditional_on_valid_prediction','false_admitted_entries','retained_supported_entries']} for mode,v in modes.items()},flush=True)
        print('CONTROL',control_metrics,flush=True)
        print('CONTRASTS',[{k:v for k,v in c.items() if k not in ['group_differences','omitted_invalid_entries']} for c in contrasts],flush=True)
    except BaseException as exc:
        dump(OUT/'FAILED.json',dict(error=repr(exc)));raise


if __name__=='__main__':main()
