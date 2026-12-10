"""Qualified native-profile batches with source-specific constraints and masks.

This is the archive's finite-world native contract, not full-project physical
certification. Individual outcome labels and alternative successor profiles are
not substituted for robust initial-query supervision.
"""
import collections
import gzip
import json
from pathlib import Path

import numpy as np

from .common import BULK,DATA,REPORT,dump,sha
from .data_loading import Normalizer,history_batch
from .observations import SequenceStore


def component_schema(runs):
    continuous=set();events=set();tasks=set()
    for r in runs.values():
        if r['engine'] not in {'victor','kent'}:continue
        for name,c in (r.get('constraint_margins') or {}).items():
            key=r['engine']+':'+name
            tasks.add(key)
            if c.get('margin') is not None:continuous.add(key)
            if isinstance(c.get('value'),bool):events.add(key)
    return {'continuous':sorted(continuous),'events':sorted(events),'task_fields':sorted(tasks),
            'event_semantics':'1 means the named native predicate holds in every required observed world; 0 means a witnessed false predicate. Not all are contact events.',
            'scope':'Separate engine-qualified native definitions; no physical-certification upgrade.'}


def entry_target(entry,runs,schema):
    known=bool(entry.get('complete_continuous_margin_candidate',entry['native_robust_learning_candidate']))
    upper=bool(entry.get('incomplete_upper_bound_candidate',entry['program_qualified_incomplete_bound_candidate'])) and entry['original_margin_robust'] is not None
    targets={'margin':float(entry['original_margin_robust']) if known else 0.,'margin_valid':known,
             'classification_valid':bool(entry.get('resolved_classification_candidate',entry['native_robust_learning_candidate'])) and entry.get('original_status') in {'supported','refuted'},
             'support_label':entry.get('original_status')=='supported',
             'upper_bound':float(entry['original_margin_robust']) if upper else 0.,'upper_bound_valid':upper,
             'components':np.zeros(len(schema['continuous']),np.float32),
             'component_valid':np.zeros(len(schema['continuous']),bool),
             'events':np.zeros(len(schema['events']),np.float32),
             'event_valid':np.zeros(len(schema['events']),bool)}
    members=[runs[rid] for rid in entry['run_ids'] if rid in runs and runs[rid]['validity']=='valid']
    if known and members:
        for group,field,valid_field,value_key in [('continuous','components','component_valid','margin'),('events','events','event_valid','value')]:
            for i,key in enumerate(schema[group]):
                engine,name=key.split(':',1)
                values=[(r.get('constraint_margins') or {}).get(name,{}).get(value_key) if r['engine']==engine else None for r in members]
                if all(v is not None for v in values):
                    targets[field][i]=min(float(v) for v in values)
                    targets[valid_field][i]=True
    return targets


def public_task(entry,runs,schema):
    """Known execution backend only; never derive task inputs from outcome fields.

    Native constraint membership can depend on a hidden benign/hazard world.
    Even 'required' fields are therefore not accepted from result summaries as
    public inputs. Richer task specifications need a pre-execution source adapter.
    """
    rows=[runs[rid] for rid in entry['run_ids'] if rid in runs]
    engines={r['engine'] for r in rows}
    if len(engines)!=1:raise ValueError('Ambiguous execution backend')
    return np.asarray([engines=={'victor'},engines=={'kent'}],np.float32)


class NativeProfileStore:
    def __init__(self,normalizer_study='archive',bulk=BULK):
        self.bulk=bulk;self.sequences=SequenceStore(bulk)
        self.normalizer=Normalizer.load(bulk/'normalization_v1'/(normalizer_study+'.json'))
        self.profiles={p['history_id']:p for p in json.loads((bulk/'target_eligibility_v4/profiles.json').read_text())}
        self.runs={r['run_id']:r for r in map(json.loads,gzip.open(DATA/'runs.jsonl.gz','rt'))}
        self.schema=component_schema(self.runs)
        programs=json.loads((bulk/'policy_programs_v1/programs.json').read_text())
        self.program_index={p['program_id']:i for i,p in enumerate(programs)}
        self.vectors=np.load(bulk/'policy_programs_v1/vectors.npy',mmap_mode='r')

    def eligible(self,split=None):
        return [p['history_id'] for p in self.profiles.values()
                if p['reference_run'] in self.sequences.runs and (split is None or p['split_candidate']==split)
                and any(e['complete_continuous_margin_candidate'] or e['incomplete_upper_bound_candidate'] for e in p['entries'])]

    def batch(self,history_ids,context_s=4.):
        profiles=[self.profiles[h] for h in history_ids]
        observations=history_batch([self.sequences.history(p['reference_run'],context_s=context_s) for p in profiles],self.normalizer)
        size=max(len(p['entries']) for p in profiles)
        dimension=self.vectors.shape[1]+2
        policies=np.zeros((len(profiles),size,dimension),np.float32)
        candidate_valid=np.zeros((len(profiles),size),bool);program_ids=[]
        targets={};metadata=[]
        for row,p in enumerate(profiles):
            ids=[]
            for col,e in enumerate(p['entries']):
                pid=e['source_bound_program_id'];ids.append(pid)
                if pid in self.program_index:
                    policies[row,col]=np.concatenate([self.vectors[self.program_index[pid]],public_task(e,self.runs,self.schema)])
                    candidate_valid[row,col]=True
                t=entry_target(e,self.runs,self.schema)
                for k,v in t.items():
                    v=np.asarray(v)
                    if k not in targets:targets[k]=np.zeros((len(profiles),size)+v.shape,v.dtype)
                    targets[k][row,col]=v
            ids += [None]*(size-len(ids));program_ids.append(ids)
            metadata.append({'history_id':p['history_id'],'split':p['split_candidate'],'component_id':p['component_id'],
                             'case':p['case'],'original_project_qualified':False})
        assert not np.any(targets['margin_valid'] & ~candidate_valid)
        assert not np.any(targets['upper_bound_valid'] & ~candidate_valid)
        return observations,policies,candidate_valid,targets,program_ids,metadata


def main():
    path=REPORT/'NATIVE_PROFILE_BATCHES_V2.json'
    if path.exists():raise FileExistsError('Preserve prior batch qualification')
    store=NativeProfileStore();counts=collections.Counter();coverage=collections.defaultdict(collections.Counter)
    ids=store.eligible()
    for offset in range(0,len(ids),16):
        observation,policies,valid,target,pids,meta=store.batch(ids[offset:offset+16])
        assert all(np.isfinite(a).all() for a in list(observation.values())+list(target.values())+[policies])
        for i,m in enumerate(meta):
            c=coverage[m['case']+':'+m['split']]
            c['profiles']+=1;c['complete_continuous_entries']+=int(target['margin_valid'][i].sum())
            c['upper_bound_entries']+=int(target['upper_bound_valid'][i].sum())
        counts['profiles']+=len(meta);counts['complete_continuous_entries']+=int(target['margin_valid'].sum())
        counts['upper_bound_entries']+=int(target['upper_bound_valid'].sum())
        counts['continuous_component_targets']+=int(target['component_valid'].sum())
        counts['native_boolean_predicate_targets']+=int(target['event_valid'].sum())
    report={'status':'ALL_ELIGIBLE_NATIVE_PROFILE_BATCHES_VERIFIED','training_release':False,
        **dict(counts),'constraint_schema':store.schema,'descriptor_dimension':policies.shape[-1],
        'continuous_dimensions':len(store.schema['continuous']),'boolean_dimensions':len(store.schema['events']),
        'case_split_coverage':{k:dict(v) for k,v in coverage.items()},
        'target_scope':'Native initial-query profiles only. Not successor labels, individual outcomes or full-project certification.',
        'public_task_scope':'Known execution backend only; outcome-derived constraint presence/thresholds are not model inputs. Richer pre-execution task adapter still required.',
        'source_code_sha256':sha(Path(__file__)),
        'inputs':{str(p.relative_to(BULK)):sha(p) for p in [BULK/'target_eligibility_v4/profiles.json',BULK/'policy_programs_v1/vectors.npy']}}
    dump(path,report);print(json.dumps({k:v for k,v in report.items() if k not in ['constraint_schema','case_split_coverage','inputs']},indent=2))


if __name__=='__main__':main()
