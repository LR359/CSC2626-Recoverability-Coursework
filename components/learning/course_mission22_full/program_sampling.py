"""Complete observed-history / executed-policy / declared-world sampling."""
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import BULK,REPORT,dump,sha
from .data_loading import permitted_training_runs
from .sampling import HierarchicalSampler


def current_training_runs(study, bulk=BULK):
    if study not in {'composition','policy_parameter'}:
        return permitted_training_runs(study,bulk)
    base,paths=permitted_training_runs('archive',bulk)
    p=bulk/'transfer_protocols_v2/run_roles.json'
    flag='composition_pretraining_allowed' if study=='composition' else 'parameter_pretraining_allowed'
    ids={r['run_id'] for r in json.loads(p.read_text()) if r[flag]}
    assert ids<=base
    return ids,paths+[p]


class ProgramWorldSampler(HierarchicalSampler):
    def __init__(self,records,seed,event_fraction=.5):
        super().__init__(records,seed,event_fraction)
        self.tree={}
        for r in self.records.values():
            node=self.tree
            for field in ['engine','case','component_id','history_id','effective_family','program_id','world_key']:
                node=node.setdefault(r[field],{})
            node[r['run_id']]=r

    def draw(self,uniform_anchor=False):
        if uniform_anchor:return super().draw(True)
        node=self.tree
        for _ in range(8):node=self._choose(node)
        use_event=bool(node['event_anchors']) and self.rng.random()<self.event_fraction
        anchors=node['event_anchors'] if use_event else node['fixed_anchors']
        return node['run_id'],int(anchors[self.rng.integers(len(anchors))]),'event' if use_event else 'fixed'

    @classmethod
    def for_study(cls,study,seed,event_fraction=.5,bulk=BULK):
        ids,_=current_training_runs(study,bulk)
        metadata={r['run_id']:r for r in json.loads((bulk/'program_sampling_v2/runs.json').read_text())}
        records=[{**r,**metadata[r['run_id']]} for r in json.loads((bulk/'anchor_sampling_v1/runs.json').read_text()) if r['run_id'] in ids]
        assert {r['run_id'] for r in records}==ids
        norm=json.loads((bulk/'normalization_v1'/(study+'.json')).read_text())
        assert set(norm['training_runs'])==ids,'Refit normalizer; input population changed'
        return cls(records,seed,event_fraction)


def main():
    out=BULK/'program_sampling_v2'
    if out.exists():raise FileExistsError('Preserve previous index')
    anchor_path=BULK/'anchor_sampling_v1/runs.json'
    anchors=json.loads(anchor_path.read_text())
    programs={r['run_id']:r for r in json.loads((BULK/'policy_programs_v1/runs.json').read_text())}
    rows=[]
    for a in anchors:
        p=programs[a['run_id']]
        world=json.dumps([p['world'],p['hidden_world_reference_only']],sort_keys=True,separators=(',',':'))
        rows.append({k:a[k] for k in ['run_id','engine','case','component_id']} | {
            'history_id':p['history_id'],'effective_family':p['effective_family'],
            'program_id':p['program_id'],'world_key':hashlib.sha256(world.encode()).hexdigest()})
    dump(out/'runs.json',rows)
    studies=['archive','composition','policy_parameter','family_stopping_squeeze','family_lateral_escape',
             'family_occluded_vulnerable','family_merge_interaction','family_narrow_overtake']
    checks={}
    for study in studies:
        sampler=ProgramWorldSampler.for_study(study,22)
        ids,dependencies=current_training_runs(study)
        seen=collections.Counter()
        for _ in range(10000):
            rid,tick,kind=sampler.draw()
            assert rid in ids
            row=sampler.records[rid]
            assert tick in row['event_anchors'] if kind=='event' else tick in row['fixed_anchors']
            seen[row['engine']+':'+kind]+=1
        checks[study]={'training_runs':len(ids),'verified_draws':10000,'exposure':dict(seen),
            'normalization_training_ids_exactly_equal':True,
            'normalizer_sha256':sha(BULK/'normalization_v1'/(study+'.json')),
            'assignment_dependencies':{str(p.relative_to(BULK)):sha(p) for p in dependencies}}
    report={'status':'ALL_EIGHT_PROTOCOL_SAMPLERS_VERIFIED','training_release':False,
            'index_runs':len(rows),'sampling_order':['engine','case','component','observed history','effective family','exact executed program','declared world','run','anchor'],
            'world_identity_reference_only':True,'world_weighting_is_not_traffic_probability':True,
            'normalizer_reuse':'v2 policy exclusions have exactly identical permitted TRAIN IDs to the fitted v1 normalizers; exact set equality enforced for every study.',
            'studies':checks,'code_sha256':sha(Path(__file__)),
            'anchor_index_sha256':sha(anchor_path),'outputs':{'runs.json':sha(out/'runs.json')}}
    dump(REPORT/'PROGRAM_SAMPLING.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='studies'},indent=2))


if __name__=='__main__':main()
