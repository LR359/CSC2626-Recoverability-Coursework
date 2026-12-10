"""Construct label-blind archive split candidates; never release training here.

All context-equivalence graphs are joined for fair comparisons of history lengths.
Missing RC19 parents get explicit virtual provenance nodes, not invented records.
"""
import collections
import gzip
import hashlib
import json
from pathlib import Path

from .common import BULK, DATA, REPORT, dump, sha
from .grouping import Components, source_key

STRATA={
    'stopping_squeeze':{'RC01','RC09'},
    'lateral_escape':{'RC03','RC04','RC05','RC06','RC10','RC11','RC12','RC18'},
    'occluded_vulnerable':{'RC13','RC14'},
    'merge_interaction':{'RC07','RC15'},
    'narrow_overtake':{'RC08','RC16'},
}
SALT='mission22_archive_candidate_20261205_v1'


def partition(component_id):
    value=int(hashlib.sha256((SALT+'|'+component_id).encode()).hexdigest()[:16],16)/2**64
    return 'train' if value<.6 else 'validation' if value<.8 else 'retrospective_test'


def main():
    runs=[json.loads(l) for l in gzip.open(DATA/'runs.jsonl.gz','rt')]
    nodes={source_key(r) for r in runs}
    audit=json.loads((REPORT/'GROUP_AUDIT.json').read_text())
    virtual=set()
    for x in audit['rc19_links']:
        virtual.add('teammate_rcx|'+x['parent_case']+':'+x['anchor'])
    graph=Components(nodes|virtual)
    used=[]
    paths=sorted((BULK/'group_audit_v1').glob('components_*.json'))+[BULK/'group_near_v1/components.json']
    for p in paths:
        for group in json.loads(p.read_text()):
            for n in group[1:]:graph.join(group[0],n)
        used.append({'path':str(p),'sha256':sha(p)})
    for x in audit['rc19_links']:
        parent='teammate_rcx|'+x['parent_case']+':'+x['anchor']
        graph.join(x['child'],parent)
        for existing in x['parents']:graph.join(parent,existing)
    rows=[];mapping={}
    for group in graph.groups():
        real=sorted(set(group)&nodes)
        if not real:continue
        cid='m22g_'+hashlib.sha256('\n'.join(group).encode()).hexdigest()[:20]
        split=partition(cid)
        exclusions=set()
        for key in group:
            if key.startswith('teammate_rcx|'):
                case=key.split('|')[1].split(':')[0]
                exclusions.update(name for name,cases in STRATA.items() if case in cases)
        row={'component_id':cid,'split_candidate':split,'members':group,
             'virtual_parent_nodes':sorted(set(group)-nodes),'family_exclusion_strata':sorted(exclusions)}
        rows.append(row)
        for n in group:mapping[n]=row
    bycase=collections.defaultdict(collections.Counter);entry_rows=[]
    for r in runs:
        m=mapping[source_key(r)]
        if r.get('has_sequence'):bycase[r['source']+':'+r['case']][m['split_candidate']]+=1
        entry_rows.append({'run_id':r['run_id'],'source_group':source_key(r),'component_id':m['component_id'],
            'split_candidate':m['split_candidate'],'upstream_split':r['split'],
            'has_sequence':r.get('has_sequence',False),'family_exclusion_strata':m['family_exclusion_strata']})
    out=BULK/'split_candidates_v1';out.mkdir(parents=True,exist_ok=True)
    dump(out/'components.json',rows);dump(out/'runs.json',entry_rows)
    # Independently verify all previously discovered equivalence edges/components.
    for p in paths:
        for group in json.loads(p.read_text()):
            assert len({mapping[n]['split_candidate'] for n in group})==1
    for x in audit['rc19_links']:
        assert mapping[x['child']]['component_id']==mapping['teammate_rcx|'+x['parent_case']+':'+x['anchor']]['component_id']
    report={'status':'GROUPED_ARCHIVE_SPLIT_CANDIDATES_CREATED_NOT_RELEASED',
            'salt':SALT,'policy':'Deterministic component hash 60/20/20; no outcome balancing or tuning.',
            'run_assignments':len(entry_rows),'components':len(rows),
            'component_splits':dict(collections.Counter(r['split_candidate'] for r in rows)),
            'sequence_splits':dict(collections.Counter(r['split_candidate'] for r in entry_rows if r['has_sequence'])),
            'case_sequence_coverage':{k:dict(v) for k,v in bycase.items()},
            'cases_without_all_three_partitions':[k for k,v in bycase.items() if len(v)!=3],
            'all_discovered_equivalences_co_partitioned':True,
            'virtual_parent_nodes':len(virtual-nodes),'training_release':False,
            'outstanding':['Shifted-window overlap audit','Policy-library transfer exclusions',
                           'Parameter-transfer manifests','Original-project target contract qualification',
                           'Historical-source crosswalk and final source/split freeze'],
            'inputs':used,'source_code_sha256':sha(Path(__file__)),
            'outputs':{p.name:sha(p) for p in out.glob('*.json')}}
    dump(REPORT/'SPLIT_CANDIDATES.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['inputs','outputs']},indent=2))


if __name__=='__main__':main()
