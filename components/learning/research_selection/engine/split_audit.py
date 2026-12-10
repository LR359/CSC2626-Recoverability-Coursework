"""Physical generator identity audit; evaluator fingerprints never become model inputs."""
import json,hashlib,collections
from .common import BASE,read,write
from .campaign import make_manifest
from .families import definition

def audit(m):
 sites={s['id']:s for s in read(BASE/'site_candidates.json')};by=collections.defaultdict(list)
 for p in m['parents']:
  d=definition(p,sites[p['site_id']],p['worlds'][-1]);key=dict(map=d['map'],public=d['public'],actors=d['actors'],static=d['static'],worlds=p['worlds'])
  # Display/provenance text is not physical query identity.
  key['public'].pop('actor_initialization',None);fingerprint=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest();by[fingerprint].append(p)
 collisions=[dict(ids=[p['id'] for p in ps],splits=sorted({p['split'] for p in ps})) for ps in by.values() if len(ps)>1];leaks=[x for x in collisions if len(x['splits'])>1]
 return dict(parents=len(m['parents']),unique_physical_queries=len(by),lineage_roots=len({p['root_id'] for p in m['parents']}),exact_duplicates=collisions,cross_split_exact_duplicates=leaks,split_counts=dict(collections.Counter(p['split'] for p in m['parents'])),test_panel_counts=dict(collections.Counter(p['panel'] for p in m['parents'] if p['split']=='TEST')),near_clone_rule=m['split_buffer'],limits='Grid-cell siblings grouped conservatively. Measured-history nearest-neighbor audit follows acquisition; site IDs never enter learners.')
if __name__=='__main__':
 result=audit(make_manifest());write(BASE/'prospective_split_audit.json',result);print({k:v for k,v in result.items() if k not in ['exact_duplicates','near_clone_rule','limits']});assert not result['cross_split_exact_duplicates']
