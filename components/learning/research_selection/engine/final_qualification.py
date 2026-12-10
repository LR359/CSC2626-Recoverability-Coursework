"""Fresh-process qualification of the acquisition implementation, no held-out labels."""
import copy,sys
from .campaign import make_manifest,data_hashes
from .common import BASE,read,write
from .audit import development_group

def main(worker,family):
 manifest=make_manifest();hashes=data_hashes();sites={s['id']:s for s in read(BASE/'site_candidates.json')};selected=[]
 for v in 'ABCDE':
  for sid in sorted({p['site_id'] for p in manifest['parents'] if p['family']==family}):
   pool=[p for p in manifest['parents'] if p['family']==family and p['variant']==v and p['site_id']==sid];pool.sort(key=lambda p:p['cluster']);selected.append(copy.deepcopy(pool[0 if len(selected)%2==0 else -1]))
 receipt=[]
 for i,p in enumerate(selected):
  p.update(id='qualification_v1_%s_%02d'%(family,i),split='DEVELOPMENT',panel='final_qualification');assert hashes==data_hashes(),'Do not edit acquisition sources during a qualification process'
  rs=development_group(p,sites[p['site_id']],worker=worker);receipt.append(dict(parent=p,attempts=[r['attempt'] for r in rs],valid=all(r['valid'] for r in rs)));write(BASE/'runtime'/('final_qualification_'+family+'.json'),dict(data_hashes=hashes,groups=receipt))
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
