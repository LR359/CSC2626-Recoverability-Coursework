"""Pre-main variant construction matrix; every failed attempt remains in the ledger."""
from .common import BASE,read,write
from .development import parent
from .audit import development_group
SITES={'SF01':['SF01_Town01_r1_l-1','SF01_Town01_r4_l-1'],'SF02':['SF02_Town04_r6_l4','SF02_Town04_r22_l-3'],'SF03':['SF03_Town01_j54_r61_l1','SF03_Town01_j87_r93_l1'],'SF04':['SF04_Town01_j26_r41_l1','SF04_Town01_j54_r61_l1']}
def run(worker):
 families=['SF02'] if worker==1 else ['SF01','SF03','SF04'];sites=read(BASE/'site_candidates.json');receipts=[]
 for family in families:
  for i,variant in enumerate('ABCDE'):
   site=next(s for s in sites if s['id']==SITES[family][i%2]);regime='U' if family=='SF03' and variant!='A' or family=='SF02' and variant=='E' else 'K';p=parent(family,variant,regime,200+i)
   if family=='SF01':p['parameters'].update(phase_m=dict(A=75,B=30,C=45,D=45,E=75)[variant],actor_speed=3. if variant in 'AE' else 5.)
   if family=='SF02':p['parameters'].update(phase_m=dict(A=25,B=4,C=35,D=20,E=15)[variant],actor_speed=dict(A=3.,B=4.,C=8.,D=6.,E=6.)[variant],lane_end_s=80. if variant=='D' else 98.)
   if family=='SF03':p['parameters'].update(release_s=9. if variant in 'CE' else 6.)
   if family=='SF04':p['parameters'].update(phase_m=25. if variant in 'CD' else 45.)
   path=BASE/'development_groups'/(p['id']+'.json')
   if path.exists() and 'initial_audit' in read(path):continue
   try:records=development_group(p,site,worker=worker);receipts.append(dict(parent=p['id'],status='EXECUTED',cells=len(records)))
   except Exception as e:receipts.append(dict(parent=p['id'],status='BLOCKED_CONSTRUCTION',error=repr(e)))
   write(BASE/'runtime'/('variants_worker%d.json'%worker),receipts)
if __name__=='__main__':
 import sys;run(int(sys.argv[1]))
