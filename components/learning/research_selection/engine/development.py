"""Logged physical qualification only; no final-test parents or labels exist yet."""
import sys,math,json
from .common import BASE,write,read
from .families import definition
from .semantic import audit_definition

def parent(family,variant='A',regime='K',index=0):
 worlds=['yield','cruise'] if family=='SF02' and regime=='U' else ['absent','present'] if family=='SF03' and regime=='U' else ['cruise']
 return dict(id='dev_%s_%s_%s_%03d'%(family,variant,regime,index),family=family,variant=variant,regime=regime,worlds=worlds,split='DEVELOPMENT',panel='development',parameters=dict(actor_speed=3. if variant=='A' else 4.,phase_m=75. if family=='SF01' and variant=='A' else 45. if family in ['SF03','SF04'] and variant=='A' else 8. if family=='SF03' else 25.,obstruction_s=50.))
def draw(site,p,path):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from .geometry import Route
 d=definition(p,site,p['worlds'][0]);fig,ax=plt.subplots(figsize=(10,7));r=Route(d['public']['ego_route']);o=Route(site['other_route'])
 for route,width,color in [(r,site['width'],'#bfc8d4'),(o,site['other_width'],'#d8dfe8')]:
  poly=route.corridor(width);x,y=poly.exterior.xy;ax.fill(x,y,color=color);ax.plot(route.xy[:,0],route.xy[:,1],'--',color='#687888',lw=.8)
 mp=Route(d['public']['maneuver_route']);ax.plot(mp.xy[:,0],mp.xy[:,1],color='#168b83',label='Complete maneuver path');ep=r.at(0);ax.scatter(ep[0],ep[1],s=70,color='blue',label='Ego spawn')
 for actor in d['actors']:
  a=Route(actor['route']).at(actor['start_s']);ax.scatter(a[0],a[1],color='#b63c36');ax.annotate(actor['role'],a[:2])
 for obj in d['static']:ax.scatter(*obj['pose'][:2],marker='s',color='black');ax.annotate(obj['role'],obj['pose'][:2])
 ax.set_aspect('equal');ax.set_title(site['id']+'\nMeasured OpenDRIVE geometry; planned construction, not a passing result');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(path,dpi=140);plt.close(fig)
def execute(family,site_id,policy=0,variant='A',capture=False):
 from .runner import run
 sites=read(BASE/'site_candidates.json');site=next(s for s in sites if s['id']==site_id);p=parent(family,variant,index=len(list((BASE/'development').glob('*.json'))) if (BASE/'development').exists() else 0)
 audit=audit_definition(definition(p,site,p['worlds'][0]),site);assert audit['valid'],audit
 result=run(p,site,policy,p['worlds'][0],capture=capture);write(BASE/'development'/(result['attempt']+'.json'),dict(parent=p,site_id=site_id,result=result));print(json.dumps(result),flush=True)
if __name__=='__main__':execute(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4] if len(sys.argv)>4 else 'A','--capture' in sys.argv)
