import sys
from .common import BASE,read,write
from .campaign import MAIN_SITES,data_hashes
from .development import parent
from .audit import development_group
worker=int(sys.argv[1]);family=sys.argv[2];p=parent(family,'B','U' if family in ['SF02','SF03'] else 'K',400+worker);s=next(s for s in read(BASE/'site_candidates.json') if s['id']==MAIN_SITES[family][0]);rs=development_group(p,s,policies=[0,1,3],worker=worker);g=read(BASE/'development_groups'/(p['id']+'.json'));write(BASE/'runtime'/('worker%d_semantic_qualification.json'%worker),dict(valid=all(r['valid'] for r in rs),matched=g['initial_audit']['match'],data_hashes=data_hashes(),attempts=[r['attempt'] for r in rs]))
