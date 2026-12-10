import sys
from .common import BASE,read,write
from .campaign import MAIN_SITES,data_hashes
from .development import parent
from .audit import development_group
w=int(sys.argv[1]);family=sys.argv[2];variant={'SF01':'C','SF02':'E','SF03':'D','SF04':'C'}[family];regime='U' if family in ['SF02','SF03'] else 'K';p=parent(family,variant,regime,390);p['id']='qualification_v2_'+family;s=next(s for s in read(BASE/'site_candidates.json') if s['id']==MAIN_SITES[family][0]);rs=development_group(p,s,worker=w);write(BASE/'runtime'/('metadata_qualification_'+family+'.json'),dict(data_hashes=data_hashes(),attempts=[r['attempt'] for r in rs],valid=all(r['valid'] for r in rs)))
