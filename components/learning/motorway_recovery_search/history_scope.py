"""Fail closed on the prospectively frozen common-history tolerances."""
import json,hashlib,os
from .common import BASE,write
from .closure_audit import prefix,compare

def qualify(runs):
    if len(runs)==1:return dict(qualified=True,scope='single declared world',comparisons=[])
    key=hashlib.sha256(json.dumps(runs).encode()).hexdigest()
    path=BASE/'history_qualification'/(key+'.json')
    if path.exists():return json.loads(path.read_text())
    queries=[json.loads((BASE/'runs'/r/'execution.json').read_text()).get('query') for r in runs]
    if any(q is None for q in queries) or max(queries)>=4.:
        result=dict(qualified=False,runs=runs,queries=queries,reason='Missing query or query at/after future branch; cannot claim same-history response.')
    else:
        # Include the physical sample immediately following the query-entry hold.
        # This preserves the original 5 mm, 5 mm/s and 1e-6 control tolerances.
        rr=[prefix(r,min(queries)+.02000001) for r in runs];comparisons=[compare(rr[0],r) for r in rr[1:]]
        result=dict(qualified=len(set(queries))==1 and all(c['matched'] for c in comparisons),runs=runs,queries=queries,comparisons=comparisons,scope='Actual public history and applied controls through delivered query, before future branch. No post-hoc tolerance relaxation.')
    temp=path.with_suffix('.%d.tmp'%os.getpid());write(temp,result);os.replace(str(temp),str(path));return result

def checked_status(tags,outcomes,input_run=None):
    from .archive import group_status
    status=group_status(outcomes)
    compared=([input_run]+tags) if input_run else tags
    if len(compared)>1 and all(o is not None for o in outcomes) and not qualify(compared)['qualified']:return 'UNKNOWN'
    return status
