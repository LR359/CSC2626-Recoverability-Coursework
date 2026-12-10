"""Three-check ranking; only checked resolved supported labels can teach."""
import itertools
import numpy as np

def proposals(actions,margin,progress):
    non=[i for i,a in enumerate(actions) if a!='B']
    good=sorted([i for i in non if margin[i]>=0],key=lambda i:(-float(progress[i]),actions[i]))[:2]
    fill=sorted([i for i in non if i not in good],key=lambda i:(-float(margin[i]),actions[i]))
    selected=(good+fill)[:2]
    return [actions[i] for i in selected]+['B']

def checked(profile,candidates):
    assert len(candidates)==len(set(candidates))
    lookup={o['action']:o for o in profile['outcomes']}
    checked_rows=[lookup[a] for a in candidates]
    good=[o for o in checked_rows if o['qualified'] and o['status']=='SUPPORTED']
    selected=None
    if good:
        best=max(o['progress_m'] for o in good)
        selected=min([o for o in good if o['progress_m']>=best-.1],key=lambda o:(o['action']!='B',o['action']))
    return dict(candidates=candidates,checks=len(candidates),selected=None if selected is None else selected['action'],
        progress_m=None if selected is None else selected['progress_m'],supported=selected is not None,
        checked_references={o['action']:o['reference_sha256'] for o in checked_rows})

def fixed_shortlist(profiles,actions):
    options=[]
    for pair in itertools.combinations(sorted(a for a in actions if a!='B'),2):
        candidates=list(pair)+['B'];results=[checked(p,candidates) for p in profiles]
        values=[r['progress_m'] for r in results if r['supported']]
        options.append(((-len(values),-float(np.mean(values)) if values else 0.,pair),candidates))
    return min(options)[1]
