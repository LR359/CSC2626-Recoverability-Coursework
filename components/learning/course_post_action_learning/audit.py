"""Development label adequacy, reported without adaptive scenario selection."""
import collections
from .common import BASE,read,write,immutable
from .selection import checked

def main():
    result={}
    for split in ['train','validation']:
        data=read(BASE/(split+'_data.json'));profiles=data['profiles'];types=collections.Counter();signatures=collections.defaultdict(set);pairs=collections.defaultdict(dict)
        gains=losses=unchanged=unknown=0;changed_groups=set();baseline=[]
        for p in profiles:
            known=all(p['mask']);n=sum(m and y>=0 for m,y in zip(p['mask'],p['targets']))
            types['unresolved' if not known else ('all_supported' if n==6 else ('all_refuted' if n==0 else 'mixed'))]+=1
            pairs[(p['context'],p['prefix'])][p['condition']]=p
            if p['condition']=='post_action':
                signatures[p['corridor']].add(tuple('?' if not m else ('+' if y>=0 else '-') for m,y in zip(p['mask'],p['targets'])))
                fixed=checked(p,['B','B_g06','R_d16']);oracle=checked(p,p['policies'])
                baseline.append(dict(id=p['id'],group=p['group'],fixed=fixed,exhaustive=oracle,
                    regret_m=oracle['progress_m']-fixed['progress_m'] if oracle['supported'] and fixed['supported'] else None))
        for ends in pairs.values():
            a,b=ends['early'],ends['post_action']
            for x,y,m,n in zip(a['targets'],b['targets'],a['mask'],b['mask']):
                if not (m and n):unknown+=1;continue
                if x<0<=y:gains+=1;changed_groups.add(a['group'])
                elif y<0<=x:losses+=1;changed_groups.add(a['group'])
                else:unchanged+=1
        records=data['records']
        result[split]=dict(assigned_references=data['assigned'],qualified_references=data['qualified'],profiles=len(profiles),types=dict(types),
            temporal=dict(gains=gains,losses=losses,unchanged=unchanged,unknown=unknown,groups_with_changes=sorted(changed_groups)),
            post_action_sign_patterns_by_corridor={k:[list(s) for s in sorted(v)] for k,v in signatures.items()},
            terminal_ablation_changed_values=data['no_terminal_changed_targets'],terminal_ablation_changed_signs=sum((r['target']>=0)!=(r['no_terminal_target']>=0) for r in records if r['qualified']),
            fixed_pilot_shortlist=baseline,clipped_targets=sum(abs(r['raw_margin'])>2 for r in records),
            interpretation='Contrast adequacy is descriptive. No cases are replaced, no safety limits relaxed, and no fitting rule is selected from these results.')
    immutable(BASE/'DATA_AUDIT.json',result)
    print('DEVELOPMENT LABEL AUDIT', {s:{k:v for k,v in r.items() if k not in ['fixed_pilot_shortlist','post_action_sign_patterns_by_corridor']} for s,r in result.items()},flush=True)
if __name__=='__main__':main()
