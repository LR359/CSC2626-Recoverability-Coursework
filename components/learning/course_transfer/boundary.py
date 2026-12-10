"""Require both endpoint decisions to detect a parameter-induced support change."""
from .common import *

def main():
 d=read(BASE/'confirmation_PREDICTIONS.json');out=[]
 for name in sorted({r['model'] for r in d['predictions']}):
  look={r['tag']:r for r in d['predictions'] if r['model']==name};changed=[]
  for p in d['parameter_deltas']:
   if p['model']!=name:continue
   a=look[p['base']];b=look[p['changed']]
   if p['scored'] and (a['margin']>=0)!=(b['margin']>=0):
    changed.append(dict(base=a['tag'],changed=b['tag'],base_prediction=a['prediction'],changed_prediction=b['prediction'],both_decisions_correct=(a['prediction']>=0)==(a['margin']>=0) and (b['prediction']>=0)==(b['margin']>=0)))
  out.append(dict(model=name,support_changes=len(changed),correctly_discriminated=sum(x['both_decisions_correct'] for x in changed),cases=changed))
 write(BASE/'BOUNDARY_TRANSFER.json',dict(records=out,scope='Both endpoints must be classified correctly to identify an actual parameter-induced support change; rejecting both is not successful discrimination.'))
if __name__=='__main__':main()
