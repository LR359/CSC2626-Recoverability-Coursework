"""Recompute finite-world labels from every full trace included in a portable package."""
from .common import BASE,read,write
from .evidence_v2 import rescore
from .evidence import aggregate,library_status
def main():
 results=[]
 for path in sorted((BASE/'matrices').glob('*.json')):
  g=read(path);rs=[rescore(r) for r in g['records']];statuses=[aggregate(g['parent']['worlds'],[r for r in rs if r['policy']==i]) for i in range(6)];results.append(dict(parent=g['parent']['id'],policies=statuses,library=library_status(statuses),world_runs=len(rs)))
 write(BASE/'portable_recomputed_summary.json',results)
 for r in results:print(r)
if __name__=='__main__':main()
