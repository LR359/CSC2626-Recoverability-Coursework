import json,sys,os,traceback
from pathlib import Path
from .runner import execute
if __name__=='__main__':
 for job in json.loads(Path(sys.argv[1]).read_text()):
  try:
   out=execute(job)
   if job.get('evaluate',False):
    from .evaluate import evaluate
    evaluate(out)
  except Exception:
   traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
 sys.stdout.flush();os._exit(0)
