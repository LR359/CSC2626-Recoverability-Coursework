"""Python 3.7 CARLA to isolated current-PyTorch inference, without evaluator inputs."""
import subprocess,json,time
from pathlib import Path
class Bridge:
 def __init__(self,spec):
  # Keep the venv entry point; resolving its symlink loses its installed packages.
  self.process=subprocess.Popen([str(Path('.venv-learning/bin/python').absolute()),'-m','research_selection.engine.inference',json.dumps(spec)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,bufsize=1)
 def __call__(self,context):
  self.process.stdin.write(json.dumps(context)+'\n');self.process.stdin.flush();line=self.process.stdout.readline()
  if not line:raise RuntimeError('Inference process ended: '+self.process.stderr.read()[-2000:])
  result=json.loads(line)
  if not result['ok']:raise RuntimeError(result['error'])
  return result['result']
 def close(self):
  self.process.stdin.close()
  try:self.process.wait(timeout=20)
  except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=10)
