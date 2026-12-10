"""One-command owned-server replay using the existing CARLA Python environment."""
import os,sys,hashlib,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).absolute().parent.parent

def main():
 source=ROOT/'video_replica_1034/numeric_resolver.c';digest=hashlib.sha256(source.read_bytes()).hexdigest()[:12]
 lib=Path(tempfile.gettempdir())/('video_replica_1034_resolver_'+digest+'.so')
 if not lib.exists():subprocess.run(['gcc','-shared','-fPIC','-o',str(lib),str(source),'-ldl'],check=True)
 env=dict(os.environ,LD_PRELOAD=str(lib));py=str(ROOT/'.venv/bin/python')
 def call(module,args=()):subprocess.run([py,'-m',module]+list(args),cwd=ROOT,env=env,check=True)
 call('video_replica_1034.runtime',['start'])
 try:call('video_replica_1034.run',sys.argv[1:])
 finally:call('video_replica_1034.runtime',['stop'])
if __name__=='__main__':main()
