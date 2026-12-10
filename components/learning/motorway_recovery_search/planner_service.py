"""Resident proposal/search service, receiving permitted histories only."""
import json,socketserver,time,os
from .common import BASE,write,digest
SOCKET='/tmp/mission13_planner.sock'
class Handler(socketserver.StreamRequestHandler):
 def handle(self):
  from .proposal import predict
  from .fast_search import optimize
  req=json.loads(self.rfile.readline());tag=req['id'];assert tag.replace('_','').isalnum();start=time.perf_counter();arm=req['arm'];h=req['history'];seed=req['seed'];proposal=predict(self.server.models[seed],h,'cpu') if arm in ['P','PU'] else None
  if arm=='P':result=dict(descriptor=proposal['descriptor'],model_rollouts=0,proposal=proposal)
  else:
   search=optimize(h,23000+seed,proposal if arm=='PU' else None);winner=min(search['shortlist'][:6],key=lambda c:c['surrogate']);result=dict(descriptor=winner['descriptor'],model_rollouts=search['model_rollouts']);write(BASE/'live_plans'/(tag+'.json'),search)
  result.update(id=tag,arm=arm,seed=seed,checkpoint_sha256=self.server.model_hashes[seed] if arm in ['P','PU'] else None,planning_seconds=time.perf_counter()-start);write(BASE/'live_plans'/(tag+'_response.json'),result)
  try:self.wfile.write((json.dumps(result)+'\n').encode());self.wfile.flush()
  except (BrokenPipeError,ConnectionResetError):pass
class Server(socketserver.ThreadingUnixStreamServer):daemon_threads=True
def main():
 from .proposal import load
 import torch
 torch.set_num_threads(2)
 if os.path.exists(SOCKET):os.unlink(SOCKET)
 server=Server(SOCKET,Handler);server.models={seed:load(seed,'cpu') for seed in [0,1,2]};server.model_hashes={seed:digest(BASE/'learning'/('proposal_seed%d.pt'%seed)) for seed in [0,1,2]};os.chmod(SOCKET,0o600);write(BASE/'planner_service.json',dict(socket=SOCKET,pid=os.getpid(),ready=True,model_hashes=server.model_hashes,server_code_sha256=digest(__file__)));print('PLANNER_READY',flush=True)
 try:server.serve_forever()
 finally:server.server_close();os.unlink(SOCKET)
if __name__=='__main__':main()
