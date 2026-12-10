"""Continue the authorized mission through every phase; stop on any failed gate."""
import subprocess,time,json,fcntl
from datetime import datetime,timezone
from .common import ROOT,BASE,read,write
from .campaign import run

def record(phase,status,**extra):
    row=dict(utc=datetime.now(timezone.utc).isoformat(),phase=phase,status=status,**extra)
    with (BASE/'PHASE_LEDGER.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(phase,status,extra,flush=True)

def main():
    record('development','WAITING')
    while not all((BASE/(s+'_data.json')).exists() for s in ['train','validation']):
        state=subprocess.check_output(['systemctl','--user','show','course-m17-development.service','-p','ActiveState','--value'],text=True).strip()
        assert state in ['active','activating'],'Development stopped without complete qualified datasets: '+state
        time.sleep(10)
    for split in ['train','validation']:
        with (BASE/(split+'_pack.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_SH)
            read(BASE/(split+'_data.json'))
    record('development','COMPLETE')
    for phase in ['fit','confirmation','students','demos','close']:
        record(phase,'STARTED');start=time.time()
        try:run('campaign',phase)
        except BaseException as e:
            record(phase,'FAILED',reason=str(e),elapsed_seconds=time.time()-start);raise
        record(phase,'COMPLETE',elapsed_seconds=time.time()-start)
    assert read(BASE/'RELEASE.json')['complete']
    record('mission17','PACKAGES_READY_FOR_VISUAL_REVIEW')
if __name__=='__main__':main()
