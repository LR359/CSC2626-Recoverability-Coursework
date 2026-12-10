"""Transactional physical-work queue; every claim has a unique attempt ID.
This is local orchestration, not a simulator or reference-label shortcut.
"""
import sqlite3,json,time,os,sys,traceback
from .common import BASE,write
DB=BASE/'work.sqlite3'
def connect():
 db=sqlite3.connect(str(DB),timeout=60);db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, kind TEXT, status TEXT, worker TEXT, job TEXT, error TEXT)');db.commit();return db
def enqueue(jobs):
 db=connect()
 for j in jobs:db.execute('INSERT OR IGNORE INTO jobs VALUES (?,?,?,NULL,?,NULL)',(j['tag'],j.get('kind','search'),'PENDING',json.dumps(j)))
 db.commit();db.close()
def claim(worker):
 db=connect();db.execute('BEGIN IMMEDIATE');row=db.execute("SELECT id,job FROM jobs WHERE status='PENDING' ORDER BY rowid LIMIT 1").fetchone()
 if row:db.execute("UPDATE jobs SET status='RUNNING',worker=? WHERE id=?",(worker,row[0]))
 db.commit();db.close();return json.loads(row[1]) if row else None
def finish(tag,status,error=None):
 db=connect();db.execute('UPDATE jobs SET status=?,error=? WHERE id=?',(status,error,tag));db.commit();db.close()
def worker():
 from .runner import execute
 from .evaluate import evaluate
 name=os.environ.get('MISSION13_PORT','28200')
 while True:
  job=claim(name)
  if job is None:
   if (BASE/'QUEUE_FINISHED').exists():break
   time.sleep(2);continue
  try:out=execute(job);evaluate(out);finish(job['tag'],'COMPLETE')
  except Exception:
   error=traceback.format_exc();print(error,flush=True);finish(job['tag'],'FAILED',error)
   # Fail closed after a world error; do not advance a potentially dirty world.
   sys.stdout.flush();os._exit(1)
 sys.stdout.flush();os._exit(0)
if __name__=='__main__':worker()
