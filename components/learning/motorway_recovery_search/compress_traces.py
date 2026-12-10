"""Lossless, verified trace repacking; never drop frames or failed trials."""
import gzip,lzma,hashlib,json,time,os
from concurrent.futures import ThreadPoolExecutor
from .common import BASE,write,digest
from .zstd_codec import encode,decode
def repack(p):
 dest=p.with_suffix('.zst');meta=p.parent/'trace_storage.json'
 if dest.exists():return
 temporary=dest.with_suffix('.zst.partial');old=digest(p);start=time.time()
 with gzip.open(str(p),'rb') as src:data=src.read()
 h=hashlib.sha256(data).hexdigest();compressed=encode(data);assert hashlib.sha256(decode(compressed)).hexdigest()==h,'Lossless verification failed';temporary.write_bytes(compressed);temporary.rename(dest);write(meta,dict(codec='zstd level9',original_gzip_sha256=old,uncompressed_sha256=h,uncompressed_bytes=len(data),compressed_sha256=digest(dest),gzip_bytes=p.stat().st_size,compressed_bytes=dest.stat().st_size,wall_seconds=time.time()-start));p.unlink()
def eligible(p):
 if not (p.parent/'outcome.json').exists() or (p.parent/'trace.jsonl.xz').exists() or (p.parent/'trace.jsonl.zst').exists():return False
 if not p.parent.name.startswith('m13_'):return False
 job=json.loads((p.parent/'job.json').read_text())['job'];lineage=job.get('lineage')
 # Preserve all potential reference histories until the old producer has consumed
 # one. Running evaluators and the producer never lose their input file.
 if job.get('kind')=='main_reference' and not (BASE/'search'/(lineage+'_U.json')).exists():return False
 return True
def run():
 with ThreadPoolExecutor(max_workers=3) as pool:
  while True:
   pending=[p for p in sorted((BASE/'runs').glob('m13_*/trace.jsonl.gz')) if eligible(p)]
   if pending:
    list(pool.map(repack,pending));print('LOSSLESS_REPACK',len(pending),flush=True)
   if (BASE/'COMPRESSION_FINISHED').exists():break
   time.sleep(5)
if __name__=='__main__':run()
