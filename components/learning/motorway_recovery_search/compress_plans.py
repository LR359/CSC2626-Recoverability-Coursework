"""Keep exact model-result bytes in a lossless volume, plus readable summaries."""
import json,hashlib,os
from .common import BASE,ROOT,write,digest
from .zstd_codec import encode,decode

def run():
    count=0;saved=0
    for p in sorted(p for folder in ['search','comparison','comparison_h1','live_plans'] for p in (BASE/folder).glob('*.json')):
        if p.name.endswith('_response.json'):continue
        raw=p.read_bytes();r=json.loads(raw)
        if 'candidates' not in r:continue
        compressed=encode(raw);h=hashlib.sha256(raw).hexdigest();assert hashlib.sha256(decode(compressed)).hexdigest()==h
        archive=p.with_suffix('.full.json.zst');temp=archive.with_suffix('.partial');temp.write_bytes(compressed);os.replace(str(temp),str(archive));n=len(r.pop('candidates'));r.update(candidate_records_in_source_file=n,full_record_archive=str(archive.relative_to(ROOT)),full_record_sha256=h,full_record_archive_sha256=digest(archive),storage_note='Exact original pretty-printed JSON, including all rollout arrays, is preserved in the lossless archive. This file is the readable summary.')
        temp=p.with_suffix('.summary.tmp');write(temp,r);os.replace(str(temp),str(p));entry=dict(summary=str(p.relative_to(ROOT)),archive=str(archive.relative_to(ROOT)),original_sha256=h,archive_sha256=digest(archive),original_bytes=len(raw),archive_bytes=len(compressed),candidates=n)
        with (BASE/'model_storage.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
        count+=1;saved+=len(raw)-len(compressed)-p.stat().st_size
    print('LOSSLESS_MODEL_STORAGE',count,'bytes_saved',saved,flush=True)

if __name__=='__main__':run()
