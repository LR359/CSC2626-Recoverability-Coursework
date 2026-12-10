"""Portable review: all numerical evidence, weights and four full prefix traces."""
import json,zipfile,hashlib
from .common import *


def main():
 target=BASE/'course_motorway_transfer_review_v1.zip';files=set()
 for folder in list(ROOT.glob('course_*'))+[ROOT/x for x in ['base_scenes','motorway_recovery_search','video_replica_1034','research_selection']]:
  if folder.is_dir():files.update(p for p in folder.rglob('*') if p.is_file() and p.suffix in {'.py','.md'} and '__pycache__' not in p.parts)
 for p in BASE.rglob('*'):
  if not p.is_file():continue
  rel=p.relative_to(BASE)
  if rel.parts[0] in {'runtime','logs'}:continue
  if p.name in {'PACKAGE.json','PUBLICATION.json','PORTABLE_CHECK.json','SHA256SUMS.txt'} or p.suffix=='.zip':continue
  if p.name=='trace.jsonl.gz':
   if p.parent.name not in {'td00_open_cue_R','td00_open_cue_R_duration22','td00_occupied_cue_BR','td00_occupied_cue_BR_stage07'}:continue
  elif p.suffix not in {'.json','.npz','.md','.png','.html','.py'}:continue
  files.add(p)
 for p in (SOURCE/'models').rglob('*'):
  if p.is_file() and p.suffix in {'.pt','.json'}:files.add(p)
 files.update(SOURCE/n for n in ['dataset_v1.npz','dataset_v1.json'])
 files.update([CONFIG,ROOT/'configs/course_comparison/frozen_v1.json',ROOT/'configs/mission13/route.json',ROOT/'tests/test_course_transfer.py'])
 for name in ['COURSEWORK_STATUS.md','COURSEWORK_RESULTS_SUMMARY.md','ARTIFACTS.md']:files.add(ROOT/'docs'/name)
 manifest=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)]
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(files):z.write(p,str(p.relative_to(ROOT)))
  z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
  z.writestr('START_HERE.txt','Motorway parameter transfer and causal imagination review\n\nOpen reports/course_transfer/index.html after extracting. Read INTERPRETATION.md for claim boundaries.\n\nIncludes all 102 physical outcome records, processed histories, nine unchanged original checkpoints, source and four full development prefix traces used by the imagination experiment. The remaining 98 complete raw traces remain on the workstation; their hashes are recorded. This compact archive is not the complete native evidence archive.\n\nWith Python, NumPy, PyTorch, Shapely and pytest installed, run:\npython -m course_transfer.verify\npython -m pytest -q tests/test_course_transfer.py\n\nCUDA is required by the original evaluation scripts; verification recomputes predictions on CPU. Native road/reference re-evaluation requires CARLA, the original environment and raw traces. No simulator or virtual environment is bundled.\n')
 receipt=dict(file=target.name,bytes=target.stat().st_size,sha256=sha(target),payload_files=len(files),under_512_decimal_MB=target.stat().st_size<512000000,full_raw_traces_included=4,scope='All 102 compact physical outcomes and processed model inputs; nine frozen weights; four full prefix traces for imagination. Remaining full traces retained locally.')
 assert receipt['under_512_decimal_MB'];write(BASE/'PACKAGE.json',receipt);(BASE/'SHA256SUMS.txt').write_text(receipt['sha256']+'  '+target.name+'\n');print(receipt)
if __name__=='__main__':main()
