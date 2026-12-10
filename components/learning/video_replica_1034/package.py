"""Validate and package the final reconstruction without hiding tuning attempts."""
import json,gzip,hashlib,zipfile,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).absolute().parent.parent
BASE=ROOT/'reports/video_replica_1034'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 spec=read(ROOT/'configs/video_replica_1034/scenario.json');final=BASE/'runs/aligned_replica';res=read(final/'result.json');assert read(final/'request.json')['source_sha256']==sha(ROOT/'video_replica_1034/run.py');assert res['complete'] and not res['ego_contacts'] and not res['all_contacts'];assert res['min_body_road_reserve_m']>0 and res['min_clearance_m']['braking_lead']>.3;assert res['speed_rmse_kmh']<2 and abs(res['final_ego_d_m']-3.5)<.1
 rr=[json.loads(l) for l in gzip.open(final/'trace.jsonl.gz','rt')];assert len(rr)==501;assert all(abs(r['time_s']-.02*i)<1e-9 and r['frame']==rr[0]['frame']+i for i,r in enumerate(rr));frames=read(final/'camera_frames.json');assert frames['dashcam']==frames['overhead'] and [r['frame'] for r in frames['dashcam']]==[r['frame'] for r in rr[::2]]
 for n in ['aligned_replica','aligned_brake_only','aligned_late_right','replay_smoke']:
  p=BASE/'runs'/n;assert read(p/'request.json')['spec']==spec;assert read(p/'cleanup.json')==dict(remaining_actor_ids=[],success=True)
 check=read(BASE/'runs/replay_smoke/result.json');assert check['complete'] and not check['ego_contacts'] and check['speed_rmse_kmh']<2;assert read(BASE/'runtime/stopped.json')['actors_clean']
 allruns=[]
 for p in sorted((BASE/'runs').iterdir()):
  r=read(p/'result.json') if (p/'result.json').exists() else {};allruns.append(dict(run=p.name,complete=r.get('complete',False),variant=r.get('variant'),ego_contact_notifications=len(r.get('ego_contacts',[])),speed_rmse_kmh=r.get('speed_rmse_kmh'),request_sha256=sha(p/'request.json')))
 videos=read(BASE/'VIDEO_VALIDATION.json');assert all(sha(BASE/'videos'/n)==r['sha256'] for n,r in videos.items())
 validation=dict(passed=True,source_video_sha256=sha(spec['source_video']),source_primary_interval_s=spec['source_primary_interval_s'],source_duration_s=35.349,final_run='aligned_replica',final_config_sha256=sha(ROOT/'configs/video_replica_1034/scenario.json'),continuous_state_frames=501,paired_camera_frames=251,cameras_same_physical_execution=True,all_final_configs_equal=True,clean_actor_shutdown=True,one_command_replay_passed=True,headless_replay_clearance_m=check['min_clearance_m']['braking_lead'],source_hud_speed_rmse_kmh=res['speed_rmse_kmh'],sensor_contact_notifications=0,road_body_reserve_positive=True,attempts=allruns,limitations='Scripted estimated scene. No metric recovery certificate, proprietary AES reconstruction, or trained-model evaluation. See RECONSTRUCTION_REPORT.md.')
 (BASE/'VALIDATION.json').write_text(json.dumps(validation,indent=2));(BASE/'SELECTED_RUN.json').write_text(json.dumps(dict(run='aligned_replica',reason='Final visual/timing alignment to the provided clip; development reconstruction, not an outcome-blind benchmark.',diagnostics=['aligned_brake_only','aligned_late_right'],replay='replay_smoke'),indent=2))
 files=[]
 for folder in ['video_replica_1034','configs/video_replica_1034','reports/video_replica_1034']:
  for p in (ROOT/folder).rglob('*'):
   if not p.is_file() or '__pycache__' in str(p) or '/runtime/' in str(p):continue
   if '/runs/' in str(p) and p.suffix=='.mp4':continue
   if p.suffix=='.log':continue
   files.append(p)
 for name in ['research_selection/__init__.py','research_selection/engine/__init__.py','research_selection/engine/geometry.py']:files.append(ROOT/name)
 manifest={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))};out=ROOT/'artifacts/video_replica_1034';out.mkdir(parents=True,exist_ok=True);zpath=out/'carla_motorway_escape_replica.zip'
 with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(set(files)):z.write(p,str(p.relative_to(ROOT)))
  z.writestr('FILE_HASHES.json',json.dumps(manifest,indent=2));z.writestr('START_HERE.txt','Open reports/video_replica_1034/index.html for videos, or reports/video_replica_1034/videos/source_vs_carla.mp4 for the synchronized comparison. Read reports/video_replica_1034/RECONSTRUCTION_REPORT.md and video_replica_1034/README.md for limits and replay. CARLA runtime/virtual environments are external dependencies, not included. Raw camera MP4s and engine logs remain in the workspace; delivered annotated videos, all run requests/results/traces, source, configs, and source-excerpt footage are included.\n')
 with tempfile.TemporaryDirectory(prefix='carla_replica_zip_') as td:
  with zipfile.ZipFile(zpath) as z:z.extractall(td)
  assert all(sha(Path(td)/p)==h for p,h in manifest.items())
 assert zpath.stat().st_size<512_000_000
 receipt=dict(archive=str(zpath),bytes=zpath.stat().st_size,sha256=sha(zpath),included_files=len(manifest),clean_extraction_hash_check_passed=True)
 (out/'verification.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
