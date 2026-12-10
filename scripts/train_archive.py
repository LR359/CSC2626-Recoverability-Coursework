#!/usr/bin/env python3
"""Portable invocation of the accepted corrected archive train_fit implementation.
External asset hashes are mandatory; no implicit research-path fallback.
"""
from pathlib import Path
import argparse,json,sys,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'components/learning'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--arm',choices=['G','T','L','C'],default='T');p.add_argument('--seed',type=int,choices=[11,23,47,71,101],default=11);p.add_argument('--campaign',action='store_true');p.add_argument('--check-inputs',action='store_true');p.add_argument('--passes',type=int,choices=[30,100],default=30)
 a=p.parse_args();root=a.data_root.resolve();out=a.output.resolve();manifest=ROOT/'configs/archive_external_assets.json'
 for rel,record in json.loads(manifest.read_text()).items():
  path=root/rel
  if not path.is_file():p.error(f'Missing frozen asset {rel}; supply the corrected cache/schedules described in docs/DATA.md')
  if path.stat().st_size!=record['bytes'] or digest(path)!=record['sha256']:p.error(f'Frozen asset hash mismatch: {rel}')
 if out.exists() or out==root or root in out.parents or out in root.parents:p.error('Training output must be fresh and outside frozen input tree')
 regpath=ROOT/'results/coursework/replay/DIRECT_ARCHIVE_REGISTRATION_V1.json';reg=json.loads(regpath.read_text())
 if json.loads(a.config.read_text())!=reg['config']:p.error('Config differs from accepted registered scientific configuration')
 if a.passes==100:p.error('Start all 20 paired fits at 30 passes, then use the retained extension_required rule on their curves. Extension must be a shared campaign decision, not a per-fit option.')
 if a.check_inputs:print(json.dumps(dict(status='PASS',mode='input verification only',files=len(json.loads(manifest.read_text())))));return
 import torch
 if not torch.cuda.is_available():p.error('Full registered training requires CUDA with BF16; use train --study synthetic for CPU validation')
 from course_mission22_full.lineage_repair_reader_v1 import RepairedProfileCache
 from course_mission22_full import lineage_direct_study_v1 as study
 cache=object.__new__(RepairedProfileCache);folder=root/'lineage_repair_data_v1/profile_cache_v2/archive';cache.folder=folder;cache.study='archive';cache.device='cuda'
 read=lambda x:json.loads(x.read_text())
 cache.profiles=read(folder/'profiles.json');cache.rows=read(folder/'rows.json');cache.panel_names=read(folder/'panel_names.json');cache.allowed_runs=set(read(folder/'permitted_training_runs.json'))
 norm=read(root/'lineage_repair_data_v1/normalization_v1/archive.json');assert set(norm['training_runs'])==cache.allowed_runs
 cache.train=np.load(folder/'train.npy');cache.weights=np.load(folder/'sampling_weight.npy');assert np.all(cache.weights[~cache.train]==0)
 cache.arrays={f.stem:torch.tensor(np.load(f),device='cuda') for f in folder.glob('*.npy') if f.stem not in {'train','sampling_weight'}}
 lengths=cache.arrays['obs_time_valid'].long().sum(1);at=torch.arange(len(lengths),device='cuda');cache.last={k[4:]:v[at,lengths-1][:,None].contiguous() for k,v in cache.arrays.items() if k.startswith('obs_')}
 study.BULK=root;study.OUT=out;study.REG=regpath
 out.mkdir(parents=True);(out/'RELEASE_INVOCATION.json').write_text(json.dumps(dict(scope='fresh registered training, first 30 passes; not a completed paired campaign',arm=a.arm,seed=a.seed,registration_sha256=digest(regpath)),indent=2))
 torch.set_num_threads(4);torch.set_float32_matmul_precision('high');torch.backends.mha.set_fastpath_enabled(False)
 if a.campaign:
  curves={}
  for arm in reg['config']['arms']:
   for seed in reg['config']['seeds']:
    result=study.train_fit(cache,reg,arm,seed,30);curves[f'{arm}_{seed}']=result['curve']
  extend,details=study.extension_required(curves,reg['config']['arms'],reg['config']['seeds'])
  (out/'BUDGET_DECISION.json').write_text(json.dumps(dict(extend_all_to_100=extend,details=details,registration_sha256=digest(regpath),test_opened=False),indent=2))
  if extend:
   for arm in reg['config']['arms']:
    for seed in reg['config']['seeds']:study.train_fit(cache,reg,arm,seed,100)
  frozen={f'{arm}_{seed}':digest(out/'fits'/f'{arm}_{seed}'/'best.pt') for arm in reg['config']['arms'] for seed in reg['config']['seeds']}
  (out/'CHECKPOINT_FREEZE.json').write_text(json.dumps(dict(status='FROZEN_BEFORE_TEST',models=frozen,registration_sha256=digest(regpath)),indent=2))
  print(json.dumps(dict(training_complete=True,fits=len(frozen),passes=100 if extend else 30,held_evaluation_performed=False)))
 else:
  result=study.train_fit(cache,reg,a.arm,a.seed,30);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
