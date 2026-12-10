"""Audit and index every v3 sequence without averaging worlds or fitting statistics.

Immutable per-source-shard NPY files permit memory mapping. Windows are indices,
not duplicated trajectory arrays. Splits remain UNASSIGNED until the full causal
state/provenance equivalence graph is qualified. This is not a training release.
"""
import collections
import gzip
import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np

from .common import ROOT, DATA, REPORT, BULK, dump, sha

FIELDS = ('t', 'ego', 'actors_free', 'actor_free_visible', 'actor_free_new',
          'action', 'valid', 'policy_obs', 'policy_obs_valid')


def actor_memory(t, visible, new):
    """Causal track-generation and last-seen age, without source actor names."""
    visible = np.asarray(visible, bool)
    new = np.asarray(new, bool)
    generation = np.cumsum(new, axis=0, dtype=np.int32)
    last = np.full(visible.shape[1], np.nan)
    age = np.zeros(visible.shape, np.float32)
    known = np.zeros(visible.shape, np.uint8)
    for i, tick in enumerate(t):
        last[new[i]] = np.nan
        last[visible[i]] = tick
        known[i] = np.isfinite(last)
        age[i] = np.where(known[i], tick-last, 0)
    return generation, age, known


def audit_sequence(seq, run):
    problems = []
    t = seq['t']
    n = len(t)
    expected = {'ego': (n,5), 'actors_free': (n,16,7), 'actor_free_visible': (n,16),
                'actor_free_new': (n,16), 'action': (n,4), 'valid': (n,),
                'policy_obs_valid': seq['policy_obs'].shape}
    if n != run['n_steps']:
        problems.append('metadata_length')
    if any(seq[k].shape != shape for k, shape in expected.items()):
        problems.append('array_shape')
        return problems
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        problems.append('timestamps')
    for k in ['ego','action']:
        if not np.isfinite(seq[k]).all():
            problems.append(k+'_nonfinite')
    for k in ['valid','actor_free_visible','actor_free_new','policy_obs_valid']:
        if not np.isin(seq[k], [0,1]).all():
            problems.append(k+'_nonbinary')
    vis = seq['actor_free_visible'].astype(bool)
    if not np.isfinite(seq['actors_free'][vis]).all():
        problems.append('visible_actor_nonfinite')
    if not np.isfinite(seq['policy_obs'][seq['policy_obs_valid'].astype(bool)]).all():
        problems.append('valid_policy_obs_nonfinite')
    if np.any(seq['actor_free_new'] > seq['actor_free_visible']):
        problems.append('new_invisible_actor')
    if np.any(seq['actors_free'][vis][:,5:] <= 0):
        problems.append('visible_actor_nonpositive_size')
    if np.any(np.abs(seq['action'][:,2]) > 1.00001) or np.any(seq['action'][:,[0,1,3]] < -1e-5) or np.any(seq['action'][:,[0,1,3]] > 1.00001):
        problems.append('control_range')
    return problems


def anchor_indices(t, spacing=.5):
    """Fixed clock anchors with a preceding observation and at least one next tick."""
    if len(t) < 3:
        return np.empty(0, np.int64)
    q = np.arange(float(t[0])+spacing, float(t[-1])-1e-6, spacing)
    ix = np.unique(np.searchsorted(t, q-1e-5))
    return ix[(ix > 0) & (ix < len(t)-1)]


def main():
    dest = BULK/'sequences_v1'
    dest.mkdir(parents=True, exist_ok=True)
    runs = [json.loads(l) for l in gzip.open(DATA/'runs.jsonl.gz','rt')]
    by_shard = collections.defaultdict(list)
    for r in runs:
        if r.get('has_sequence'):
            by_shard[r['sequence_file']].append(r)
    receipts=[]
    for ordinal,(name,rr) in enumerate(sorted(by_shard.items())):
        if shutil.disk_usage('/mnt/recoverability').free < shutil.disk_usage('/mnt/recoverability').total*.20 + 2*1024**3:
            raise RuntimeError('Storage reserve reached; preserving all completed shards')
        folder=dest/Path(name).stem
        source_sha=sha(DATA/name)
        source_code_sha=sha(Path(__file__))
        receipt_path=folder/'RECEIPT.json'
        if receipt_path.exists():
            rc=json.loads(receipt_path.read_text())
            if rc['source_sha256']!=source_sha or rc['source_code_sha256']!=source_code_sha:
                raise RuntimeError('Existing indexed source/code differs; use a new output version')
            if any(sha(folder/f)!=h for f,h in rc['output_sha256'].items()):
                raise RuntimeError('Indexed shard checksum mismatch')
            receipts.append(rc)
            continue
        folder.mkdir(exist_ok=True)
        chunks=collections.defaultdict(list); meta=[]; windows=[]; offset=0
        with np.load(DATA/name,allow_pickle=False) as z:
            for r in sorted(rr,key=lambda r:r['run_id']):
                seq={k:z[r['sequence_key']+'/'+k] for k in FIELDS}
                issues=audit_sequence(seq,r)
                generation,age,known=actor_memory(seq['t'],seq['actor_free_visible'],seq['actor_free_new'])
                seq.update(track_generation=generation,last_seen_age_s=age,track_seen=known)
                n=len(seq['t'])
                for k,v in seq.items():
                    chunks[k].append(v)
                anchors=anchor_indices(seq['t']) if not issues else np.empty(0,np.int64)
                # Event-anchor acquisition is a separate TRAIN-only index after splits.
                for ix in anchors:
                    windows.append((len(meta),int(ix),float(seq['t'][ix]),float(seq['t'][-1]-seq['t'][ix])))
                meta.append({'run_id':r['run_id'],'source':r['source'],'case':r['case'],
                    'engine':r['engine'],'history_id':r['history_id'],
                    'source_history_id':r.get('source_history_id'), 'upstream_split':r['split'],
                    'assigned_split':'UNASSIGNED','start':offset,'length':n,
                    'decision_step':r['decision_step'],'raw_run_dir':r['provenance']['run_dir'],
                    'policy_family':r['policy_family'],'sequence_issues':issues,
                    'eligible_for_sequence_learning':not issues,'fixed_clock_anchors':len(anchors)})
                offset+=n
        for k,vs in chunks.items():
            np.save(folder/(k+'.npy'),np.concatenate(vs,axis=0),allow_pickle=False)
        np.save(folder/'windows.npy',np.asarray(windows,dtype=[('run','i4'),('tick','i4'),('time','f8'),('future_s','f8')]),allow_pickle=False)
        dump(folder/'runs.json',meta)
        files=sorted(p for p in folder.iterdir() if p.suffix in ['.npy','.json'] and p.name!='RECEIPT.json')
        rc={'source_file':name,'source_sha256':source_sha,'source_code_sha256':source_code_sha,
            'output_sha256':{p.name:sha(p) for p in files},'runs':len(meta),'ticks':offset,
            'windows':len(windows),'bytes':sum(p.stat().st_size for p in files),
            'issues':dict(collections.Counter(i for m in meta for i in m['sequence_issues']))}
        dump(receipt_path,rc);receipts.append(rc)
        print(json.dumps({'shard':ordinal+1,'of':len(by_shard),'runs':len(meta),'ticks':offset,'issues':rc['issues']}),flush=True)
    # Complete metadata ledger also retains invalid, superseded and metadata-only runs.
    db=sqlite3.connect(BULK/'inventory_v1.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, source TEXT, case_id TEXT, has_sequence INTEGER, validity TEXT, metadata TEXT)')
    db.executemany('INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?)',[(r['run_id'],r['source'],r['case'],int(r.get('has_sequence',False)),r.get('validity'),json.dumps(r)) for r in runs])
    db.execute('CREATE TABLE IF NOT EXISTS profiles (history_id TEXT PRIMARY KEY, source TEXT, case_id TEXT, metadata TEXT)')
    ps=[json.loads(l) for l in open(DATA/'profiles.jsonl')]
    db.executemany('INSERT OR REPLACE INTO profiles VALUES (?,?,?,?)',[(p['history_id'],p['source'],p['case'],json.dumps(p)) for p in ps])
    db.commit();db.close()
    summary={'status':'INDEXED_SPLITS_AND_CAUSAL_ENRICHMENT_PENDING','metadata_runs':len(runs),'metadata_profiles':len(ps),
             'sequence_runs':sum(x['runs'] for x in receipts),'ticks':sum(x['ticks'] for x in receipts),
             'windows':sum(x['windows'] for x in receipts),'bytes':sum(x['bytes'] for x in receipts),
             'issues':dict(sum((collections.Counter(x['issues']) for x in receipts),collections.Counter())),
             'bulk_root':str(BULK),'all_shards':receipts,'source_metadata_sha256':{n:sha(DATA/n) for n in ['runs.jsonl.gz','profiles.jsonl','feature_spec.json','manifest.json']},
             'training_release':False,'normalization_fitted':False,'world_futures_averaged':False}
    dump(REPORT/'SEQUENCE_INDEX.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['all_shards','source_metadata_sha256']},indent=2))


if __name__=='__main__':
    main()
