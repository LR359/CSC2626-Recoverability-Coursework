"""Public-history recovery scores, then separately checked categorical targets.

Observed-query scoring is not an imagined-successor prediction. This module
does not select a checkpoint, calibrate an acceptance threshold, choose the
common mandatory rule, or release a production teacher/student dataset.
"""
import gzip
import json
import math
import numpy as np
import torch
from .common import sha
from .course_public_history_v1 import digest
from .course_history_tensor_v1 import encode
from .course_tensor_encoder_v1 import batch, policy_vector, POLICY_DIM
from .checked_teacher_interface_v1 import Candidate, WorldCheck, checked_teacher

PUBLIC_KEYS={'id','family','base_group','split','query_kind','history','candidates'}
HEADS={'margin_mean','margin_log_std','support_logits'}


def validate_public(query):
    assert set(query)==PUBLIC_KEYS, 'Teacher inference accepts public fields only'
    assert query['family'] in ('motorway','pedestrian')
    assert query['split'] in ('train','development'), 'Confirmation requires its separate release'
    assert query['query_kind'] in ('initial','successor')
    candidates=query['candidates'];assert candidates
    names=[c['name'] for c in candidates];keys=[c['program_key'] for c in candidates]
    assert len(names)==len(set(names)) and len(keys)==len(set(keys))
    for c in candidates:
        assert set(c)=={'name','program_key','program'}
        assert digest(c['program'])==c['program_key']


@torch.no_grad()
def score_batch(model, queries, normalizer):
    """Only public capsules and policy descriptors reach encode/recovery.

    Padding is never emitted as a scored candidate. Scores remain bound to names
    and executable hashes regardless of candidate input order.
    """
    assert queries and len({q['id'] for q in queries})==len(queries)
    assert len({q['family'] for q in queries})==1
    assert not model.training and not any(p.grad is not None for p in model.parameters())
    arrays=[];width=max(len(q['candidates']) for q in queries)
    descriptors=np.zeros((len(queries),width,POLICY_DIM),np.float32)
    for i,q in enumerate(queries):
        validate_public(q);h=q['history'];assert sha(h['path'])==h['sha256']
        with gzip.open(h['path'],'rt') as stream:cap=json.load(stream)
        assert digest(cap)==h['public_history_sha256']
        assert cap['family']==q['family'] and cap['query_s']==h['query_s']
        assert len(cap['records'])==h['ticks']
        arrays.append(encode(cap))
        for j,c in enumerate(q['candidates']):
            descriptors[i,j]=policy_vector(c['program'],q['query_kind']=='successor')
    device=next(model.parameters()).device
    history=batch(arrays,normalizer,device)
    policies=torch.as_tensor(descriptors,device=device)
    features=model.encode(history,sample=False)['features']
    predictions=model.recovery(features,policies)
    assert set(predictions)==HEADS
    assert all(v.shape==(len(queries),width) and bool(torch.isfinite(v).all()) for v in predictions.values())
    values={k:v.float().cpu().tolist() for k,v in predictions.items()}
    records=[]
    for i,q in enumerate(queries):
        records.append(dict(id=q['id'],history_key=q['history']['public_history_sha256'],
            program_keys={c['name']:c['program_key'] for c in q['candidates']},
            mode='observed_'+q['query_kind'],
            predictions={c['name']:{k:values[k][i][j] for k in sorted(HEADS)}
                         for j,c in enumerate(q['candidates'])}))
    assert not any(p.grad is not None for p in model.parameters())
    return records


def bind_predictions(public, records):
    queries={q['id']:q for q in public};scores={r['id']:r for r in records}
    assert len(queries)==len(public) and len(scores)==len(records)
    assert scores.keys()==queries.keys(), 'Incomplete score coverage'
    for name,q in queries.items():
        validate_public(q);r=scores[name]
        assert set(r)=={'id','history_key','program_keys','mode','predictions'}
        assert r['history_key']==q['history']['public_history_sha256']
        assert r['mode']=='observed_'+q['query_kind']
        assert r['program_keys']=={c['name']:c['program_key'] for c in q['candidates']}
        assert r['predictions'].keys()==r['program_keys'].keys()
        for value in r['predictions'].values():
            assert set(value)==HEADS
            assert all(type(v) in (int,float) and math.isfinite(v) for v in value.values())
    return scores


def make_targets(public, records, reference_sets, mandatory, *, ranking_head):
    """Rank saved predictions before the reference callback is used.

    The model is intentionally not an argument. The caller must first persist and
    hash the complete prediction file. Targets here stay unreleased until the
    experiment's model/rule/data release is separately verified.
    """
    assert ranking_head in ('margin_mean','support_logits')
    scores=bind_predictions(public,records)
    assert scores.keys()==reference_sets.keys()==mandatory.keys()
    targets={}
    for q in public:
        name=q['id'];r=scores[name];bank=reference_sets[name]
        assert set(bank)=={'worlds','references'}
        worlds=bank['worlds'];assert worlds==sorted(set(worlds)) and worlds
        references={}
        for item in bank['references']:
            ref=WorldCheck(**item['reference']);key=(item['name'],ref.world)
            assert key not in references and item['name'] in r['program_keys']
            assert ref.history_key==r['history_key'] and ref.program_key==r['program_keys'][item['name']]
            references[key]=ref
        assert set(references)=={(n,w) for n in r['program_keys'] for w in worlds}
        candidates=[Candidate(n,r['program_keys'][n],r['predictions'][n][ranking_head]) for n in sorted(r['program_keys'])]
        targets[name]=checked_teacher(candidates,lambda n,w:references[n,w],
            history_key=r['history_key'],worlds=worlds,mandatory=mandatory[name],budget=3)
    return targets
