"""Explicit observation targets for the controlled-course physical decoder.

Only query history constructs model inputs. Reference track keys associate public
observations for loss calculation; their numeric values are never network inputs.
Every new track and footprint vertex is retained or raises an explicit capacity
error. Controller memory and pending queues are inputs, not learned replacements
for the native controller's deterministic state transition.
"""
import numpy as np
import torch

from .course_history_tensor_v1 import DENSE_NAMES, ACTOR_NAMES
from .course_tensor_encoder_v1 import batch, normalized

EGO_NAMES = DENSE_NAMES[3:36] + ('capture_age_s', 'delivery_age_s', 'red_light')
EGO_INDICES = [DENSE_NAMES.index(n) for n in EGO_NAMES]
VERTEX_CAPACITY = 16
NEW_TRACK_CAPACITY = 16
TRACK_QUERY_DIM = 2 * len(ACTOR_NAMES) + 3 * VERTEX_CAPACITY + 1


def canonical_body(arrays, index):
    begin, end = arrays['vertex_ptr'][index:index + 2]
    body = arrays['vertices'][begin:end]
    if len(body) > VERTEX_CAPACITY:
        raise ValueError('Observed footprint exceeds declared decoder capacity; no truncation')
    if len(body):
        # Source vertices are centered on the actor in the current public ego-
        # heading basis. Preserve that basis: actor yaw is not always observed.
        # Canonical angular order avoids actor-slot and polygon-start dependence.
        body = body[np.lexsort((np.linalg.norm(body, axis=-1), np.arctan2(body[:, 1], body[:, 0])))]
    return body


def query_inputs(queries, history_keys, normalizer, device='cpu'):
    counts = []
    for q, keys in zip(queries, history_keys):
        assert len(keys) == len(q['actors'])
        unique = sorted(set(map(int, keys)))
        assert unique == list(range(len(unique))), 'Reference association must be local first-appearance indices'
        counts.append(len(unique))
    k = max(1, max(counts)); b = len(queries)
    track = np.zeros((b, k, TRACK_QUERY_DIM), np.float32)
    known = np.zeros((b, k), bool)
    for row, (q, keys) in enumerate(zip(queries, history_keys)):
        actor_time = np.repeat(q['time_s'], np.diff(q['actor_ptr']))
        for identity in range(counts[row]):
            index = np.flatnonzero(keys == identity)[-1]
            body = canonical_body(q, index)
            geometry = np.zeros((VERTEX_CAPACITY, 2)); mask = np.zeros(VERTEX_CAPACITY)
            geometry[:len(body)] = body; mask[:len(body)] = 1.
            values = normalized(q['actors'][index], normalizer['blocks']['actors'], q['actor_known'][index])
            track[row, identity] = np.r_[values, q['actor_known'][index], geometry.ravel(), mask,
                                        q['time_s'][-1] - actor_time[index]]
            known[row, identity] = True
    return dict(history=batch(queries, normalizer, device),
                track_queries=torch.as_tensor(track, device=device),
                known_tracks=torch.as_tensor(known, device=device))


def pack_examples(examples, normalizer, device='cpu'):
    """Recorded-control system-identification batch, not policy-driven imagination."""
    queries = [e['query'] for e in examples]
    association = [e['supervision']['reference_association'] for e in examples]
    inputs = query_inputs(queries, [a['history_actor_keys'] for a in association], normalizer, device)
    b, k = inputs['known_tracks'].shape
    ticks = max(len(e['supervision']['observed_future']['time_s']) for e in examples)
    slots = k + NEW_TRACK_CAPACITY
    def zeros(shape, boolean=False): return np.zeros(shape, bool if boolean else np.float32)
    target = dict(ego=zeros((b, ticks, len(EGO_NAMES))), ego_known=zeros((b, ticks, len(EGO_NAMES)), True),
                  ego_body=zeros((b, ticks, VERTEX_CAPACITY, 2)), ego_body_present=zeros((b, ticks, VERTEX_CAPACITY), True),
                  ego_body_available=zeros((b,ticks),True),
                  actors=zeros((b, ticks, slots, len(ACTOR_NAMES))), actor_known=zeros((b, ticks, slots, len(ACTOR_NAMES)), True),
                  actor_present=zeros((b, ticks, slots), True),
                  body=zeros((b, ticks, slots, VERTEX_CAPACITY, 2)), body_present=zeros((b, ticks, slots, VERTEX_CAPACITY), True),
                  body_available=zeros((b,ticks,slots),True),
                  valid=zeros((b, ticks), True))
    controls=zeros((b, ticks, 3)); dt=zeros((b, ticks)); records=[]
    for row, (e, a) in enumerate(zip(examples, association)):
        s=e['supervision']; f=s['observed_future']; n=len(f['time_s'])
        known_count=int(inputs['known_tracks'][row].sum())
        assert known_count == a['known_track_count_at_query']
        new_keys=sorted(set(map(int, a['future_actor_keys'])) - set(map(int, a['history_actor_keys'])))
        if len(new_keys) > NEW_TRACK_CAPACITY:
            raise ValueError('Newly observed tracks exceed declared decoder capacity; no truncation')
        slots_for_new={identity:k+j for j,identity in enumerate(new_keys)}
        target['valid'][row,:n]=True
        controls[row,:n]=s['outgoing_recorded_controls']; dt[row,:n]=s['transition_dt_s']
        assert (dt[row,:n]>0).all()
        dense=normalized(f['dense'], normalizer['blocks']['dense'], f['dense_known'])
        target['ego'][row,:n]=dense[:,EGO_INDICES]; target['ego_known'][row,:n]=f['dense_known'][:,EGO_INDICES]
        # Binary channels use unnormalized labels and independent Bernoulli heads.
        target['ego'][row,:n,EGO_NAMES.index('red_light')]=f['dense'][:,DENSE_NAMES.index('red_light')]
        for tick in range(n):
            begin,end=f['ego_vertex_ptr'][tick:tick+2]; own=f['ego_vertices'][begin:end]
            if len(own)>VERTEX_CAPACITY: raise ValueError('Ego footprint exceeds declared decoder capacity')
            if len(own):own=own[np.lexsort((np.linalg.norm(own,axis=-1),np.arctan2(own[:,1],own[:,0])))]
            target['ego_body'][row,tick,:len(own)]=own;target['ego_body_present'][row,tick,:len(own)]=True
            target['ego_body_available'][row,tick]=bool(len(own))
            begin,end=f['actor_ptr'][tick:tick+2]
            keys=a['future_actor_keys'][begin:end]; assert len(set(map(int,keys)))==len(keys)
            for index,identity in zip(range(begin,end),keys):
                slot=int(identity) if identity<known_count else slots_for_new[int(identity)]
                target['actor_present'][row,tick,slot]=True
                target['actors'][row,tick,slot]=normalized(f['actors'][index],normalizer['blocks']['actors'],f['actor_known'][index])
                target['actors'][row,tick,slot,ACTOR_NAMES.index('in_delivered_packet')]=f['actors'][index,ACTOR_NAMES.index('in_delivered_packet')]
                target['actor_known'][row,tick,slot]=f['actor_known'][index]
                body=canonical_body(f,index)
                target['body'][row,tick,slot,:len(body)]=body;target['body_present'][row,tick,slot,:len(body)]=True
                target['body_available'][row,tick,slot]=bool(len(body))
        records.append(dict(history_ticks=len(e['query']['time_s']),future_ticks=n,known_tracks=known_count,
                            newly_observed_tracks=len(new_keys),actor_tokens=int(target['actor_present'][row].sum()),
                            actor_vertices=int(target['body_present'][row].sum()),ego_vertices=int(target['ego_body_present'][row].sum())))
        assert records[-1]['actor_tokens']==len(f['actors'])
        assert records[-1]['actor_vertices']==len(f['vertices']) and records[-1]['ego_vertices']==len(f['ego_vertices'])
    inputs.update(controls=torch.as_tensor(controls,device=device),dt=torch.as_tensor(dt,device=device),
                  transition_valid=torch.as_tensor(target['valid'],device=device))
    return inputs,{name:torch.as_tensor(value,device=device) for name,value in target.items()},records
