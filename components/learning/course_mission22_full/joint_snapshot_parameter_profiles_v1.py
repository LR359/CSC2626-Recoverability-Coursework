"""Engineering-only joint snapshot binding for the qualified compact transport.

A completed tuning schedule is not a final teacher release. This adapter refuses
that use; inference numerics and bounded worker transport remain unchanged.
"""
import concurrent.futures
import copy
import multiprocessing
from pathlib import Path
import torch
from .common import sha
from .course_core_preflight import read
from .course_anchored_world_v1 import CourseAnchoredWorld
from .causal_parameter_profiles_v2 import CausalParameterProfiles
from .compact_parameter_profiles_v1 import CompactParallelProfiles
from . import parallel_parameter_profiles_v1 as base


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_joint_snapshot(config, saved):
    require(config.get('purpose') == 'engineering_tuning_only', 'Final teacher use is not released')
    require(config.get('training_release') is False, 'Training target release is forbidden')
    path = Path(config['model_registration']); reg = read(path)
    folder = Path(reg['output']); checkpoint = Path(config['checkpoint'])
    schedule_path = Path(reg['schedule_path'])
    required = [path, checkpoint, checkpoint.with_suffix('.json'), folder/'COMPLETE.json',
                schedule_path, Path(config['normalizer_path']), Path(config['query']['history']['path'])]
    require(set(map(str, required)) <= set(config['sources']), 'Incomplete joint input binding')
    for p, digest in config['sources'].items():
        require(sha(p) == digest, 'Changed joint input: '+str(p))
    reg_hash = sha(path); norm_hash = sha(config['normalizer_path'])
    require(reg['phase'] == 'joint' and reg['campaign_kind'] == 'tune', 'Only completed joint tuning snapshots qualified')
    require(reg['confirmation_locked'] is True and reg['scientific_fit_credit'] == 0, 'Changed tuning scope')
    require(reg['family'] == config['query']['family'], 'Checkpoint/query family mismatch')
    require((reg['architecture'], reg['width'], reg['latent'], reg['precision']) ==
            ('CourseAnchoredWorld', config['width'], config['latent'], 'highest'), 'Architecture or precision mismatch')
    require(reg['normalizer_sha256'] == saved['normalizer_sha256'] == norm_hash, 'Normalizer mismatch')
    require(saved['registration_sha256'] == reg_hash, 'Checkpoint registration mismatch')
    require(saved['checkpoint_kind'] == 'EVALUATION_MODEL_ONLY', 'Immutable evaluation snapshot required')
    require(sha(schedule_path) == reg['schedule_sha256'], 'Schedule mismatch')
    schedule = read(schedule_path); receipt = read(checkpoint.with_suffix('.json'))
    complete = read(folder/'COMPLETE.json'); final_pass = schedule['physical_passes']
    require(schedule['heldout_accessed'] is False, 'Heldout schedule forbidden')
    require((schedule['family'], schedule['seed']) == (reg['family'], reg['seed']), 'Schedule identity mismatch')
    require(final_pass in reg['retain_passes'] and checkpoint == folder/f'pass_{final_pass:03d}.pt', 'Final retained tuning snapshot required')
    require(receipt['path'] == str(checkpoint) and receipt['sha256'] == sha(checkpoint), 'Snapshot sidecar mismatch')
    require(receipt['registration_sha256'] == reg_hash and receipt['completed_pass'] == final_pass, 'Snapshot pass binding mismatch')
    require(complete['status'] == 'TRAINING_SCHEDULE_COMPLETE' and complete['phase'] == 'joint', 'Incomplete joint schedule')
    require(complete['registration_sha256'] == reg_hash and complete['normalizer_sha256'] == norm_hash, 'Completion binding mismatch')
    require(complete['heldout_accessed'] is False and complete['scientific_fit_credit'] == 0, 'Completion scope mismatch')
    count = reg['required_updates']
    require(count > 0 and count == len(schedule['updates']) == saved['cursor'] == receipt['accepted_updates'] ==
            complete['accepted_updates'] == complete['required_updates'], 'Incomplete or inconsistent update count')
    require([u['update_index'] for u in schedule['updates']] == list(range(count)), 'Noncontiguous update schedule')
    require(complete['physical_draws'] == sum(len(u['physical_tags']) for u in schedule['updates']) and
            complete['causal_link_draws'] == sum(len(u['link_indices']) for u in schedule['updates']), 'Draw accounting mismatch')
    require(bool(saved['model']) and all(torch.isfinite(v).all().item() for v in saved['model'].values()), 'Nonfinite model')
    return dict(purpose=config['purpose'], family=reg['family'], arm=reg['arm'], seed=reg['seed'],
                completed_pass=final_pass, accepted_updates=count, checkpoint_sha256=sha(checkpoint),
                registration_sha256=reg_hash, normalizer_sha256=norm_hash,
                final_teacher_released=False, training_release=False, scientific_fit_credit=0)


def initialize(config):
    torch.set_num_threads(config['cpu_threads']); torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision('highest'); torch.cuda.set_device(config['device'])
    torch.cuda.set_per_process_memory_fraction(config['memory_limit_gib']*2**30/
                                               torch.cuda.get_device_properties(config['device']).total_memory)
    saved = torch.load(config['checkpoint'], map_location='cpu', weights_only=False)
    validate_joint_snapshot(config, saved)
    normalizer = read(config['normalizer_path'])
    model = CourseAnchoredWorld(normalizer, width=config['width'], latent=config['latent']).cuda().eval()
    model.load_state_dict(saved['model']); del saved
    base._ADAPTER = CausalParameterProfiles(model, config['query'], config['box'],
                                          config['successor_candidates'], normalizer, config['steps'])


class JointSnapshotCompactProfiles(CompactParallelProfiles):
    def __init__(self, config, workers=4):
        require(type(workers) is int and 1 <= workers <= 4, 'One to four qualified workers required')
        require((config['device'], config['cpu_threads'], config['memory_limit_gib']) == (0, 2, 1.),
                'Only qualified device/thread/memory settings supported')
        saved = torch.load(config['checkpoint'], map_location='cpu', weights_only=False)
        self.binding = validate_joint_snapshot(config, saved); del saved
        self.config = copy.deepcopy(config); self.workers = workers; self.closed = False; self.last_workers = []
        self.pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'), initializer=initialize, initargs=(self.config,))
