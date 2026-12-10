"""V2 binds legacy warm checkpoints through their immutable registrations."""
import concurrent.futures
import copy
import multiprocessing
import torch
from .common import sha
from .course_core_preflight import read
from .course_anchored_world_v1 import CourseAnchoredWorld
from .causal_parameter_profiles_v2 import CausalParameterProfiles
from . import parallel_parameter_profiles_v1 as base


def validate_checkpoint(config,saved):
    path=config['model_registration'];reg=read(path)
    if saved['registration_sha256']!=sha(path):raise ValueError('Checkpoint registration mismatch')
    if reg['normalizer_sha256']!=sha(config['normalizer_path']):raise ValueError('Checkpoint normalizer mismatch')
    if reg['phase']!='physical' or saved['cursor']!=reg['required_updates']:raise ValueError('Incomplete physical warm checkpoint')
    if (reg['architecture'],reg['width'],reg['latent'])!=('CourseAnchoredWorld',config['width'],config['latent']):
        raise ValueError('Checkpoint architecture mismatch')
    if 'normalizer_sha256' in saved and saved['normalizer_sha256']!=reg['normalizer_sha256']:
        raise ValueError('Conflicting embedded normalizer')


def initialize(config):
    for path,expected in config['sources'].items():
        if sha(path)!=expected:raise ValueError('Changed parallel inference source: '+path)
    torch.set_num_threads(config['cpu_threads']);torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision('highest');torch.cuda.set_device(config['device'])
    torch.cuda.set_per_process_memory_fraction(config['memory_limit_gib']*2**30/torch.cuda.get_device_properties(config['device']).total_memory)
    normalizer=read(config['normalizer_path']);saved=torch.load(config['checkpoint'],map_location='cpu',weights_only=False)
    validate_checkpoint(config,saved)
    model=CourseAnchoredWorld(normalizer,width=config['width'],latent=config['latent']).to('cuda').eval()
    model.load_state_dict(saved['model']);del saved
    base._ADAPTER=CausalParameterProfiles(model,config['query'],config['box'],config['successor_candidates'],normalizer,config['steps'])


class ParallelParameterProfiles(base.ParallelParameterProfiles):
    def __init__(self,config,workers=4):
        if type(workers) is not int or not 1<=workers<=4:raise ValueError('One to four registered workers required')
        if config['device']!=0 or config['cpu_threads']!=2 or config['memory_limit_gib']!=1.:
            raise ValueError('Only qualified device/thread/memory settings supported')
        required=[config['checkpoint'],config['model_registration'],config['normalizer_path'],config['query']['history']['path']]
        if not set(required)<=set(config['sources']):raise ValueError('Incomplete input/checkpoint source binding')
        self.config=copy.deepcopy(config);self.workers=workers;self.closed=False;self.last_workers=[]
        for path,h in config['sources'].items():
            if sha(path)!=h:raise ValueError('Changed inference source: '+path)
        self.pool=concurrent.futures.ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(self.config,))
