"""Passive native-controller recording and independent continuous replay."""
import copy
import gzip
import json

from base_scenes.native_control import NativeTracker
from research_selection.engine.geometry import Route


def memory(tracker):
    return dict(cmd=copy.deepcopy(tracker.cmd),filtered_ax=tracker.filtered_ax,
                integral=tracker.integral,budget=tracker.budget)


class RecordedTracker(NativeTracker):
    instances=[]

    def __init__(self,actor,dt=.02):
        super().__init__(actor,dt)
        self.recording=[];self.actor_id=actor.id
        self.constants=dict(vehicle_type=self.vehicle_type,dt=self.dt,max_angle=self.max_angle,
                            curve=copy.deepcopy(self.curve),npc_actuator_v2=getattr(self,'npc_actuator_v2',False))
        self.instances.append(self)

    def step(self,e,route,target_d,ax,ay=None):
        before=memory(self)
        control,info=super().step(e,route,target_d,ax,ay)
        self.recording.append(dict(before=before,request=dict(ax=ax,target_d=target_d,ay=ay),
                                   control=copy.deepcopy(control),info=copy.deepcopy(info),after=memory(self)))
        return control,info


def save_and_replay(path):
    spec=json.loads((path/'scenario.json').read_text());result=json.loads((path/'result.json').read_text())
    ego_id=result['actor_ids']['ego']
    instance=[t for t in RecordedTracker.instances if t.actor_id==ego_id][-1]
    with gzip.open(str(path/'trace.jsonl.gz'),'rt') as stream:rows=[json.loads(line) for line in stream]
    scored=instance.recording[-len(rows):]
    assert len(rows)==len(scored)==1400 and len(instance.recording)==1415
    archive=dict(constants=instance.constants,actor_id=ego_id,warmup_records=15,records=instance.recording)
    with gzip.open(str(path/'controller_state.json.gz'),'wt') as stream:json.dump(archive,stream,allow_nan=False)
    tracker=NativeTracker.__new__(NativeTracker)
    for k,v in instance.constants.items():setattr(tracker,k,copy.deepcopy(v))
    for k,v in scored[0]['before'].items():setattr(tracker,k,copy.deepcopy(v))
    tracker.info={};route=Route(spec['routes']['ego'])
    for i,(row,record) in enumerate(zip(rows,scored)):
        assert memory(tracker)==record['before'],('memory_before',i)
        request=row['public_policy'];raw=record['request']
        assert raw==dict(ax=request['ax'],target_d=request['target_d'],ay=None)
        controls,info=tracker.step(row['actors']['ego'],route,raw['target_d'],raw['ax'])
        assert controls==record['control']==row['commands']['ego']['applied'],('control',i)
        assert info==record['info']==row['commands']['ego']['request'],('info',i)
        assert memory(tracker)==record['after'],('memory_after',i)
    return dict(status='PASS_EXACT_CONTINUOUS_NATIVE_CONTROLLER_REPLAY',frames=len(rows),
        full_initial_memory_retained=True,calibration_retained=True,request_output_memory_exact=True,
        scope='Recorded measured ego feedback; no learned-feedback execution claim.')
