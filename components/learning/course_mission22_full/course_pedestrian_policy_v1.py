"""Causal parameterized continuations sharing the qualified pedestrian prefix.

The only online inputs are the original delivered tracks, ego measurements,
public red-light flag and time. No actor mode/release schedule is read here.
"""
import copy
from course_pedestrian_belief.control import GateResponse


class PedestrianResponse:
    def __init__(self,candidate,cruise,gate_s,settings):
        self.p=copy.deepcopy(settings['mission22_policy'])
        allowed={'id','mode','brake_mps2','delay_s','speed_fraction','observe_s'}
        assert set(self.p)==allowed
        assert self.p['mode'] in ['nominal','immediate','conditioned','caution','observe']
        assert 0.<self.p['brake_mps2']<=7. and 0.<=self.p['delay_s']<=2.
        assert 0.<self.p['speed_fraction']<=1. and self.p['observe_s']>=0.
        prefix={k:v for k,v in settings.items() if k!='mission22_policy'}
        self.base=GateResponse('nominal',cruise,gate_s,prefix)
        self.cruise=float(cruise);self.response_time=None;self.active=False;self.clear_since=None

    def step(self,t,ego,tracks,red_light=False):
        out=self.base.step(t,ego,tracks,red_light)
        query=out['query_time_s'];conflict=out['conflict_observed'];p=self.p
        ready=query is not None and t-query>=p['delay_s']-1.e-8
        if ready:
            mode=p['mode']
            if mode in ['immediate','observe'] and self.response_time is None:
                self.response_time=float(t);self.active=True
            if mode in ['conditioned','caution'] and conflict and self.response_time is None:
                self.response_time=float(t);self.active=True
            if mode=='observe':
                if conflict:
                    self.active=True;self.clear_since=None
                elif self.clear_since is None:
                    self.clear_since=float(t)
                if self.clear_since is not None and t-self.clear_since>=p['observe_s']-1.e-8:
                    self.active=False
            if mode=='caution' and not self.active:
                target=self.cruise*p['speed_fraction']
                out['ax']=min(out['ax'],max(-7.,min(2.,1.5*(target-ego['speed_mps']))))
            if self.active:
                out['ax']=min(out['ax'],max(-p['brake_mps2'],-1.5*ego['speed_mps']))
        out['response_request_time_s']=self.response_time
        out['mission22_response_active']=self.active
        return out


def descriptor(name,mode,brake=7.,delay=0.,fraction=.6,observe=.6):
    return dict(id=name,mode=mode,brake_mps2=brake,delay_s=delay,speed_fraction=fraction,observe_s=observe)


def libraries():
    common=[descriptor('nominal','nominal'),descriptor('immediate','immediate'),descriptor('conditioned','conditioned'),
        descriptor('stop45','immediate',4.5),descriptor('caution60','caution'),descriptor('observe06','observe')]
    train=[descriptor('stop55','immediate',5.5),descriptor('conditioned50','conditioned',5.),
        descriptor('caution75','caution',fraction=.75),descriptor('observe12','observe',observe=1.2),
        descriptor('stop_d02','immediate',delay=.2),descriptor('conditioned_d02','conditioned',delay=.2)]
    held=[descriptor('stop62','immediate',6.2),descriptor('conditioned62','conditioned',6.2),
        descriptor('caution67','caution',fraction=.67),descriptor('observe09','observe',observe=.9),
        descriptor('stop_d035','immediate',delay=.35),descriptor('conditioned_d035','conditioned',delay=.35)]
    return dict(common=common,training=train,held_parameter=held)
