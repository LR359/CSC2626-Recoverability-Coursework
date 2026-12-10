"""Batch vehicle setters before ticks; preserve native walker RPC semantics."""
from course_successor_learning.synchronized import Actor as OriginalActor, World as OriginalWorld, Client as OriginalClient

class Actor(OriginalActor):
    def apply_control(self,value):
        if self.raw.type_id.startswith('walker.'):
            return self.raw.apply_control(value)
        self._queue('ApplyVehicleControl',value)

class World(OriginalWorld):
    def try_spawn_actor(self,*args,**kwargs):
        actor=self.raw.try_spawn_actor(*args,**kwargs)
        return Actor(actor,self.owner) if actor is not None else None

class Client(OriginalClient):
    def get_world(self):return World(self.raw.get_world(),self)
    def load_world(self,*args,**kwargs):
        assert not self.pending,'Cannot reload with pending physical commands'
        return World(self.raw.load_world(*args,**kwargs),self)
