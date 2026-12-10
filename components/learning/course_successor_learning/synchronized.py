"""A versioned CARLA command barrier; the historical runner stays immutable.

Actor RPC setters are asynchronous. Queue physical setters and submit one checked
batch before each explicit world tick, including warmup and initialization. This
adds no simulation ticks and makes the logged control the command submitted for
that tick. Rendering/light commands do not affect this physical command queue.
"""
import importlib


class Actor:
    def __init__(self, raw, owner):
        self.raw = raw
        self.owner = owner

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def _queue(self, command, value):
        self.owner.pending.append(getattr(self.owner.commands, command)(self.raw.id, value))

    def apply_control(self, value):
        self._queue('ApplyVehicleControl', value)

    def set_transform(self, value):
        self._queue('ApplyTransform', value)

    def set_target_velocity(self, value):
        self._queue('ApplyTargetVelocity', value)

    def set_target_angular_velocity(self, value):
        self._queue('ApplyTargetAngularVelocity', value)

    def destroy(self):
        # Never execute a queued command against an actor after cleanup.
        self.owner.flush()
        return self.raw.destroy()


class World:
    def __init__(self, raw, owner):
        self.raw = raw
        self.owner = owner

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def try_spawn_actor(self, *args, **kwargs):
        actor = self.raw.try_spawn_actor(*args, **kwargs)
        return Actor(actor, self.owner) if actor is not None else None

    def spawn_actor(self, *args, **kwargs):
        kwargs = dict(kwargs)
        if isinstance(kwargs.get('attach_to'), Actor):
            kwargs['attach_to'] = kwargs['attach_to'].raw
        return self.raw.spawn_actor(*args, **kwargs)

    def tick(self, *args, **kwargs):
        self.owner.flush()
        return self.raw.tick(*args, **kwargs)


class Client:
    def __init__(self, raw, commands=None):
        self.raw = raw
        self.commands = commands or importlib.import_module('carla').command
        self.pending = []
        self.batch_count = 0
        self.command_count = 0

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def get_world(self):
        return World(self.raw.get_world(), self)

    def flush(self):
        if not self.pending:
            return
        commands, self.pending = self.pending, []
        results = self.raw.apply_batch_sync(commands, False)
        self.batch_count += 1
        self.command_count += len(commands)
        assert len(results) == len(commands), 'Incomplete CARLA command response'
        errors = [r.error for r in results if r.error]
        assert not errors, errors
