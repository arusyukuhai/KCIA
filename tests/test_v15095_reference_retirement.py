"""Static audit regression cases; no model training required."""
import gc
import weakref
import pytest
from patchlib.error_diagnostics import detached_error
from patchlib.core import PatchError
from patchlib.elastic_control_v110 import HandshakeError
from patchlib.mixed_learning_v65 import MixedObjectiveTrainer


class Resource:
    def __init__(self, fail=False):
        self.closed = False
        self.fail = fail

    def close(self):
        self.closed = True
        if self.fail:
            raise RuntimeError('close failed')


def _nested():
    payload = Resource()
    ref = weakref.ref(payload)
    try:
        try:
            raise ValueError(payload)
        except ValueError as cause:
            raise HandshakeError('bad handshake') from cause
    except HandshakeError as exc:
        result = detached_error(exc)
    return result, ref


def test_diagnostic_does_not_retain_chained_frames():
    result, ref = _nested()
    gc.collect()
    assert ref() is None
    assert isinstance(result, HandshakeError)
    assert str(result) == 'bad handshake'
    assert result.__traceback__ is result.__cause__ is result.__context__ is None


@pytest.mark.parametrize('cls',[PatchError, ConnectionError, TimeoutError, OSError])
def test_diagnostic_routing_categories(cls):
    assert type(detached_error(cls('failure'))) is cls


@pytest.mark.parametrize('save_fails,close_fails', [(False,False),(True,False),(False,True)])
def test_closed_mixer_releases_resources(save_fails,close_fails):
    trainer = MixedObjectiveTrainer.__new__(MixedObjectiveTrainer)
    trainer._closed=False
    trainer.critic,trainer.critic_optim=Resource(),Resource()
    trainer.tok,trainer.cached,trainer._sft_pending=Resource(),Resource(),Resource()
    reward,sft,ppo=Resource(close_fails),Resource(),Resource()
    trainer.reward_scorer,trainer.sft,trainer.ppo=reward,sft,ppo
    trainer.counts={'ppo': 3}
    def save():
        assert trainer.critic is not None
        if save_fails: raise OSError('disk full')
    trainer.save_critic=save
    if save_fails or close_fails:
        with pytest.raises((OSError,RuntimeError)):
            trainer.close()
    else:
        trainer.close()
    assert reward.closed and sft.closed and ppo.closed
    assert all(getattr(trainer,k) is None for k in ('critic','critic_optim','tok','cached','_sft_pending','reward_scorer','sft','ppo'))
    assert trainer.counts == {'ppo':3}
    trainer.close()
