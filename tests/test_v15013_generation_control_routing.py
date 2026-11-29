"""v150.13: signed compact-generation controls must not crash the trainer.

This reproduces the Colab failure after owner-attested Genesis import:
`SIGNED HELLO OK` then `PatchError: unsupported elastic control`.
"""
import asyncio

import pytest

from patchlib.elasticnet import ElasticNode, encode_control
from patchlib.roomid import auto_identity
from tests.test_snapshot_request_delivery import FakeChannel


async def _authenticated(tmp_path):
    local, local_signer, local_public, _ = auto_identity(tmp_path / 'local.pem')
    remote, remote_signer, remote_public, _ = auto_identity(tmp_path / 'remote.pem')
    node = ElasticNode('ws://localhost/ws', 'r' * 32,
                       origin=local, remote=remote,
                       genesis='a' * 64, public_key=local_public,
                       signer=local_signer, enable_generation=True)
    channel = FakeChannel()
    node._attach_channel(channel)
    channel.handlers['open']()
    channel.handlers['message'](encode_control({
        'type': 'hello', 'peer': remote, 'genesis': 'a'*64,
        'counter': 1, 'pub': remote_public, 'generation_v1': True,
    }, remote_signer))
    assert node.hello_received and node.remote_supports_generation
    assert node.controls.get_nowait()['type'] == 'hello'
    return node, channel, remote, remote_signer


def test_compact_have_and_request_bypass_elastic_fifo(tmp_path):
    async def scenario():
        node, channel, peer, sign = await _authenticated(tmp_path)
        for counter, kind in enumerate((
            'generation-compact-have',
            'generation-compact-snapshot-request',
        ), start=2):
            fields = {'epoch': 2, 'manifest': 'f' * 64}
            channel.handlers['message'](encode_control({
                'type': kind, 'peer': peer, 'genesis': 'a' * 64,
                'counter': counter, **fields,
            }, sign))
            assert channel.readyState == 'open'
            assert node.generation_controls.get_nowait() == (kind, fields)
            assert node.controls.empty(), 'generation control leaked to trainer FIFO'
            assert not node.protocol_failure.is_set()
        channel.close()
        await asyncio.sleep(0)
    asyncio.run(scenario())


def test_bad_compact_control_is_rejected_before_generation_queue(tmp_path):
    async def scenario():
        node, channel, peer, sign = await _authenticated(tmp_path)
        channel.handlers['message'](encode_control({
            'type': 'generation-compact-have', 'peer': peer,
            'genesis': 'a' * 64, 'counter': 2,
            'epoch': 0, 'manifest': 'b' * 64,
        }, sign))
        assert channel.readyState == 'closed'
        assert node.protocol_failure.is_set()
        assert 'invalid compact checkpoint control' in str(node.last_error)
        assert node.generation_controls.empty()
        assert node.controls.empty()
        await asyncio.sleep(0)
    asyncio.run(scenario())


def test_unrecognized_signed_type_closes_peer_not_trainer_queue(tmp_path):
    async def scenario():
        node, channel, peer, sign = await _authenticated(tmp_path)
        channel.handlers['message'](encode_control({
            'type': 'some-unrecognized-control', 'peer': peer,
            'genesis': 'a' * 64, 'counter': 2,
        }, sign))
        assert channel.readyState == 'closed'
        assert node.protocol_failure.is_set()
        assert 'unsupported elastic control type: some-unrecognized-control' in str(node.last_error)
        assert node.controls.empty()
        await asyncio.sleep(0)
    asyncio.run(scenario())
