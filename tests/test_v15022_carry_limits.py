"""Regression: resource-aware signed patch budgets can exceed carry v53's 16 MiB default."""
import asyncio
import base64
import hashlib

import pytest

from patchlib.core import PatchError
from patchlib.epoch_carry_gossip_v53 import (
    AdjacentEpochCarryGossip, CHUNK, MAX_EVENT, MAX_WIRE_EVENT,
    validate_carry_control,
)
from test_epoch_carry_gossip_v53 import context


def test_resource_aware_limit_larger_than_16_mib(tmp_path):
    src, dst, archive, sender, recv = context(tmp_path)
    try:
        # The real startup passes args._effective_patch_bytes here.
        large_budget = 128 * 1024 * 1024
        a = AdjacentEpochCarryGossip(source_genesis=src.genesis,
            source_journal=src.journal,spool=tmp_path/'large-a',max_event=large_budget)
        b = AdjacentEpochCarryGossip(source_genesis=src.genesis,
            source_journal=src.journal,spool=tmp_path/'large-b',
            carry_archive=archive,max_event=large_budget)
        try:
            assert a.max_event == b.max_event == large_budget
            assert MAX_EVENT == 16 * 1024 * 1024  # legacy default remains available
        finally:
            a.close();b.close()
    finally:
        sender.close();recv.close();archive.close();src.journal.close();dst.journal.close()


def test_large_offer_and_chunk_bounds_are_validated_without_allocating_large_body():
    length = 20 * 1024 * 1024 + 1
    fields = dict(source='a'*64,origin='alice',seq=1,digest='b'*64)
    assert validate_carry_control('generation-carry-offer',
        {'source':fields['source'],'events':[['alice',1,fields['digest'],length]]})
    assert validate_carry_control('generation-carry-chunk', {
        **fields,'length':length,'index':0,'data':base64.b64encode(b'X'*CHUNK).decode()})
    # Length is 1 byte past an even chunk multiple; an invalid index or a
    # short nonterminal frame must still fail before opening a spool.
    with pytest.raises(PatchError,match='invalid carry frame length'):
        validate_carry_control('generation-carry-chunk', {
            **fields,'length':length,'index':(length-1)//CHUNK+1,
            'data':base64.b64encode(b'X').decode()})
    with pytest.raises(PatchError,match='short nonterminal carry frame'):
        validate_carry_control('generation-carry-chunk', {
            **fields,'length':length,'index':0,'data':base64.b64encode(b'X').decode()})
    with pytest.raises(PatchError,match='inventory descriptor'):
        validate_carry_control('generation-carry-offer',
            {'source':fields['source'],'events':[['alice',1,fields['digest'],MAX_WIRE_EVENT+1]]})


def test_receiver_enforces_its_own_admission_budget(tmp_path):
    src,dst,archive,sender,recv=context(tmp_path)
    try:
        large = 20 * 1024 * 1024
        # Valid large metadata is not a license to spool unlimited bodies.
        recv.receive('alice','generation-carry-offer', {
            'source':src.genesis,
            'events':[['alice',1,'b'*64,large]]})
        assert not recv._peers
        recv.receive('alice','generation-carry-chunk',{
            'source':src.genesis,'origin':'alice','seq':1,'digest':'b'*64,
            'length':large,'index':0,'data':base64.b64encode(b'X'*CHUNK).decode()})
        assert not recv._inbox
        assert not list((tmp_path/'receiver').glob('*.part'))
    finally:
        sender.close();recv.close();archive.close();src.journal.close();dst.journal.close()


@pytest.mark.asyncio
async def test_large_signed_body_relay_fully_roundtrips(tmp_path):
    src,dst,archive,sender,receiver=context(tmp_path)
    max_event=24 * 1024 * 1024
    sender.close();receiver.close()
    sender=AdjacentEpochCarryGossip(source_genesis=src.genesis,
        source_journal=src.journal,spool=tmp_path/'sender-large',max_event=max_event)
    receiver=AdjacentEpochCarryGossip(source_genesis=src.genesis,
        source_journal=src.journal,spool=tmp_path/'receiver-large',
        carry_archive=archive,max_event=max_event)
    try:
        wire=b'z' * (16 * 1024 * 1024 + 1)
        src.journal.append('alice',1,wire)
        class Link:
            hello_received = True
            remote_supports_generation = True
            bridge_only = True
            def __init__(self,other,peer):
                self.other,self.peer=other,peer
            def control(self,kind,**fields):
                self.other.receive(self.peer,kind,fields)
                return True
        left=Link(receiver,'old');right=Link(sender,'new')
        delivered=[]
        for iteration in range(1000):
            sender.tick([('new',left)],now=float(iteration+1))
            receiver.tick([('old',right)],now=float(iteration+1))
            await sender.flush_completed(lambda peer,data:False)
            await receiver.flush_completed(lambda peer,data:(delivered.append(data) or True))
            if delivered:break
            await asyncio.sleep(.001)
        assert delivered == [wire]
        assert receiver.events_received==1
        assert not list((tmp_path/'receiver-large').glob('*.part'))
        assert hashlib.sha256(delivered[0]).digest()==hashlib.sha256(wire).digest()
    finally:
        sender.close();receiver.close();archive.close();src.journal.close();dst.journal.close()


def test_oversize_need_never_schedules_full_body_read(tmp_path):
    src,dst,archive,sender,recv=context(tmp_path)
    try:
        payload=b'x'*(CHUNK+1)
        src.journal.append('alice',1,payload)
        # Deliberately set a sub-event admission budget to demonstrate that
        # a signed known digest cannot cause a forbidden read allocation.
        sender.close()
        sender=AdjacentEpochCarryGossip(source_genesis=src.genesis,
            source_journal=src.journal,spool=tmp_path/'limited',max_event=CHUNK)
        sender.receive('peer','generation-carry-need', {
            'source':src.genesis,'origin':'alice','seq':1,
            'digest':hashlib.sha256(payload).hexdigest()})
        assert not sender._send_requests
    finally:
        sender.close();recv.close();archive.close();src.journal.close();dst.journal.close()
