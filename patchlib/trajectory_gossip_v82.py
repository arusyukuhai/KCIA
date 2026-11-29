"""KCIA v82: signed, content-addressed behavior checkpoint + verified PPO IS.

KCP82 pages are independently authenticated, journaled, and requested through
existing bounded trajectory frontier/need gossip. KTR82 references their exact
checkpoint digest. A missing checkpoint NEVER produces an applied receipt.
"""
from __future__ import annotations
import asyncio
import hashlib
import io
import json
import math
import struct
from .core import PatchError, PEER_ID, _canonical_json
from .trajectory_gossip_v80 import (TrajectoryGossip, validate_rollout,
    MAX_WIRE, MAX_HEAD, _id)
from .behavior_checkpoint_v82 import (PAGE_BYTES, MAX_CHECKPOINT_PAGES,
    MAX_CHECKPOINT_BYTES, digest as checkpoint_digest, replay_logps)

TR_MAGIC=b'KTR82\0'
CP_MAGIC=b'KCP82\0'
TR_DOMAIN=b'KCIA-V82-CHECKPOINTED-TRAJECTORY\0'
CP_DOMAIN=b'KCIA-V82-CHECKPOINT-PAGE\0'


def _seal(head,payload,signer,magic,domain):
    signed=domain+_canonical_json(head)
    head=dict(head)
    head['signature']=signer(len(signed),hashlib.sha256(signed).hexdigest())
    encoded=_canonical_json(head)
    frame=magic+struct.pack('!I',len(encoded))+encoded+payload
    if len(encoded)>MAX_HEAD or len(frame)>MAX_WIRE:
        raise PatchError('checkpointed trajectory frame exceeds wire limit')
    return frame


def _open(wire,magic,domain,genesis,epochs,trusted):
    if not isinstance(wire,bytes) or not wire.startswith(magic) or not len(magic)+4<len(wire)<=MAX_WIRE:
        raise PatchError('invalid v82 trajectory/checkpoint frame')
    hsize=struct.unpack('!I',wire[len(magic):len(magic)+4])[0]
    if not 0<hsize<=MAX_HEAD or len(wire)<=len(magic)+4+hsize:
        raise PatchError('invalid v82 event header size')
    try:head=json.loads(wire[len(magic)+4:len(magic)+4+hsize])
    except (UnicodeDecodeError,TypeError,ValueError) as exc:raise PatchError('invalid v82 signed header') from exc
    if not isinstance(head,dict):raise PatchError('invalid v82 header fields')
    origin=head.get('origin');seq=head.get('seq');epoch=head.get('actor_epoch')
    if (not isinstance(origin,str) or not PEER_ID.fullmatch(origin) or
        type(seq) is not int or not 1<=seq<2**63 or
        head.get('genesis')!=genesis or not _id(epoch) or epoch not in epochs):
        raise PatchError('v82 origin or certified Actor epoch mismatch')
    payload=wire[len(magic)+4+hsize:]
    if (type(head.get('size')) is not int or head['size']!=len(payload) or
        not _id(head.get('sha256')) or hashlib.sha256(payload).hexdigest()!=head['sha256']):
        raise PatchError('v82 payload commitment mismatch')
    if 'pub' in head:
        from .roomid import identity_from_public_b64
        verify=identity_from_public_b64(head['pub'],origin)
    else:verify=(trusted or {}).get(origin)
    if verify is None:raise PatchError('unauthenticated v82 event origin')
    sig=head.get('signature')
    signed=domain+_canonical_json({k:v for k,v in head.items() if k!='signature'})
    verify({'size':len(signed),'sha256':hashlib.sha256(signed).hexdigest(),'sig':sig})
    return head,payload


def _head(origin,seq,genesis,epoch,payload,pub):
    if not isinstance(origin,str) or not PEER_ID.fullmatch(origin) or type(seq) is not int or not 1<=seq<2**63 or not _id(genesis) or not _id(epoch):
        raise PatchError('invalid v82 signed event identity')
    h={'origin':origin,'seq':seq,'genesis':genesis,'actor_epoch':epoch,
       'size':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}
    if pub is not None:
        from .roomid import identity_from_public_b64
        identity_from_public_b64(pub,origin)
        h['pub']=pub
    return h


def page_wire(origin,seq,genesis,epoch,blob,index,signer,*,pub=None):
    return _page_wire(origin,seq,genesis,epoch,blob,index,signer,
                      checkpoint_digest(blob),pub=pub)


def _page_wire(origin,seq,genesis,epoch,blob,index,signer,committed_digest,*,pub=None):
    # Only local(), after hashing the immutable bytes once, uses this helper.
    if not isinstance(blob,bytes) or not blob or len(blob)>MAX_CHECKPOINT_BYTES:
        raise PatchError('invalid v82 behavior checkpoint')
    total=(len(blob)+PAGE_BYTES-1)//PAGE_BYTES
    if total>MAX_CHECKPOINT_PAGES or type(index) is not int or not 0<=index<total:
        raise PatchError('v82 checkpoint page index overflow')
    payload=blob[index*PAGE_BYTES:(index+1)*PAGE_BYTES]
    head=_head(origin,seq,genesis,epoch,payload,pub)
    head.update(checkpoint=committed_digest,index=index,total=total,checkpoint_size=len(blob))
    return _seal(head,payload,signer,CP_MAGIC,CP_DOMAIN)


def parse_page(wire,genesis,epochs,trusted=None):
    h,p=_open(wire,CP_MAGIC,CP_DOMAIN,genesis,epochs,trusted)
    if (set(h)-{'origin','seq','genesis','actor_epoch','size','sha256','pub','signature',
               'checkpoint','index','total','checkpoint_size'} or
        not {'checkpoint','index','total','checkpoint_size','signature'}<=set(h) or
        not _id(h['checkpoint']) or type(h['index']) is not int or
        type(h['total']) is not int or type(h['checkpoint_size']) is not int or
        not 1<=h['total']<=MAX_CHECKPOINT_PAGES or
        not 0<=h['index']<h['total'] or not 0<h['checkpoint_size']<=MAX_CHECKPOINT_BYTES or
        (h['checkpoint_size']+PAGE_BYTES-1)//PAGE_BYTES!=h['total'] or
        len(p)!=min(PAGE_BYTES,h['checkpoint_size']-h['index']*PAGE_BYTES)):
        raise PatchError('invalid v82 checkpoint page commitment')
    return h,p


def rollout_wire(origin,seq,genesis,epoch,rollout,checkpoint,signer,*,pub=None,actor_tip=None):
    validate_rollout(rollout,max_length=4096)
    if not _id(checkpoint):raise PatchError('missing behavior Actor checkpoint hash')
    payload=_canonical_json(rollout)
    head=_head(origin,seq,genesis,epoch,payload,pub)
    head['checkpoint']=checkpoint
    if actor_tip is not None:
        if (not isinstance(actor_tip,list) or len(actor_tip)!=2 or type(actor_tip[0]) is not int or
            actor_tip[0]<0 or not (actor_tip[1] is None or
            (isinstance(actor_tip[1],list) and len(actor_tip[1])==3 and
             isinstance(actor_tip[1][0],str) and PEER_ID.fullmatch(actor_tip[1][0]) and
             type(actor_tip[1][1]) is int and actor_tip[1][1]>0 and _id(actor_tip[1][2])))):
            raise PatchError('invalid v82 Actor journal cursor')
        head['actor_tip']=actor_tip
    return _seal(head,payload,signer,TR_MAGIC,TR_DOMAIN)


def parse_rollout(wire,genesis,epochs,trusted=None,*,reward_mode,max_length):
    h,p=_open(wire,TR_MAGIC,TR_DOMAIN,genesis,epochs,trusted)
    if (set(h)-{'origin','seq','genesis','actor_epoch','size','sha256','pub','signature','checkpoint','actor_tip'} or
        'signature' not in h or not _id(h.get('checkpoint'))):
        raise PatchError('missing v82 authenticated behavior checkpoint commitment')
    if 'actor_tip' in h:
        tip=h['actor_tip']
        if not (isinstance(tip,list) and len(tip)==2 and type(tip[0]) is int and tip[0]>=0 and
                (tip[1] is None or (isinstance(tip[1],list) and len(tip[1])==3 and
                isinstance(tip[1][0],str) and PEER_ID.fullmatch(tip[1][0]) and
                type(tip[1][1]) is int and tip[1][1]>0 and _id(tip[1][2])))):
            raise PatchError('invalid v82 signed journal cursor')
    try:d=json.loads(p)
    except (ValueError,UnicodeDecodeError,TypeError) as exc:raise PatchError('malformed v82 trajectory') from exc
    validate_rollout(d,max_length=max_length,reward_mode=reward_mode)
    return h,d


class LohaVerifiedTrajectoryGossip(TrajectoryGossip):
    """Fail-closed receiver of KCP82 pages and KTR82 trajectories.

    Deduplicates signed pages; stores only page indices (not duplicate blobs).
    Rebuilds an incomplete index from the durable event journal on restart.
    """
    def __init__(self,*args,**kwargs):
        self.base_resolver=kwargs.pop('base_resolver',None)
        kwargs['_lane_tag']='v82'
        super().__init__(*args,**kwargs)
        self._pending_cursor=None
        try:
            self.journal.db.execute('''CREATE TABLE IF NOT EXISTS v82_pages
                (origin TEXT NOT NULL, checkpoint TEXT NOT NULL, idx INTEGER NOT NULL,
                 total INTEGER NOT NULL, checkpoint_size INTEGER NOT NULL,
                 actor_epoch TEXT NOT NULL, seq INTEGER NOT NULL,
                 PRIMARY KEY(origin,checkpoint,idx))''')
            self.journal.db.execute('''CREATE TABLE IF NOT EXISTS v82_rollouts
                (origin TEXT NOT NULL, seq INTEGER NOT NULL, checkpoint TEXT NOT NULL,
                 actor_epoch TEXT NOT NULL, PRIMARY KEY(origin,seq))''')
            self.journal.db.execute('CREATE INDEX IF NOT EXISTS v82_pages_event ON v82_pages(origin,seq)')
            self.journal.db.commit()
            self._reindex()
        except BaseException:
            self.journal.close()
            raise

    def _reindex(self):
        # Rebuild orphaned index rows after a crash between EventJournal's
        # fsynced append and v82 index commit (no cross-file transaction).
        # Keyset pagination bounds startup memory and avoids repeatedly
        # scanning the already-repaired prefix. The page event index makes
        # the anti-join a lookup instead of a scan of each checkpoint.
        query = """SELECT e.origin,e.seq FROM events e
            WHERE NOT EXISTS (SELECT 1 FROM v82_rollouts r WHERE r.origin=e.origin AND r.seq=e.seq)
              AND NOT EXISTS (SELECT 1 FROM v82_pages p WHERE p.origin=e.origin AND p.seq=e.seq)"""
        cursor=None
        while True:
            suffix=' ORDER BY e.origin,e.seq LIMIT 256'
            rows=(self.journal.db.execute(query+suffix).fetchall() if cursor is None else
                  self.journal.db.execute(query+' AND (e.origin,e.seq)>(?,?)'+suffix,cursor).fetchall())
            if not rows:break
            for origin,seq in rows:
                wire=self.journal.get(origin,seq)
                if wire is None:raise PatchError('missing immutable v82 event archive')
                self._index(wire,origin,seq)
            cursor=rows[-1]

    def _index(self,wire,origin,seq):
        h=self._verified_header(wire)
        self._index_header(wire.startswith(CP_MAGIC),h,origin,seq)

    def _index_header(self,is_page,h,origin,seq):
        if is_page:
            if (h['origin'],h['seq'])!=(origin,seq):raise PatchError('invalid v82 stored page identity')
            prior=self.journal.db.execute('SELECT seq FROM v82_pages WHERE origin=? AND checkpoint=? AND idx=?',
                (origin,h['checkpoint'],h['index'])).fetchone()
            if prior is not None and prior[0]!=seq:
                raise PatchError('conflicting behavior checkpoint page index')
            with self.journal.db:
                self.journal.db.execute('''INSERT OR IGNORE INTO v82_pages
                    (origin,checkpoint,idx,total,checkpoint_size,actor_epoch,seq)
                    VALUES(?,?,?,?,?,?,?)''',
                    (origin,h['checkpoint'],h['index'],h['total'],h['checkpoint_size'],h['actor_epoch'],seq))
        else:
            if (h['origin'],h['seq'])!=(origin,seq):raise PatchError('invalid v82 stored rollout identity')
            with self.journal.db:
                self.journal.db.execute('INSERT OR IGNORE INTO v82_rollouts(origin,seq,checkpoint,actor_epoch) VALUES(?,?,?,?)',
                                      (origin,seq,h['checkpoint'],h['actor_epoch']))

    def local(self,rollout,*,checkpoint=None,actor_tip=None,fanout_pages=None):
        validate_rollout(rollout,max_length=self.max_length,reward_mode=self.reward_mode)
        if fanout_pages is not None and (type(fanout_pages) is not int or fanout_pages<0):
            raise ValueError('invalid speculative page limit')
        d=checkpoint_digest(checkpoint)
        total=(len(checkpoint)+PAGE_BYTES-1)//PAGE_BYTES
        frames=[]
        existing=self.journal.db.execute('''SELECT idx,actor_epoch,total,checkpoint_size FROM v82_pages
            WHERE origin=? AND checkpoint=?''',(self.self_id,d)).fetchall()
        if any(e[1]!=self.actor_epoch or e[2]!=total or e[3]!=len(checkpoint) for e in existing):
            raise PatchError('v82 checkpoint was already committed under a different Actor epoch')
        have={e[0] for e in existing}
        # Content addressing avoids re-shipping unchanged policies and also
        # resumes a partially journaled checkpoint after a local crash.
        for i in range(total):
            if i in have:continue
            seq=self.journal.next_seq(self.self_id)
            wire=_page_wire(self.self_id,seq,self.genesis,self.actor_epoch,checkpoint,i,self.signer,d,pub=self.pub)
            if not self.journal.append(self.self_id,seq,wire):raise PatchError('duplicate local v82 checkpoint page')
            self._index(wire,self.self_id,seq)
            if fanout_pages is None or len(frames)<fanout_pages:
                frames.append(wire)
        seq=self.journal.next_seq(self.self_id)
        wire=rollout_wire(self.self_id,seq,self.genesis,self.actor_epoch,rollout,d,self.signer,pub=self.pub,actor_tip=actor_tip)
        if not self.journal.append(self.self_id,seq,wire):raise PatchError('duplicate local v82 trajectory')
        self._index(wire,self.self_id,seq)
        self.persist((self.self_id,seq))
        frames.append(wire)
        return frames

    async def local_responsive(self,rollout,*,checkpoint,actor_tip=None,
                               fanout_pages=None,model_worker):
        """Keep the caller's async model fences through durable publication.

        Build and verify bounded batches of up to eight pages; only speculative
        pages survive the append. SQLite indexes stay on the owner thread. The model worker
        must acquire adapter.lock and must not access the journal connection.
        """
        from .mps_runtime_v91 import await_worker_boundary
        async def commit():
            if fanout_pages is not None and (type(fanout_pages) is not int or fanout_pages<0):
                raise ValueError('invalid speculative page limit')
            def prepare():
                validate_rollout(rollout,max_length=self.max_length,reward_mode=self.reward_mode)
                return checkpoint_digest(checkpoint)
            d=await asyncio.to_thread(prepare)
            total=(len(checkpoint)+PAGE_BYTES-1)//PAGE_BYTES
            existing=self.journal.db.execute('SELECT idx,actor_epoch,total,checkpoint_size FROM v82_pages WHERE origin=? AND checkpoint=?',(self.self_id,d)).fetchall()
            if any(e[1]!=self.actor_epoch or e[2]!=total or e[3]!=len(checkpoint) for e in existing):
                raise PatchError('v82 checkpoint was already committed under a different Actor epoch')
            have={e[0] for e in existing}
            frames=[]
            async def append_frame(build,seq,is_page):
                def prepare_frame():
                    wire=build()
                    return wire,self._verified_header(wire)
                wire,h=await asyncio.to_thread(prepare_frame)
                if not await self.journal.append_async(self.self_id,seq,wire):
                    raise PatchError('duplicate local v82 event')
                self._index_header(is_page,h,self.self_id,seq)
                return wire
            # The caller's publication fence serializes allocation of local
            # sequence numbers. Build at most eight pages (the journal's
            # batch limit), verify each before the durable batch append, then
            # publish indices on the owner thread. Crash gaps are reindexed.
            missing=[i for i in range(total) if i not in have]
            for offset in range(0,len(missing),8):
                indices=missing[offset:offset+8]
                start=self.journal.next_seq(self.self_id)
                def prepare_pages():
                    prepared=[]
                    for seq,i in enumerate(indices,start):
                        wire=_page_wire(self.self_id,seq,self.genesis,self.actor_epoch,
                                        checkpoint,i,self.signer,d,pub=self.pub)
                        prepared.append((seq,wire,self._verified_header(wire)))
                    return prepared
                prepared=await asyncio.to_thread(prepare_pages)
                flags=await self.journal.append_many_async(
                    [(self.self_id,seq,wire) for seq,wire,_ in prepared])
                if not all(flags):raise PatchError('duplicate local v82 checkpoint page')
                for seq,wire,h in prepared:
                    self._index_header(True,h,self.self_id,seq)
                    if fanout_pages is None or len(frames)<fanout_pages:frames.append(wire)
                del prepared,wire,h
            seq=self.journal.next_seq(self.self_id)
            wire=await append_frame(lambda: rollout_wire(self.self_id,seq,self.genesis,self.actor_epoch,rollout,d,self.signer,pub=self.pub,actor_tip=actor_tip),seq,False)
            self._persist_state(await model_worker(self._snapshot),(self.self_id,seq))
            frames.append(wire)
            return frames
        return await await_worker_boundary(asyncio.create_task(commit()))

    async def persist_responsive(self,model_worker):
        from .mps_runtime_v91 import await_worker_boundary
        async def commit():
            self._persist_state(await model_worker(self._snapshot))
        await await_worker_boundary(asyncio.create_task(commit()))

    def _verified_header(self,wire):
        if wire.startswith(CP_MAGIC):
            h,_=parse_page(wire,self.genesis,self.allowed_epochs,self.trusted)
        elif wire.startswith(TR_MAGIC):
            h,_=parse_rollout(wire,self.genesis,self.allowed_epochs,self.trusted,
                               reward_mode=self.reward_mode,max_length=self.max_length)
        else:raise PatchError('v82 room rejects legacy or unsigned trajectories')
        return h

    def _check_ingest(self,is_page,h):
        origin,seq=h['origin'],h['seq']
        # Do not poison the immutable event archive with a second signed
        # page for the same checkpoint offset at a different journal seq.
        if is_page:
            commitment=self.journal.db.execute('''SELECT total,checkpoint_size,actor_epoch FROM v82_pages
                WHERE origin=? AND checkpoint=? LIMIT 1''',(origin,h['checkpoint'])).fetchone()
            if commitment is not None and tuple(commitment)!=(h['total'],h['checkpoint_size'],h['actor_epoch']):
                raise PatchError('conflicting behavior checkpoint commitment')
            old=self.journal.db.execute('SELECT seq FROM v82_pages WHERE origin=? AND checkpoint=? AND idx=?',
                (origin,h['checkpoint'],h['index'])).fetchone()
            if old is not None and old[0]!=seq:
                raise PatchError('conflicting behavior checkpoint page index')
        return self.journal.has(origin,seq)

    def ingest(self,wire):
        h=self._verified_header(wire)
        is_page=wire.startswith(CP_MAGIC)
        origin,seq=h['origin'],h['seq']
        prior=self._check_ingest(is_page,h)
        if prior:
            if prior[0]!=hashlib.sha256(wire).hexdigest():raise PatchError('v82 event equivocation')
            self._index_header(is_page,h,origin,seq)
            return False
        if not self.journal.append(origin,seq,wire):raise PatchError('v82 event index race')
        self._index_header(is_page,h,origin,seq)
        return True

    async def ingest_responsive(self,wire):
        """Caller owns the auxiliary async fences until this transaction ends.

        Decode and verify immutable bytes off-loop, then commit using the
        EventJournal's existing thread-owned connection. Index on the owner
        thread; cancellation cannot release the fences between append/index.
        """
        from .mps_runtime_v91 import await_worker_boundary
        async def commit():
            def verify():
                return self._verified_header(wire),hashlib.sha256(wire).hexdigest()
            h,digest=await asyncio.to_thread(verify)
            is_page=wire.startswith(CP_MAGIC)
            origin,seq=h['origin'],h['seq']
            prior=self._check_ingest(is_page,h)
            if prior:
                if prior[0]!=digest:raise PatchError('v82 event equivocation')
                self._index_header(is_page,h,origin,seq)
                return False
            if not await self.journal.append_async(origin,seq,wire):
                raise PatchError('v82 event index race')
            self._index_header(is_page,h,origin,seq)
            return True
        return await await_worker_boundary(asyncio.create_task(commit()))

    def pending(self,limit=4):
        rows=self.journal.db.execute('''SELECT r.origin,r.seq FROM v82_rollouts r
            LEFT JOIN trajectory_applied a ON a.origin=r.origin AND a.seq=r.seq
            WHERE a.origin IS NULL ORDER BY r.origin,r.seq LIMIT ?''',(limit,)).fetchall()
        return [(o,s,self.journal.get(o,s)) for o,s in rows]

    def _checkpoint(self,origin,checkpoint,epoch):
        rows=self.journal.db.execute('''SELECT idx,total,checkpoint_size,actor_epoch,seq
            FROM v82_pages WHERE origin=? AND checkpoint=? ORDER BY idx''',(origin,checkpoint)).fetchall()
        if not rows:return None
        total=rows[0][1];size=rows[0][2]
        if not 1<=total<=MAX_CHECKPOINT_PAGES or not 0<size<=MAX_CHECKPOINT_BYTES or len(rows)>total:
            raise PatchError('invalid v82 checkpoint index bounds')
        if len(rows)<total:return None
        with io.BytesIO() as out:
            for i,(idx,n,sz,ep,seq) in enumerate(rows):
                if idx!=i or n!=total or sz!=size or ep!=epoch:
                    raise PatchError('v82 checkpoint index/epoch equivocation')
                wire=self.journal.get(origin,seq)
                if wire is None:raise PatchError('v82 missing archived checkpoint page')
                h,p=parse_page(wire,self.genesis,self.allowed_epochs,self.trusted)
                if (h['checkpoint'],h['index'],h['origin'],h['seq'],h['actor_epoch'],h['total'],h['checkpoint_size'])!=(checkpoint,i,origin,seq,epoch,total,size):
                    raise PatchError('v82 checkpoint page archive changed')
                out.write(p)
                del p,wire
            blob=out.getvalue()
        if len(blob)!=size or hashlib.sha256(blob).hexdigest()!=checkpoint:
            raise PatchError('v82 behavior checkpoint digest mismatch')
        return blob

    def _pending_keys(self,limit):
        # Rotate across incomplete checkpoints rather than repeatedly selecting
        # the same first four rows. Do not load payloads until actually needed.
        base='''SELECT r.origin,r.seq FROM v82_rollouts r
            LEFT JOIN trajectory_applied a ON a.origin=r.origin AND a.seq=r.seq
            WHERE a.origin IS NULL'''
        order=' ORDER BY r.origin,r.seq LIMIT ?'
        cursor=self._pending_cursor
        if cursor is not None:
            rows=self.journal.db.execute(base+' AND (r.origin,r.seq)>(?,?)'+order,(*cursor,limit)).fetchall()
            if rows:return rows
        return self.journal.db.execute(base+order,(limit,)).fetchall()

    def apply_pending(self,model,device,limit=1):
        if limit<=0:return 0
        applied=0
        for origin,seq in self._pending_keys(max(4,limit)):
            if applied>=limit:break
            self._pending_cursor=(origin,seq)
            wire=self.journal.get(origin,seq)
            if wire is None:raise PatchError('v82 missing durable trajectory')
            head,data=parse_rollout(wire,self.genesis,self.allowed_epochs,self.trusted,
                                    reward_mode=self.reward_mode,max_length=self.max_length)
            blob=self._checkpoint(origin,head['checkpoint'],head['actor_epoch'])
            if blob is None:continue  # future anti-entropy completes it; NEVER ACK
            before=self._snapshot()
            try:
                checked_logps=replay_logps(model,blob,data,self.mixer.args,device,base_resolver=self.base_resolver)
                # Use the independently RECOMPUTED mu, not the signed claim.
                # The 2e-3 cross-backend comparison tolerance must never
                # enter the IS estimator as a systematic log-ratio error.
                verified=dict(data,behavior_logp=checked_logps)
                self.mixer.train_imported_rollout(model,device,verified)
                self.persist((origin,seq))
            except BaseException:
                with self.journal.db:
                    self.journal.db.execute('''INSERT OR REPLACE INTO trajectory_state
                        (id,tensors,digest,critic_steps) VALUES(1,?,?,?)''',before)
                self._restore()
                raise
            applied+=1
        return applied

    async def apply_pending_responsive(self,model,device,*,model_worker,limit=1):
        """Replay with loop-owned SQLite and model-worker-owned tensor changes.

        The caller holds both auxiliary fences for the whole transaction.
        Keep the rollback/receipt boundary intact even on repeated cancellation.
        """
        from .mps_runtime_v91 import await_worker_boundary
        async def commit():
            if limit<=0:return 0
            applied=0
            for origin,seq in self._pending_keys(max(4,limit)):
                if applied>=limit:break
                self._pending_cursor=(origin,seq)
                wire=await self.journal.get_async(origin,seq)
                if wire is None:raise PatchError('v82 missing durable trajectory')
                head,data=await asyncio.to_thread(parse_rollout,wire,self.genesis,self.allowed_epochs,self.trusted,
                                    reward_mode=self.reward_mode,max_length=self.max_length)
                del wire
                blob=await self._checkpoint_responsive(origin,head['checkpoint'],head['actor_epoch'])
                if blob is None:continue
                before=await model_worker(self._snapshot)
                def train():
                    checked=replay_logps(model,blob,data,self.mixer.args,device,base_resolver=self.base_resolver)
                    self.mixer.train_imported_rollout(model,device,dict(data,behavior_logp=checked))
                    return self._snapshot()
                try:
                    state=await model_worker(train)
                    self._persist_state(state,(origin,seq))
                except BaseException:
                    # Preserve the old rollback semantics, including an exact
                    # pre-step snapshot rather than an older persisted state.
                    try:
                        self._persist_state(before)
                    finally:
                        try:
                            await model_worker(lambda: self._restore_state(before))
                        except BaseException:
                            from .mutation_guard import mark_optimizer_failed
                            mark_optimizer_failed(self.mixer.critic_optim)
                            raise
                    raise
                applied+=1
            return applied
        return await await_worker_boundary(asyncio.create_task(commit()))

    async def _checkpoint_responsive(self,origin,checkpoint,epoch):
        rows=self.journal.db.execute('SELECT idx,total,checkpoint_size,actor_epoch,seq FROM v82_pages WHERE origin=? AND checkpoint=? ORDER BY idx',(origin,checkpoint)).fetchall()
        if not rows:return None
        total,size=rows[0][1:3]
        if not 1<=total<=MAX_CHECKPOINT_PAGES or not 0<size<=MAX_CHECKPOINT_BYTES or len(rows)>total:
            raise PatchError('invalid v82 checkpoint index bounds')
        if len(rows)<total:return None
        with io.BytesIO() as out:
            for i,(idx,n,sz,ep,seq) in enumerate(rows):
                if idx!=i or n!=total or sz!=size or ep!=epoch:
                    raise PatchError('v82 checkpoint index/epoch equivocation')
                wire=await self.journal.get_async(origin,seq)
                if wire is None:raise PatchError('v82 missing archived checkpoint page')
                def verify_page():
                    h,p=parse_page(wire,self.genesis,self.allowed_epochs,self.trusted)
                    if (h['checkpoint'],h['index'],h['origin'],h['seq'],h['actor_epoch'],h['total'],h['checkpoint_size'])!=(checkpoint,i,origin,seq,epoch,total,size):
                        raise PatchError('v82 checkpoint page archive changed')
                    out.write(p)
                await asyncio.to_thread(verify_page)
                del wire
            def finish():
                blob=out.getvalue()
                if len(blob)!=size or hashlib.sha256(blob).hexdigest()!=checkpoint:
                    raise PatchError('v82 behavior checkpoint digest mismatch')
                return blob
            return await asyncio.to_thread(finish)
