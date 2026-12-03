"""Elastic, additive asynchronous federated updates with durable anti-entropy.

NOT strict synchronized FedAvg. Each update carries its denominator, chosen by
its producer's recent verified peer liveness. Immutable genesis and append-only
signed event IDs allow disconnected replicas to eventually reconcile when they
receive the same set of events. Offline peers are NEVER part of a quorum.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from contextlib import ExitStack, closing
import asyncio
from .mps_runtime_v91 import model_task, await_worker_boundary
import json
import math
import os
import errno
import sqlite3
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .core import PEER_ID, FactorDelta, PatchError, UniversalAdapter, _canonical_json, decode_patch
from .livefed import HEX64, _delta_block
from .numerics import squared_l2
from .event_archive import append_frame, read_frame, recover_tail, payload_path

MAGIC = b'FPEL1\0'
MAX_ENVELOPE_HEADER = 4096
PROTOCOL = 'kcia-elastic-v1'


def pack_event(patch: bytes, origin: str, signer=None, *, public_key: str | None = None) -> bytes:
    digest = hashlib.sha256(patch).hexdigest()
    head = {'origin': origin, 'sha256': digest, 'size': len(patch),
            'signature': signer(len(patch), digest) if signer is not None else None}
    if public_key is not None:
        # Self-certifying identity: archive verifier travels with every event.
        from .roomid import identity_from_public_b64
        identity_from_public_b64(public_key, origin)
        if signer is None: raise PatchError('self-certifying event must be signed')
        head['pub'] = public_key
    raw = _canonical_json(head)
    if len(raw) > MAX_ENVELOPE_HEADER:
        raise PatchError('elastic event header too large')
    return MAGIC + struct.pack('!I', len(raw)) + raw + patch


def unpack_event(wire: bytes, trusted: dict, *, unsafe: bool = False):
    if not isinstance(wire, bytes) or not wire.startswith(MAGIC) or len(wire) < len(MAGIC) + 4:
        raise PatchError('invalid elastic envelope')
    n = struct.unpack('!I', wire[len(MAGIC):len(MAGIC)+4])[0]
    if not (0 < n <= MAX_ENVELOPE_HEADER) or len(wire) <= len(MAGIC)+4+n:
        raise PatchError('invalid elastic envelope header length')
    try:
        hdr = json.loads(wire[len(MAGIC)+4:len(MAGIC)+4+n]); patch = wire[len(MAGIC)+4+n:]
    except (ValueError, UnicodeDecodeError) as e:
        raise PatchError('invalid elastic envelope JSON') from e
    if not isinstance(hdr, dict) or set(hdr) not in ({'origin','sha256','size','signature'}, {'origin','sha256','size','signature','pub'}):
        raise PatchError('invalid elastic envelope header')
    origin, digest = hdr['origin'], hdr['sha256']
    if not isinstance(origin,str) or not PEER_ID.fullmatch(origin):
        raise PatchError('invalid origin')
    if type(hdr['size']) is not int or len(patch) != hdr['size'] or hashlib.sha256(patch).hexdigest() != digest:
        raise PatchError('event checksum/size mismatch')
    if not unsafe:
        if 'pub' in hdr:
            from .roomid import identity_from_public_b64
            verifier = identity_from_public_b64(hdr['pub'], origin)
        else:
            verifier = trusted.get(origin)
        if verifier is None:
            raise PatchError('untrusted event origin')
        verifier({'size':len(patch),'sha256':digest,'sig':hdr['signature']})
    meta, weights = decode_patch(patch)
    if meta.get('peer_id') != origin or type(meta.get('seq')) is not int:
        raise PatchError('patch origin / sequence differs from envelope')
    return origin, meta, weights, patch


@dataclass(frozen=True)
class EventInfo:
    origin: str
    seq: int
    digest: str
    denominator: int
    # Signed source epoch. The same peer may legitimately reuse seq=1,2,...
    # after a certified generation transition. The carry lane must never
    # populate the CURRENT epoch's applied cache (origin, seq).
    genesis: str | None = None
    frontier: tuple[tuple[str, int], ...] = ()
    mix_weight: float = 1.0  # durable receiver-local coefficient, NOT a new signed identity


class EventJournal:
    """SQLite metadata + fsync-before-commit binary event archive.

    New events are never stored as large BLOBs inside SQLite. Older inline
    rows remain readable, so a v13 journal may be opened without migration.
    Never expires events silently.

    The genesis model is an immutable external .fstate; after a crash replay
    all archived events onto it to restore the exact local observed event set.
    An optional nonzero hard cap refuses writes rather than silently deleting
    data needed by returning peers. ``max_bytes=0`` disables the artificial
    ceiling; physical free disk space remains the true finite constraint.
    """
    def __init__(self, path: Path, genesis: str, *, max_bytes: int = 20*1024**3, sync: str = "FULL", min_free_mib: int = 1024):
        if not HEX64.fullmatch(genesis) or type(max_bytes) is not int or max_bytes < 0:
            raise ValueError('invalid genesis / log cap')
        if sync not in ('FULL', 'NORMAL'):
            raise ValueError('journal sync must be FULL or NORMAL')
        if type(min_free_mib) is not int or min_free_mib < 0:
            raise ValueError("invalid minimum free disk limit")
        self.sync = sync
        self._write_lock = threading.RLock()
        self._async_slots = None
        self._worker_connection = None
        self.path = Path(path)
        self._lock_fd = None
        self._log_fd = None
        self.db = None
        self._closed = False
        self._count_cache = None
        self._frontier_cache = None
        self._missing_prefix_cache = OrderedDict()
        # Register each resource immediately on acquisition. A failed open,
        # migration or recovery must never retain the trainer lock.
        with ExitStack() as resources:
            self._journal_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kcia-journal")
            resources.callback(self._journal_executor.shutdown, wait=True)
            self._open(genesis, max_bytes, min_free_mib, resources)
            resources.pop_all()

    def _open(self, genesis, max_bytes, min_free_mib, resources):
        if Path(str(self.path)+'.retired.json').exists():
            raise PatchError('journal belongs to a retired KCIA generation; load the certified replacement checkpoint')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # SQLite permits multiple writers, but two trainers MUST NOT share an
        # identity and append conflicting gradients to the same peer journal.
        # Preserve the explicit immutable-genesis diagnostic even if a live
        # trainer currently holds the exclusive write lock.
        if self.path.exists():
            try:
                lookup=sqlite3.connect(self.path.absolute().as_uri()+'?mode=ro',uri=True,timeout=2)
                try:
                    row=lookup.execute("SELECT value FROM meta WHERE name='genesis'").fetchone()
                finally:
                    lookup.close()
                if row and row[0] != genesis:
                    raise PatchError('local update journal belongs to a DIFFERENT genesis checkpoint')
            except sqlite3.OperationalError:
                pass  # A new DB may not yet have initialized its meta table.
        try:
            from . import platform_lock as fcntl
            lockfile = Path(str(self.path)+'.train.lock')
            self._lock_fd = os.open(lockfile, os.O_RDWR|os.O_CREAT|getattr(os,'O_NOFOLLOW',0),0o600)
            resources.callback(os.close, self._lock_fd)
            try: fcntl.flock(self._lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as e:
                if e.errno in (errno.EWOULDBLOCK,errno.EAGAIN,errno.EACCES):
                    raise PatchError(f'peer journal is already used by a live trainer: {self.path}') from e
                raise
        except ImportError:
            raise RuntimeError('safe journal locking requires POSIX flock')
        self.db = sqlite3.connect(self.path, timeout=30)
        resources.callback(self.db.close)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous='+self.sync)
        # Live workers checkpoint the WAL on a separate connection. SQLite's
        # default 1000-page auto-checkpoint runs synchronously inside INSERT,
        # often adding seconds for multi-megabyte signed factor payloads.
        self.db.execute('PRAGMA wal_autocheckpoint=0')
        self.db.execute('CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
        self.db.execute('''CREATE TABLE IF NOT EXISTS events (
          origin TEXT NOT NULL, seq INTEGER NOT NULL, digest TEXT NOT NULL,
          wire BLOB NOT NULL, wire_len INTEGER NOT NULL,
          PRIMARY KEY(origin, seq))''')
        # Non-destructive migration: retain inline BLOB for v13 rows but index
        # all newly committed payloads by their append-only sidecar position.
        columns = {row[1] for row in self.db.execute('PRAGMA table_info(events)')}
        if 'log_offset' not in columns:
            self.db.execute('ALTER TABLE events ADD COLUMN log_offset INTEGER')
        if 'log_size' not in columns:
            self.db.execute('ALTER TABLE events ADD COLUMN log_size INTEGER')
        if 'mix_weight' not in columns:
            self.db.execute('ALTER TABLE events ADD COLUMN mix_weight REAL NOT NULL DEFAULT 1.0')
        self.db.execute('CREATE INDEX IF NOT EXISTS event_origin_seq ON events(origin,seq)')
        with self.db:
            if self.db.execute("SELECT 1 FROM meta WHERE name='archive_used_bytes'").fetchone() is None:
                self.db.execute("INSERT OR IGNORE INTO meta(name,value) VALUES('archive_used_bytes', (SELECT CAST(COALESCE(SUM(wire_len),0) AS TEXT) FROM events))")
        old = self.db.execute("SELECT value FROM meta WHERE name='genesis'").fetchone()
        if old and old[0] != genesis:
            raise PatchError('local update journal belongs to a DIFFERENT genesis checkpoint')
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta(name,value) VALUES('genesis',?)", (genesis,))
        self.genesis = genesis
        self.max_bytes = max_bytes
        # Diagnostic only: report the most recently configured local cap.
        # Never change journal genesis, history, or signed event identity.
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta(name,value) "
                            "VALUES('last_local_journal_cap_bytes',?)", (str(max_bytes),))
        self.min_free_mib = min_free_mib
        # The trainer holds the exclusive .train.lock for the whole lifetime.
        self.log_path = payload_path(self.path)
        self._log_fd = os.open(self.log_path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0) |
                               getattr(os, 'O_NOFOLLOW', 0), 0o600)
        resources.callback(os.close, self._log_fd)
        self._committed_end = recover_tail(self.db, self._log_fd)
        self._install_cut_audit()

    def _install_cut_audit(self):
        """Track revisions of already-indexed events for fast certified-cut reuse.

        INSERTs of *new* event IDs cannot affect a previously verified complete
        per-origin prefix. UPDATE/DELETE/REPLACE of indexed rows can, and must
        invalidate the cut witness. Triggers run in the mutating transaction,
        including commits from the async journal worker or another SQLite
        connection. Unlike a Python counter, this survives process crashes.

        The INSERT guard prohibits SQL INSERT OR REPLACE silently overwriting
        a previously verified event when recursive_triggers is disabled.
        This mechanism assumes a trusted local SQLite database/DDL: it is NOT
        an authentication scheme against an attacker with direct DB access.
        """
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta(name,value) VALUES('epoch_index_mutation', '0')")
            self.db.execute("""CREATE TRIGGER IF NOT EXISTS epoch_no_event_replace_v55
                BEFORE INSERT ON events
                WHEN EXISTS (SELECT 1 FROM events
                             WHERE origin=NEW.origin AND seq=NEW.seq)
                BEGIN SELECT RAISE(ABORT, 'event ID replacement forbidden'); END""")
            self.db.execute("""CREATE TRIGGER IF NOT EXISTS epoch_event_update_v55
                AFTER UPDATE ON events BEGIN
                UPDATE meta SET value=CAST(value AS INTEGER)+1
                    WHERE name='epoch_index_mutation'; END""")
            self.db.execute("""CREATE TRIGGER IF NOT EXISTS epoch_event_delete_v55
                AFTER DELETE ON events BEGIN
                UPDATE meta SET value=CAST(value AS INTEGER)+1
                    WHERE name='epoch_index_mutation'; END""")

    def epoch_cut_guard(self):
        """O(1) transactional mutation witness for locally certified prefixes.

        Coupled with a previously fully verified contiguous prefix, inserts
        cannot create a new in-prefix key. A changed schema or mutation count
        forces revalidation. The caller must still hold its writer fence at
        final handoff: this method does not freeze concurrent training.
        """
        schema = self.db.execute('PRAGMA schema_version').fetchone()[0]
        row = self.db.execute("SELECT value FROM meta WHERE name='epoch_index_mutation'").fetchone()
        if row is None or not str(row[0]).isdigit():
            return None
        return schema, int(row[0])

    def close(self):
        # Called by the owning thread after stopping producers. Close the
        # thread-affine worker first, but release all resources on any error.
        if self._closed:
            return
        self._closed = True
        with ExitStack() as resources:
            if self._lock_fd is not None:
                resources.callback(os.close, self._lock_fd)
                self._lock_fd = None
            resources.callback(self.db.close)
            resources.callback(os.close, self._log_fd)
            resources.callback(self._journal_executor.shutdown, wait=True)
            self._journal_executor.submit(self._close_worker_connection).result()

    def total_bytes(self):
        return int(self.db.execute("SELECT value FROM meta WHERE name='archive_used_bytes'").fetchone()[0])

    def next_seq(self, origin):
        row = self.db.execute('SELECT MAX(seq) FROM events WHERE origin=?', (origin,)).fetchone()
        return (row[0] or 0) + 1

    def has(self, origin, seq):
        return self.db.execute('SELECT digest FROM events WHERE origin=? AND seq=?',(origin,seq)).fetchone()

    def _append_using(self, db, origin: str, seq: int, wire: bytes,
                      mix_weight: float = 1.0) -> bool:
        """Serialize writers and commit small indexed rows only after fsync.

        The on-disk order is: append signed frame, fsync frame, commit SQLite
        metadata. If the process crashes between these stages, recover_tail
        discards the unindexed frame before the next append/replay.
        """
        if type(seq) is not int or not 1 <= seq < 2**63:
            raise PatchError('invalid sequence')
        from .scalable_sync_v15020 import validate_mix_weight
        mix_weight=validate_mix_weight(mix_weight)
        digest_raw = hashlib.sha256(wire).digest()
        digest = digest_raw.hex()
        with self._write_lock:
            row = db.execute('SELECT digest FROM events WHERE origin=? AND seq=?',
                             (origin, seq)).fetchone()
            if row:
                if row[0] != digest:
                    raise PatchError('equivocation: different signed events with same origin/seq')
                return False
            used = int(db.execute("SELECT value FROM meta WHERE name='archive_used_bytes'").fetchone()[0])
            if self.max_bytes and used + len(wire) > self.max_bytes:
                from .journal_pressure_v87 import cap_message
                raise PatchError(cap_message(used, len(wire), self.max_bytes))
            from .disk_health_v86 import require_space
            require_space(self.path, additional=len(wire) + 8*1024*1024,
                          reserve_mib=self.min_free_mib, action="signed event append")
            # A failed insertion in this process may have left an orphan tail.
            # Trim it only after querying durable metadata under writer lock.
            if os.fstat(self._log_fd).st_size != self._committed_end:
                self._committed_end = recover_tail(db, self._log_fd)
            offset, frame_len = append_frame(self._log_fd, wire,
                                             durable=(self.sync == 'FULL'),digest=digest_raw)
            # Existing schema has NOT NULL wire for backwards compatibility;
            # storing empty bytes keeps old tools able to enumerate metadata.
            with db:
                db.execute('''INSERT INTO events
                   (origin,seq,digest,wire,wire_len,log_offset,log_size,mix_weight)
                   VALUES(?,?,?,?,?,?,?,?)''',
                   (origin, seq, digest, b'', len(wire), offset, frame_len,mix_weight))
                db.execute("UPDATE meta SET value=CAST(value AS INTEGER)+? WHERE name='archive_used_bytes'", (len(wire),))
            self._committed_end = offset + frame_len
            return True

    def _append_many_using(self, db, entries: list[tuple[str, int, bytes]]) -> list[bool]:
        """Commit independently signed updates with ONE archive sync and DB transaction.

        Validate *all* identities and disk limits before writing any frames.
        The archive is synced before committing its small SQLite index; any
        uncommitted tail is trimmed on the next append/restart. Returns one
        freshness flag per event, preserving constituent-event replay.
        """
        if not 1 <= len(entries) <= 8:
            raise ValueError('batch size must be 1..8')
        seen = set()
        prepared = []
        from .scalable_sync_v15020 import validate_mix_weight
        for entry in entries:
            if len(entry)==3:
                origin, seq, wire=entry
                mix_weight=1.0
            elif len(entry)==4:
                origin, seq, wire, mix_weight=entry
            else:
                raise ValueError('event row must contain origin, seq, wire[, mix_weight]')
            mix_weight=validate_mix_weight(mix_weight)
            if (not isinstance(origin, str) or not PEER_ID.fullmatch(origin)
                    or type(seq) is not int or not 1 <= seq < 2**63
                    or not isinstance(wire, bytes) or not wire):
                raise PatchError('invalid event batch identity/payload')
            ident = (origin, seq)
            if ident in seen:
                raise PatchError('duplicate event ID in archive batch')
            seen.add(ident)
            digest_raw = hashlib.sha256(wire).digest()
            prepared.append((origin, seq, wire, digest_raw, mix_weight))
        with self._write_lock:
            new = []
            flags = []
            for origin, seq, wire, digest_raw, mix_weight in prepared:
                existing = db.execute(
                    'SELECT digest FROM events WHERE origin=? AND seq=?',
                    (origin, seq)).fetchone()
                if existing is not None:
                    if existing[0] != digest_raw.hex():
                        raise PatchError('equivocation: different signed events with same origin/seq')
                    flags.append(False)
                else:
                    flags.append(True)
                    new.append((origin, seq, wire, digest_raw, mix_weight))
            if not new:
                return flags
            used = int(db.execute(
                "SELECT value FROM meta WHERE name='archive_used_bytes'").fetchone()[0])
            extra = sum(len(wire) for _, _, wire, _, _ in new)
            if self.max_bytes and used + extra > self.max_bytes:
                from .journal_pressure_v87 import cap_message
                raise PatchError(cap_message(used, extra, self.max_bytes))
            from .disk_health_v86 import require_space
            require_space(self.path, additional=extra + 8*1024*1024,
                          reserve_mib=self.min_free_mib, action="signed event batch append")
            if os.fstat(self._log_fd).st_size != self._committed_end:
                self._committed_end = recover_tail(db, self._log_fd)
            rows = []
            for origin, seq, wire, digest_raw, mix_weight in new:
                offset, frame_len = append_frame(
                    self._log_fd, wire, durable=False, digest=digest_raw)
                rows.append((origin, seq, digest_raw.hex(), b'', len(wire), offset, frame_len,mix_weight))
            # A single FULL sync covers every signed payload BEFORE its DB index.
            if self.sync == 'FULL':
                os.fsync(self._log_fd)
            with db:
                db.executemany("INSERT INTO events "
                    "(origin,seq,digest,wire,wire_len,log_offset,log_size,mix_weight) "
                    "VALUES(?,?,?,?,?,?,?,?)", rows)
                db.execute("UPDATE meta SET value=CAST(value AS INTEGER)+? "
                           "WHERE name='archive_used_bytes'", (extra,))
            self._committed_end = rows[-1][-3] + rows[-1][-2]
            return flags

    def append_many(self, entries: list[tuple[str, int, bytes]]) -> list[bool]:
        return self._append_many_using(self.db, entries)

    async def append_many_async(self, entries: list[tuple[str, int, bytes]]) -> list[bool]:
        """Serialize a bounded batch through the existing journal worker."""
        if self._async_slots is None:
            self._async_slots = asyncio.Semaphore(8)
        async with self._async_slots:
            loop = asyncio.get_running_loop()
            return await await_worker_boundary(loop.run_in_executor(
                self._journal_executor, self._append_many_worker, entries))

    def _append_many_worker(self, entries):
        return self._append_many_using(self._worker_db(), entries)

    def append(self, origin: str, seq: int, wire: bytes, mix_weight: float=1.0) -> bool:
        return self._append_using(self.db, origin, seq, wire, mix_weight)

    def _worker_db(self):
        if self._worker_connection is None:
            db = sqlite3.connect(self.path, timeout=30)
            try:
                db.execute('PRAGMA synchronous=' + self.sync)
                db.execute('PRAGMA wal_autocheckpoint=0')
            except BaseException:
                db.close()
                raise
            self._worker_connection = db
        return self._worker_connection

    def _close_worker_connection(self):
        if self._worker_connection is not None:
            self._worker_connection.close()
            self._worker_connection = None

    def _append_worker(self, origin: str, seq: int, wire: bytes, mix_weight: float=1.0) -> bool:
        """Persistent thread-owned connection prevents per-event reconnect."""
        return self._append_using(self._worker_db(), origin, seq, wire, mix_weight)

    async def append_async(self, origin: str, seq: int, wire: bytes,
                           mix_weight: float=1.0) -> bool:
        """Bounded one-writer async pipeline; return only after durable commit.

        Queue capacity limits uncommitted bytes; signatures and gossip remain
        on their own coroutines. No event is ACKed before its index commit.
        """
        if self._async_slots is None:
            self._async_slots = asyncio.Semaphore(8)
        async with self._async_slots:
            loop = asyncio.get_running_loop()
            return await await_worker_boundary(loop.run_in_executor(self._journal_executor,
                                              self._append_worker, origin, seq, wire, mix_weight))

    def migrate_legacy(self, *, limit: int | None = None) -> int:
        """Optional offline-only migration of v13 inline BLOBs to frames.

        Each row is moved in a crash-safe fsync-then-index transaction.
        Run VACUUM separately if physical DB space must be reclaimed.
        """
        moved = 0
        last_rowid = -2**63
        with self._write_lock:
            while limit is None or moved < limit:
                row = self.db.execute(
                    'SELECT rowid,origin,seq,digest,wire,wire_len FROM events '
                    'WHERE rowid>=? AND log_offset IS NULL ORDER BY rowid LIMIT 1',
                    (last_rowid,)).fetchone()
                if row is None:
                    break
                last_rowid, origin, seq, digest, wire, n = row
                if len(wire) != n or hashlib.sha256(wire).hexdigest() != digest:
                    raise PatchError('legacy inline event is corrupt; refusing migration')
                if os.fstat(self._log_fd).st_size != self._committed_end:
                    self._committed_end = recover_tail(self.db, self._log_fd)
                offset, size = append_frame(self._log_fd, bytes(wire),
                                            durable=(self.sync == 'FULL'),
                                            digest=bytes.fromhex(digest))
                with self.db:
                    self.db.execute(
                        'UPDATE events SET wire=?,log_offset=?,log_size=? '
                        'WHERE origin=? AND seq=? AND log_offset IS NULL',
                        (b'', offset, size, origin, seq))
                self._committed_end = offset + size
                moved += 1
        return moved

    def passive_checkpoint(self):
        """A separate connection checkpoints committed WAL frames in the background.

        PASSIVE never waits for active readers/writers. Any remaining frames
        are still crash-durable in the FULL-synchronous WAL.
        """
        with closing(sqlite3.connect(self.path.absolute().as_uri()+'?mode=rw', uri=True, timeout=.2)) as db:
            db.execute('PRAGMA synchronous='+self.sync)
            return tuple(db.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchone())

    def truncate_wal_if_idle(self):
        """Best-effort bounded writer pause to reclaim PASSIVE-checkpointed WAL.

        Busy readers or competing writers keep the WAL intact. NEVER remove
        *-wal by unlinking; only SQLite may checkpoint/truncate it.
        """
        with closing(sqlite3.connect(self.path.absolute().as_uri()+'?mode=rw', uri=True, timeout=0.2)) as db:
            db.execute('PRAGMA busy_timeout=200')
            return tuple(db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone())

    def maintain_wal(self):
        """Background-only maintenance; never unlink SQLite WAL files."""
        try:
            size=Path(str(self.path)+'-wal').stat().st_size
        except FileNotFoundError:
            return None
        if size < 32*1024*1024:
            return None
        result=self.passive_checkpoint()
        busy,frames,done=result
        # Do not request a blocking TRUNCATE when readers already prevented
        # the passive checkpoint from finishing. Retry on the next cycle.
        if size >= 128*1024*1024 and busy == 0 and frames >= 0 and frames == done:
            return self.truncate_wal_if_idle()
        return result

    def inventory(self, offset=0, limit=64):
        if not 0 <= offset or not 1 <= limit <= 96:
            raise ValueError('invalid inventory page')
        rows = self.db.execute('SELECT origin,seq,digest FROM events ORDER BY rowid LIMIT ? OFFSET ?',
                               (limit+1,offset)).fetchall()
        return [list(x) for x in rows[:limit]], len(rows) <= limit

    def inventory_after(self, rowid=0, limit=64):
        """Keyset page in the same local insertion order as inventory().

        The cursor is local only; peers still receive [origin, seq, digest].
        Advance only after the control message is accepted by the channel.
        """
        if type(rowid) is not int or rowid < 0 or not 1 <= limit <= 96:
            raise ValueError('invalid inventory cursor')
        rows = self.db.execute(
            'SELECT rowid,origin,seq,digest FROM events WHERE rowid>? '
            'ORDER BY rowid LIMIT ?', (rowid, limit+1)).fetchall()
        page = rows[:limit]
        return [list(x[1:]) for x in page], len(rows) <= limit, (page[-1][0] if page else rowid)

    def _read_stamp(self):
        if self.db.in_transaction:
            return None
        return (self.db.execute('PRAGMA data_version').fetchone()[0],
                self.db.execute('PRAGMA schema_version').fetchone()[0],
                self.db.total_changes)

    def frontiers(self):
        """Compact high-water marks, not proof of intermediate event presence."""
        stamp = self._read_stamp()
        cached = self._frontier_cache
        if stamp is not None and cached is not None and cached[0] == stamp:
            return [list(x) for x in cached[1]]
        # Seek the first key of each distinct origin and its maximum sequence
        # using the existing (origin,seq) index. One SQLite statement keeps a
        # consistent read snapshot even when the async writer commits.
        rows = tuple(self.db.execute(
            'WITH RECURSIVE origins(origin) AS ('
            'SELECT MIN(origin) FROM events UNION ALL '
            'SELECT (SELECT MIN(e.origin) FROM events e WHERE e.origin>origins.origin) '
            'FROM origins WHERE origins.origin IS NOT NULL) '
            'SELECT origin,(SELECT MAX(e.seq) FROM events e WHERE e.origin=origins.origin) '
            'FROM origins WHERE origin IS NOT NULL ORDER BY origin'))
        if stamp is not None:
            self._frontier_cache = (stamp, rows)
        return [list(x) for x in rows]

    def first_missing_seq(self, origin: str):
        """First gap in 1..MAX(seq), or the next ordinal for a dense prefix."""
        if not PEER_ID.fullmatch(origin):
            raise ValueError('invalid frontier origin')
        # A proven contiguous prefix stays valid across append-only commits.
        # UPDATE/DELETE or DDL changes invalidate it via the durable cut witness.
        # Never cache uncommitted state (a later rollback may remove the prefix).
        guard = None if self.db.in_transaction else self.epoch_cut_guard()
        cached = self._missing_prefix_cache.get(origin)
        start = cached[1] if guard is not None and cached and cached[0] == guard else 1
        if start >= 2**63 or not self.has(origin, start):
            first = start
        else:
            count, high = self.db.execute(
                'SELECT COUNT(*),COALESCE(MAX(seq),0) FROM events WHERE origin=? AND seq>=?',
                (origin,start)).fetchone()
            if count == high-start+1:
                first = int(high)+1
            else:
                low = start
                while low < high:
                    mid = (low+high)//2
                    present = self.db.execute(
                        'SELECT COUNT(*) FROM events WHERE origin=? AND seq BETWEEN ? AND ?',
                        (origin,start,mid)).fetchone()[0]
                    if present == mid-start+1:
                        low = mid+1
                    else:
                        high = mid
                first = low
        if guard is not None:
            if self.epoch_cut_guard() != guard:
                self._missing_prefix_cache.pop(origin,None)
                return 1  # conservative repair if history changed during the read
            self._missing_prefix_cache[origin] = (guard,first)
            self._missing_prefix_cache.move_to_end(origin)
            if len(self._missing_prefix_cache) > 256:
                self._missing_prefix_cache.popitem(last=False)
        return first

    def missing_range(self, origin: str, first: int, last: int):
        """Find absent sequences inside a bounded, advertised interval.

        Query the indexed origin/seq key once instead of issuing a SQLite
        lookup for every sequence number. Callers must enforce a small window.
        """
        if (not PEER_ID.fullmatch(origin) or not 1 <= first <= last < 2**63 or
                last - first >= 256):
            raise ValueError('invalid frontier reconciliation range')
        present = {int(row[0]) for row in self.db.execute(
            'SELECT seq FROM events WHERE origin=? AND seq BETWEEN ? AND ?',
            (origin, first, last))}
        return [(origin, seq) for seq in range(first, last + 1) if seq not in present]

    def _wire_from_row(self, row):
        wire, offset, frame_len, wire_len, digest = row
        if offset is None:
            data = bytes(wire)
            if len(data) != wire_len or hashlib.sha256(data).hexdigest() != digest:
                raise PatchError('legacy journal event failed checksum')
            return data
        return read_frame(self._log_fd, offset, frame_len, wire_len, digest)

    def events(self):
        cursor = self.db.execute('SELECT wire,log_offset,log_size,wire_len,digest FROM events ORDER BY rowid')
        for row in cursor:
            yield self._wire_from_row(row)

    def events_with_weights(self, after_rowid: int=0):
        if type(after_rowid) is not int or after_rowid < 0:
            raise ValueError('invalid replay cursor')
        cursor = self.db.execute(
            'SELECT wire,log_offset,log_size,wire_len,digest,mix_weight '
            'FROM events WHERE rowid>? ORDER BY rowid',(after_rowid,))
        from .scalable_sync_v15020 import validate_mix_weight
        for row in cursor:
            yield self._wire_from_row(row[:5]),validate_mix_weight(row[5])

    def fast_resume_cursor(self):
        """Bound local cached base to an append-only SQLite prefix.

        A cache can only be reused while the event-index DDL/audit witness
        is unchanged. The cache is NOT a remote-supplied consensus proof.
        """
        guard = self.epoch_cut_guard()
        if guard is None:
            raise PatchError('no trustworthy event-index mutation witness')
        # COUNT and MAX must describe the same SQLite read snapshot.
        # Separate subqueries permit the rowid MAX fast path without
        # walking the full table for both aggregates.
        count, last_id = self.db.execute(
            'SELECT (SELECT COUNT(*) FROM events), '
            'COALESCE((SELECT MAX(rowid) FROM events),0)').fetchone()
        last = self.db.execute(
            'SELECT origin,seq,digest FROM events WHERE rowid=?',
            (last_id,)).fetchone() if last_id else None
        return {'count': int(count), 'rowid': int(last_id),
                'last': list(last) if last else None,
                'guard': list(guard), 'used': self.total_bytes()}

    def fast_resume_suffix(self, cursor):
        """Return first uncovered rowid or None if a cached prefix changed.

        Trigger-monitored UPDATE/DELETE and DDL edits invalidate the cache.
        All cached rows stay in the journal for deduplication and P2P repair.
        """
        if not isinstance(cursor, dict):
            return None
        cur = self.fast_resume_cursor()
        if (cursor.get('guard') != cur['guard'] or
                type(cursor.get('count')) is not int or
                type(cursor.get('rowid')) is not int or
                type(cursor.get('used')) is not int or
                cursor['count'] < 0 or cursor['rowid'] < 0 or
                cursor['count'] > cur['count'] or
                cursor['rowid'] > cur['rowid'] or cursor['used'] > cur['used']):
            return None
        anchor = self.db.execute(
            'SELECT origin,seq,digest FROM events WHERE rowid=?',
            (cursor['rowid'],)).fetchone() if cursor['rowid'] else None
        if (list(anchor) if anchor else None) != cursor.get('last'):
            return None
        # An append-only index cannot fill a hole inside the prefix because
        # its mutation counter changes on any removed/replaced indexed row.
        if cur['count'] - cursor['count'] != self.db.execute(
            'SELECT COUNT(*) FROM events WHERE rowid>?', (cursor['rowid'],)
        ).fetchone()[0]:
            return None
        return cursor['rowid']

    def events_after_rowid(self, rowid):
        if type(rowid) is not int or rowid < 0:
            raise ValueError('invalid replay cursor')
        for row in self.db.execute(
            'SELECT wire,log_offset,log_size,wire_len,digest '
            'FROM events WHERE rowid>? ORDER BY rowid', (rowid,)):
            yield self._wire_from_row(row)

    def wire_size(self, origin, seq):
        """Read only the indexed payload length before a NEED reservation."""
        row=self.db.execute('SELECT wire_len FROM events WHERE origin=? AND seq=?',
                            (origin,seq)).fetchone()
        return int(row[0]) if row is not None else None

    def get(self, origin, seq):
        row = self.db.execute('SELECT wire,log_offset,log_size,wire_len,digest FROM events WHERE origin=? AND seq=?', (origin,seq)).fetchone()
        return self._wire_from_row(row) if row else None

    def _get_worker(self, origin, seq):
        row = self._worker_db().execute(
            'SELECT wire,log_offset,log_size,wire_len,digest FROM events '
            'WHERE origin=? AND seq=?', (origin,seq)).fetchone()
        return self._wire_from_row(row) if row else None

    async def get_async(self, origin, seq):
        """Do not hash/load multi-MiB NEED responses on the RTC event loop."""
        if self._async_slots is None:
            self._async_slots = asyncio.Semaphore(8)
        async with self._async_slots:
            loop=asyncio.get_running_loop()
            return await await_worker_boundary(loop.run_in_executor(
                self._journal_executor, self._get_worker, origin, seq))

    def count(self):
        # COUNT(*) scans an index. Repeated health/checkpoint polls between
        # commits need not repeat that scan. data_version tracks other SQLite
        # connections (including the async worker), total_changes our own.
        # Do not cache uncommitted state: rollback does not undo total_changes.
        if self.db.in_transaction:
            return self.db.execute('SELECT COUNT(*) FROM events').fetchone()[0]
        stamp = self._read_stamp()
        cached = self._count_cache
        if cached is not None and cached[0] == stamp:
            return cached[1]
        value = self.db.execute('SELECT COUNT(*) FROM events').fetchone()[0]
        # A commit racing the SELECT changes the next stamp, forcing a refresh.
        self._count_cache = (stamp, value)
        return value


class AppliedJournalIndex:
    """Small hot-event cache with SQLite as the authority for older events.

    Keeping the entire set of (peer, sequence) tuples in memory grows as
    O(total events), even though the indexed journal already stores the IDs.
    During replay, all durable IDs exist BEFORE they are applied, so replay
    explicitly disables disk membership checks until it is finished.
    """
    def __init__(self, journal, capacity=8192):
        if capacity < 1:
            raise ValueError('invalid applied index capacity')
        self.journal=journal
        self.capacity=capacity
        self.hot=OrderedDict()
        self.replaying=False

    def __contains__(self, ident):
        if ident in self.hot:
            self.hot.move_to_end(ident)
            return True
        if self.replaying:
            return False
        return self.journal.has(*ident) is not None

    def add(self, ident):
        self.hot[ident]=None
        self.hot.move_to_end(ident)
        if len(self.hot)>self.capacity:
            self.hot.popitem(last=False)

    def update(self, identities):
        for ident in identities:
            self.add(ident)


class ElasticEngine:
    def __init__(self, adapter: UniversalAdapter, self_id: str, genesis: str,
                 journal: EventJournal, *, signer=None, trusted=None, unsafe=False,
                 max_delta_rms=10., max_denominator=256, block_elements=524288,
                 event_public: str | None = None, max_global_delta_rms=1.0,
                 staleness_half_life_events: float=0.0):
        if not PEER_ID.fullmatch(self_id) or journal.genesis != genesis:
            raise ValueError('invalid local ID or genesis')
        existing_owner = journal.db.execute("SELECT value FROM meta WHERE name='owner'").fetchone()
        if existing_owner is not None and existing_owner[0] != self_id:
            raise PatchError('journal belongs to a different local peer ID')
        with journal.db:
            journal.db.execute("INSERT OR IGNORE INTO meta(name,value) VALUES('owner',?)", (self_id,))
        self.adapter, self.self_id, self.genesis = adapter, self_id, genesis
        self.journal, self.signer, self.trusted, self.unsafe = journal, signer, trusted or {}, unsafe
        self.event_public=event_public
        self.max_delta_rms, self.max_denominator, self.block_elements = max_delta_rms,max_denominator,block_elements
        self.max_global_delta_rms = max_global_delta_rms
        if not math.isfinite(staleness_half_life_events) or staleness_half_life_events < 0:
            raise ValueError('invalid staleness half life')
        self.staleness_half_life_events=staleness_half_life_events
        if (not math.isfinite(max_global_delta_rms) or max_global_delta_rms <= 0 or
                not math.isfinite(max_delta_rms) or max_delta_rms <= 0 or max_denominator < 1):
            raise ValueError('invalid delta or denominator limits')
        self.applied = AppliedJournalIndex(journal)
        # Only one local signed sequence may be minted at a time. A second
        # async seal must not read the same MAX(seq) while the first export
        # yields to the GPU/CPU worker before its journal append.
        self._local_seal_lock = asyncio.Lock()
        self._mutation_failed = False

    def _check(self, wire):
        origin, meta, weights, patch = unpack_event(wire, self.trusted,unsafe=self.unsafe)
        if (meta.get('elastic_protocol') != PROTOCOL or meta.get('genesis') != self.genesis or
            type(meta.get('denominator')) is not int or not 1 <= meta['denominator'] <= self.max_denominator):
            raise PatchError('invalid elastic protocol/genesis/denominator')
        if meta['seq'] < 1:
            raise PatchError('elastic event sequence must be >=1')
        parts = self.adapter._validate(meta,weights)
        frontier=meta.get('causal_frontier', [])
        if (not isinstance(frontier,list) or len(frontier)>256 or
                any(not isinstance(row,list) or len(row)!=2 or
                    not isinstance(row[0],str) or not PEER_ID.fullmatch(row[0]) or
                    type(row[1]) is not int or not 0 <= row[1] < 2**63 for row in frontier) or
                len({row[0] for row in frontier}) != len(frontier)):
            raise PatchError('invalid signed causal frontier')
        # Factor multiplications can overflow although the factors are finite.
        total_power = 0.0
        total_elements = 0
        with self.adapter.lock, torch.no_grad():
            for gi,g in enumerate(self.adapter.groups):
                if not parts[gi]:
                    continue  # sparse signed target contributes exactly zero
                spec = g.overlay.local
                d = [t.to(spec.parts[0].device,dtype=torch.float32) for t in parts[gi]]
                n0 = g.shape[0] if g.shape else 1
                row_elements = math.prod(g.shape[1:]) if len(g.shape)>1 else 1
                rows = max(1,self.block_elements//row_elements)
                power=0.0
                for lo in range(0,n0,rows):
                    delta = _delta_block(spec,d,lo,min(lo+rows,n0))
                    if not torch.isfinite(delta).all().item():
                        raise PatchError('nonfinite reconstructed elastic update')
                    # An RMS limit alone permits a single massive value in a
                    # very large tensor. Reject such spikes before journaling.
                    # This conservative invariant is deterministic for every
                    # replica using this protocol implementation.
                    if delta.abs().max().item() > self.max_delta_rms:
                        raise PatchError('excessive individual elastic update magnitude')
                    power += squared_l2(delta)
                rms = math.sqrt(power/math.prod(g.shape))
                if not math.isfinite(rms) or rms > self.max_delta_rms:
                    raise PatchError('excessive elastic update RMS')
                total_power += power
                total_elements += math.prod(g.shape)
            if total_elements and math.sqrt(total_power / total_elements) > self.max_global_delta_rms:
                raise PatchError('excessive global elastic update RMS')
        return EventInfo(origin,meta['seq'],hashlib.sha256(wire).hexdigest(),
                         meta['denominator'],meta['genesis'],
                         tuple((row[0],row[1]) for row in frontier)),parts

    def mixing_weight(self, info: EventInfo) -> float:
        # kcia-eval experiment: FedAvg-style averaging. Every event (own and
        # remote) is applied with weight 1/N on every replica, so replicas stay
        # identical and the shared model moves by the MEAN of peer deltas.
        avg_n = int(os.environ.get('KCIA_AVG_PEERS', '0') or 0)
        if avg_n > 1:
            return 1.0 / avg_n
        if info.origin == self.self_id:
            return 1.0
        from .scalable_sync_v15020 import staleness_weight
        return staleness_weight(frontier=info.frontier,own_peer=self.self_id,
                latest_local_seq=self.journal.next_seq(self.self_id)-1,
                half_life=self.staleness_half_life_events)

    def _is_current_event(self, info):
        # None retains compatibility with hand-built EventInfo fixtures. Live
        # signed wires ALWAYS receive the authenticated source genesis in _check.
        return info.genesis is None or info.genesis == self.genesis

    def _apply_checked(self, info, parts):
        self._apply_checked_many([(info, parts)])

    def _apply_checked_many(self, updates):
        """Accumulate validated signed contributions from *different origins*.

        All constituent wires must be authenticated and durably journaled by
        the caller before touching any weights. One model-lock acquisition,
        one finite-value check and one adapter refresh per tensor block make
        a multi-origin FedSum cheaper than applying each event separately.
        Partial overlap is filtered by the journal BEFORE this method.
        """
        if not updates:
            return
        identities = [(info.origin, info.seq) for info, _ in updates]
        if len(set(identities)) != len(identities):
            raise PatchError('duplicate event in aggregated update')
        with self.adapter.lock, torch.no_grad():
            for gi, g in enumerate(self.adapter.groups):
                path, _, attr = g.aliases[0].rpartition('.')
                dest_param = self.adapter.model.get_submodule(path).parametrizations[attr].original
                spec = g.overlay.local
                device = dest_param.device
                prepared = [(info, [p.to(device, dtype=torch.float32) for p in parts[gi]])
                            for info, parts in updates if parts[gi]]
                if not prepared:
                    continue
                n0 = g.shape[0] if g.shape else 1
                rows = max(1, self.block_elements //
                           (math.prod(g.shape[1:]) if len(g.shape)>1 else 1))
                for lo in range(0, n0, rows):
                    hi = min(lo+rows, n0)
                    dest = dest_param[lo:hi] if g.shape else dest_param
                    summed = None
                    for info, factors in prepared:
                        update = (_delta_block(spec, factors, lo, hi) *
                                  (info.mix_weight / info.denominator))
                        summed = update if summed is None else summed + update
                    val = (dest.float() + summed).to(dest.dtype)
                    if not torch.isfinite(val).all().item():
                        raise PatchError('nonfinite summed model weights')
                    dest.copy_(val)
                from .relora import _refresh_spec
                _refresh_spec(spec)
            # Old-generation carried events are separately deduplicated by
            # CrossEpochCarryArchive.journal.  Marking them in this cache
            # aliases unrelated new-generation (origin, seq) identities.
            self.applied.update((info.origin, info.seq) for info, _ in updates
                                if self._is_current_event(info))

    def _event_conflict(self, info, existing):
        # Never rewrite a signed identity or reset a replay cursor to hide a
        # collision. Report evidence so the owner can distinguish a cloned
        # local identity from a corrupted/stale journal or an async seal race.
        recorded = existing[0][:16] if existing else 'missing'
        return PatchError(
            f'conflicting event ID: origin={info.origin} seq={info.seq} '
            f'journal_sha256={recorded} incoming_sha256={info.digest[:16]} '
            f'genesis={self.genesis[:16]} local_origin={info.origin == self.self_id}; '
            'signed history preserved; inspect cloned peer identity, '
            'concurrent seals and generation journal before restarting')

    def ingest(self, wire: bytes) -> bool:
        if getattr(self, "_mutation_failed", False):
            raise RuntimeError("signed weight application failed; verified replay required")
        info, parts = self._check(wire)
        if (info.origin,info.seq) in self.applied:
            # _check also verifies signature on retransmissions.
            existing = self.journal.has(info.origin,info.seq)
            if not existing or existing[0] != info.digest:
                raise self._event_conflict(info, existing)
            return False
        info=replace(info,mix_weight=self.mixing_weight(info))
        if not self.journal.append(info.origin,info.seq,wire,info.mix_weight):
            # Another writer committed the identical event while we verified
            # it. It must not be applied for a second time.
            return False
        try:
            self._apply_checked(info,parts)
        except Exception as exc:
            self._mutation_failed = True
            raise RuntimeError("durable event apply failed; verified replay required") from exc
        return True

    def seal_local(self, denominator: int, *, dtype='float16', max_wire_bytes: int | None = None,
                   selected_targets: tuple[int,...] | None = None) -> bytes:
        if type(denominator) is not int or not 1 <= denominator <= self.max_denominator:
            raise PatchError('invalid live peer count')
        seq = self.journal.next_seq(self.self_id)
        patch = self.adapter.export(self.self_id,seq=seq,dtype=dtype,
                                    selected_targets=selected_targets,
                                    extra_meta={'elastic_protocol':PROTOCOL, 'genesis':self.genesis,
                                                'denominator':denominator,
                                                'causal_frontier':self.journal.frontiers()[:256]})
        wire = pack_event(patch,self.self_id,self.signer,public_key=self.event_public)
        if max_wire_bytes is not None and len(wire)>max_wire_bytes:
            raise PatchError('outgoing elastic event exceeds --max-patch-mb')
        if not self.ingest(wire):
            raise PatchError('new local update had duplicate sequence')
        return wire

    async def ingest_responsive(self, wire: bytes) -> bool:
        """Ingest a signed event without starving aiortc's asyncio loop.

        Ed25519 checks and dense tensor reconstruction can take seconds on a
        contended laptop. SQLite access stays on the trainer/event-loop thread
        (default sqlite3 check_same_thread=True); only tensor operations move
        to a worker. Awaiting each stage serializes all model mutations.
        """
        import time
        if getattr(self, "_mutation_failed", False):
            raise RuntimeError("signed weight application failed; verified replay required")
        from .mps_runtime_v91 import await_worker_boundary
        started = time.monotonic()
        info, parts = await await_worker_boundary(asyncio.create_task(asyncio.to_thread(self._check, wire)))
        check_ms = (time.monotonic() - started)*1000
        ident = (info.origin, info.seq)
        if ident in self.applied:
            existing = self.journal.has(*ident)
            if not existing or existing[0] != info.digest:
                raise self._event_conflict(info, existing)
            return False
        started = time.monotonic()
        info=replace(info,mix_weight=self.mixing_weight(info))
        async def commit_and_apply():
            appended = await self.journal.append_async(info.origin, info.seq, wire,info.mix_weight)
            if not appended:
                # A concurrent append won. Re-application would double-count its
                # signed delta; the durable journal remains authoritative.
                return False
            journal_ms = (time.monotonic() - started)*1000
            apply_started = time.monotonic()
            try:
                await model_task(self._apply_checked, info, parts,model=self.adapter.model)
            except BaseException as exc:
                self._mutation_failed = True
                # An append preflight DiskPressureError can be retried; a
                # failure AFTER durable append cannot be treated that way.
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise RuntimeError("durable event apply failed; verified replay required") from exc
            apply_ms = (time.monotonic() - apply_started)*1000
            self.last_ingest_stages_ms = (check_ms, journal_ms, apply_ms)
            return True
        return await await_worker_boundary(asyncio.create_task(commit_and_apply()))

    async def seal_local_responsive(self, denominator: int, *, dtype='float16',
                                    max_wire_bytes: int | None = None,
                                    selected_targets: tuple[int,...] | None = None) -> bytes:
        """Export/validate/apply model deltas off-loop; SQLite stays on-loop."""
        if type(denominator) is not int or not 1 <= denominator <= self.max_denominator:
            raise PatchError('invalid live peer count')
        async with self._local_seal_lock:
            seq = self.journal.next_seq(self.self_id)
            patch = await model_task(
                self.adapter.export,self.self_id,seq=seq,dtype=dtype,model=self.adapter.model,
                selected_targets=selected_targets,
                extra_meta={'elastic_protocol': PROTOCOL, 'genesis': self.genesis,
                            'denominator': denominator,
                            'causal_frontier': self.journal.frontiers()[:256]})
            wire = await asyncio.to_thread(pack_event, patch, self.self_id,
                                           self.signer, public_key=self.event_public)
            if max_wire_bytes is not None and len(wire) > max_wire_bytes:
                raise PatchError('outgoing elastic event exceeds --max-patch-mb')
            # Do not allow other local seals to allocate a sequence until this
            # event has been both durably appended and applied. This protects
            # direct callers that do not have the GUI trainer's commit_lock.
            if not await self.ingest_responsive(wire):
                raise PatchError('new local update had duplicate sequence')
            return wire

    def replay(self):
        """Restore applied base from immutable --state-base plus durable update log."""
        import time
        self.applied.replaying=True
        seen=0
        last_report=time.monotonic()
        try:
            for wire,weight in self.journal.events_with_weights():
                info,parts = self._check(wire)
                info=replace(info,mix_weight=weight)
                if (info.origin,info.seq) in self.applied:
                    raise PatchError('duplicate journal event')
                self._apply_checked(info,parts)
                seen += 1
                # A large cold restart is expensive: show truthful progress in
                # the GUI log rather than appearing permanently unresponsive.
                now=time.monotonic()
                if now-last_report >= 5.0:
                    print(f'KCIA RESUME replaying signed history: {seen} events applied',flush=True)
                    last_report=now
            if seen:
                print(f'KCIA RESUME restored {seen} durable signed updates',flush=True)
        finally:
            self.applied.replaying=False

    def replay_suffix(self, rowid: int):
        """Verify and apply ONLY signed events after a locally verified base."""
        import time
        self.applied.replaying = True
        seen = 0
        start = time.monotonic()
        try:
            for wire,weight in self.journal.events_with_weights(rowid):
                info, parts = self._check(wire)
                info=replace(info,mix_weight=weight)
                self._apply_checked(info, parts)
                seen += 1
        finally:
            self.applied.replaying = False
        print(f'KCIA FAST RESUME cached base + {seen} signed suffix updates '
              f'in {time.monotonic()-start:.2f}s', flush=True)
        return seen

    def reset_factors(self):
        with self.adapter.lock,torch.no_grad():
            for g in self.adapter.groups:
                from .relora import _refresh_spec
                _refresh_spec(g.overlay.local)
