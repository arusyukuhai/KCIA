"""Local-only, rate-limited training samples for the desktop graph.

No P2P packets, remote peer identifiers, datasets or model tensors are logged.
Each process owns a new file; partial last lines are ignored by the reader.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from .objective_metrics_v107 import OBJECTIVE_FIELDS


def _safe_diagnostic(value, *, default: float = 0.0) -> float:
    """Make auxiliary gauges JSON-safe; do not alter signed training data."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


# v150.29: bounded, downsampled long-term chart archive.  The signed training
# journal is unrelated and is NEVER altered by this disposable telemetry path.
_ARCHIVE_FIELDS = ('steps', 'elapsed_s', 'wall_time_epoch', 'state', 'loss',
                   'accuracy', 'pt_accuracy', 'sft_accuracy',
                   'sft_preference_accuracy', 'ppo_reference_match',
                   'ppo_reward', 'ppo_kl', 'ppo_critic_loss', *OBJECTIVE_FIELDS)
_ARCHIVE_POINTS = 4096
# Distinguish cooperative resource holds from user-requested pause. The
# WebView must not represent a healthy but paused peer as actively training.
_TELEMETRY_STATES = frozenset((
    'training','waiting','paused','done','disk-pressure','rss-pressure',
    'snapshot-sync','journal-pressure','swarm-paused','mps-pressure',
    'numeric-pressure'))


def _archive_path(path: Path) -> Path:
    return path.with_name(path.name + '.archive.jsonl')


def _archive_key(row: dict) -> tuple[float, int]:
    return float(row['elapsed_s']), int(row['steps'])


def _archive_record(raw: bytes) -> dict | None:
    try:
        item = json.loads(raw)
        if (type(item) is not dict or type(item.get('steps')) is not int or
                type(item.get('elapsed_s')) not in (int, float) or
                not math.isfinite(float(item['elapsed_s'])) or
                item.get('state') not in _TELEMETRY_STATES):
            return None
        # A damaged diagnostic value must not poison the next archive rewrite
        # (allow_nan=False) or leak non-finite numbers into WebView JSON.
        result = {key: item[key] for key in ('steps', 'elapsed_s', 'state')}
        for key in _ARCHIVE_FIELDS:
            if key in result or key not in item:
                continue
            value = item[key]
            if value is None:
                result[key] = None
            elif type(value) in (int, float) and math.isfinite(float(value)):
                result[key] = value
        return result
    except (ValueError, UnicodeError, TypeError, OverflowError):
        return None


def _condense_archive(rows: list[dict], limit: int = _ARCHIVE_POINTS) -> list[dict]:
    """Preserve beginning/end and representative loss/accuracy extrema.

    This is a graph sketch, not a full lossless telemetry export. Space remains
    O(limit), even if the trainer runs for months.
    """
    if len(rows) <= limit:
        return rows
    bins = max(1, limit // 6)
    selected = {0, len(rows) - 1}
    for b in range(bins):
        lo = b * len(rows) // bins
        hi = (b + 1) * len(rows) // bins
        if lo >= hi:
            continue
        selected.update((lo, hi - 1))
        for name in ('loss', 'accuracy'):
            candidates = [(i, rows[i].get(name)) for i in range(lo, hi)]
            candidates = [(i, float(v)) for i, v in candidates
                          if isinstance(v, (int, float)) and math.isfinite(float(v))]
            if candidates:
                selected.add(min(candidates, key=lambda x: x[1])[0])
                selected.add(max(candidates, key=lambda x: x[1])[0])
    return [rows[i] for i in sorted(selected)]


def _bounded_records(source, *, end=None):
    """Read complete JSONL records without allocating a corrupt giant line."""
    while end is None or source.tell() < end:
        raw = source.readline(16384)
        if not raw:
            break
        if raw.endswith(b'\n'):
            if end is None or source.tell() <= end:
                yield raw
            continue
        # Consume the rest of an oversized or torn record in bounded chunks.
        while raw and not raw.endswith(b'\n'):
            raw = source.readline(16384)


def _archive_discarded(path: Path, old_size: int, keep_start: int) -> None:
    """Commit the historical sketch BEFORE replacing the bounded live tail.

    Retrying after a crash is idempotent: overlap is excluded by the final
    archived (elapsed, steps) cursor. An archive-write error prevents trimming.
    """
    archive = _archive_path(path)
    rows: list[dict] = []
    if archive.is_symlink():
        raise OSError('refusing symlinked graph archive')
    if archive.is_file():
        with archive.open('rb') as source:
            for raw in _bounded_records(source):
                obj = _archive_record(raw)
                if obj is not None:
                    rows.append(obj)
                    if len(rows) >= _ARCHIVE_POINTS * 2:
                        rows = _condense_archive(rows)
    last_key = _archive_key(rows[-1]) if rows else (-float('inf'), -1)
    with path.open('rb') as source:
        for raw in _bounded_records(source, end=keep_start):
            obj = _archive_record(raw)
            if obj is None or _archive_key(obj) <= last_key:
                continue
            rows.append(obj)
            if len(rows) >= _ARCHIVE_POINTS * 2:
                rows = _condense_archive(rows)
    rows = _condense_archive(rows)
    part = archive.with_name(archive.name + '.' + os.urandom(8).hex() + '.part')
    try:
        with part.open('xb') as out:
            os.chmod(part, 0o600)
            for item in rows:
                out.write(json.dumps(item, separators=(',', ':'), allow_nan=False).encode('utf8') + b'\n')
            out.flush()
            os.fsync(out.fileno())
        os.replace(part, archive)
    finally:
        part.unlink(missing_ok=True)


class LocalTelemetry:
    MAX_LOG_BYTES = 16 * 1024 * 1024
    KEEP_LOG_BYTES = 8 * 1024 * 1024

    def _trim(self):
        """Bound disposable chart data, preserving chronological suffix.

        Atomic replacement is safe for the WebView reader; reconnect writer
        to the new inode. Never touch a shared source or signed journal.
        """
        if self.file is None or self.path is None or self.path.is_symlink():
            return
        self.file.flush()
        if self.path.stat().st_size <= self.MAX_LOG_BYTES:
            return
        old_size = self.path.stat().st_size
        # Keep at least one whole current sample even when a custom/very
        # small KEEP_LOG_BYTES is smaller than a single JSONL record.  The
        # old implementation could rotate to an EMPTY file, making the GUI
        # claim training had no progress despite a living writer.
        retained = min(self.MAX_LOG_BYTES, max(self.KEEP_LOG_BYTES, 16 * 1024))
        with self.path.open("rb") as src:
            offset = max(0, old_size - retained)
            src.seek(offset, os.SEEK_SET)
            if offset:
                src.seek(offset - 1)
                if src.read(1) != b'\n':
                    # Discard the entire partial record, not just its first chunk.
                    while True:
                        raw = src.readline(16384)
                        if not raw or raw.endswith(b'\n'):
                            break
            keep_start = src.tell()
            tail = src.read(retained)
        # Do not silently lose the oldest graph when the 16 MiB live log rolls.
        _archive_discarded(self.path, old_size, keep_start)
        part = self.path.with_name(self.path.name + "." + os.urandom(8).hex() + ".part")
        try:
            with part.open("xb") as output:
                output.write(tail)
                output.flush()
                os.fsync(output.fileno())
            os.replace(part, self.path)
            self.file.close()
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0))
            self.file = os.fdopen(fd, "a", encoding="utf8", buffering=1)
        finally:
            part.unlink(missing_ok=True)

    def __init__(self, path: Path | None, *, sample_seconds: float = 1.0,
                 append: bool = False):
        self.path = Path(path) if path is not None else None
        self.sample_seconds = sample_seconds
        self.started = time.monotonic()
        self.last_written = -float('inf')
        self.last_step_time = self.started
        self.last_step = 0
        self.file = None
        self.elapsed_offset = 0.0
        self.steps_offset = 0
        if self.path is not None:
            if append and self.path.is_file():
                # Single-writer ownership is enforced by the model profile's
                # journal lock. Retain *all* earlier sessions without loading
                # unbounded history into memory.
                # A crashed writer can leave an incomplete tail. Discard just
                # that malformed line so subsequent appends remain parseable.
                with os.fdopen(os.open(self.path,os.O_RDWR|getattr(os,'O_NOFOLLOW',0)), 'r+b') as fh:
                    fh.seek(0, os.SEEK_END)
                    end=fh.tell()
                    if end:
                        fh.seek(end-1)
                        if fh.read(1)!=b'\n':
                            cursor=end
                            while cursor:
                                pos=max(0,cursor-16384)
                                fh.seek(pos)
                                cut=fh.read(cursor-pos).rfind(b'\n')
                                if cut>=0:
                                    fh.truncate(pos+cut+1)
                                    break
                                cursor=pos
                            else:
                                fh.truncate(0)
                old = recent_samples(self.path, max_samples=1)
                if old:
                    prev = old[-1]
                    self.steps_offset = max(0, int(prev['steps']) + 1)
                    gap = max(.001, min(31_536_000., time.time() -
                                float(prev.get('wall_time_epoch',time.time()))))
                    self.elapsed_offset = max(0., float(prev['elapsed_s'])) + gap
            # Preserve the unique-create contract for callers that did not
            # explicitly opt into process-restart persistence.
            flags=os.O_WRONLY|os.O_CREAT|(os.O_APPEND if append else os.O_EXCL)|getattr(os,'O_NOFOLLOW',0)
            fd=os.open(self.path,flags,0o600)
            self.file=os.fdopen(fd,'a' if append else 'w',encoding='utf8',buffering=1)

    def record(self, *, steps: int, loss: float, emitted: int,
               inbound_applied: int, inbox: int, channels: int, state: str = 'training',
               force: bool = False, verify_ms: float = 0., apply_ms: float = 0.,
               inbound_duplicates: int = 0, push_mib: float = 0., repair_mib: float = 0.,
               lock_wait_ms: float = 0.,
               journal_ms: float = 0., weight_apply_ms: float = 0.,
               local_seal_ms: float = 0., working_save_ms: float = 0.,
               local_lock_ms: float = 0., local_export_ms: float = 0.,
               local_verify_ms: float = 0., local_journal_ms: float = 0.,
               local_apply_ms: float = 0., publish_steps: int = 4,
               aggregation_events: int = 0, aggregation_batches: int = 0,
               aggregation_saved_mib: float = 0., accuracy: float | None = None,
               pt_accuracy: float | None = None, sft_accuracy: float | None = None,
               sft_preference_accuracy: float | None = None,
               ppo_reference_match: float | None = None,
               ppo_reward: float | None = None, ppo_kl: float | None = None,
               ppo_critic_loss: float | None = None,
               peer_id: str | None = None, connected_peers: list[str] | None = None,
               membership_count: int | None = None,
               bandit_trials: int = 0, bandit_gain_per_1000: float | None = None,
               bandit_signed_mib_per_step: float | None = None,
               bandit_net_utility: float | None = None,
               context_configured_tokens: int | None = None,
               context_effective_tokens: int | None = None,
               context_batch_tokens: int | None = None,
               context_valid_tokens: int | None = None,
               objective_metrics: dict | None = None):
        if self.file is None:
            return False
        now = time.monotonic()
        if not force and now - self.last_written < self.sample_seconds:
            return False
        dt = now - self.last_step_time
        speed = max(0., (steps - self.last_step) / dt) if dt > 0 else 0.
        self.last_step_time, self.last_step = now, steps
        self.last_written = now
        value = _safe_diagnostic(loss, default=float('nan'))
        from .objective_metrics_v107 import finite_metric
        item = dict(accuracy=finite_metric(accuracy,minimum=0.,maximum=1.),
                    pt_accuracy=finite_metric(pt_accuracy,minimum=0.,maximum=1.),
                    sft_accuracy=finite_metric(sft_accuracy,minimum=0.,maximum=1.),
                    sft_preference_accuracy=finite_metric(sft_preference_accuracy,minimum=0.,maximum=1.),
                    ppo_reference_match=finite_metric(ppo_reference_match,minimum=0.,maximum=1.),
                    ppo_reward=finite_metric(ppo_reward),
                    ppo_kl=finite_metric(ppo_kl,minimum=0.),
                    ppo_critic_loss=finite_metric(ppo_critic_loss,minimum=0.),
                    peer_id=peer_id, connected_peers=(connected_peers or [])[:8],
                    membership_count=(int(membership_count) if membership_count is not None else None),
                    context_configured_tokens=(int(context_configured_tokens)
                        if context_configured_tokens is not None else None),
                    context_effective_tokens=(int(context_effective_tokens)
                        if context_effective_tokens is not None else None),
                    context_batch_tokens=(int(context_batch_tokens)
                        if context_batch_tokens is not None else None),
                    context_valid_tokens=(int(context_valid_tokens)
                        if context_valid_tokens is not None else None),
                    wall_time_epoch=round(time.time(),3),
                    elapsed_s=round(self.elapsed_offset+now-self.started,3),
                    steps=self.steps_offset+int(steps),
                    loss=value if math.isfinite(value) else None,
                    steps_per_s=round(speed, 4), emitted=int(emitted),
                    inbound_applied=int(inbound_applied), inbox=int(inbox),
                    channels=int(channels), state=state,
                    verify_ms=round(_safe_diagnostic(verify_ms), 2),
                    apply_ms=round(_safe_diagnostic(apply_ms), 2),
                    inbound_duplicates=int(inbound_duplicates),
                    push_mib=round(_safe_diagnostic(push_mib), 2),
                    repair_mib=round(_safe_diagnostic(repair_mib), 2),
                    lock_wait_ms=round(_safe_diagnostic(lock_wait_ms), 2),
                    journal_ms=round(_safe_diagnostic(journal_ms), 2),
                    weight_apply_ms=round(_safe_diagnostic(weight_apply_ms), 2),
                    local_seal_ms=round(_safe_diagnostic(local_seal_ms), 2),
                    local_lock_ms=round(_safe_diagnostic(local_lock_ms), 2),
                    local_export_ms=round(_safe_diagnostic(local_export_ms), 2),
                    local_verify_ms=round(_safe_diagnostic(local_verify_ms), 2),
                    local_journal_ms=round(_safe_diagnostic(local_journal_ms), 2),
                    local_apply_ms=round(_safe_diagnostic(local_apply_ms), 2),
                    working_save_ms=round(_safe_diagnostic(working_save_ms), 2),
                    publish_steps=int(publish_steps),
                    bandit_trials=max(0,int(bandit_trials)),
                    bandit_gain_per_1000=finite_metric(bandit_gain_per_1000),
                    bandit_signed_mib_per_step=finite_metric(bandit_signed_mib_per_step,minimum=0.),
                    bandit_net_utility=finite_metric(bandit_net_utility),
                    aggregation_events=int(aggregation_events),
                    aggregation_batches=int(aggregation_batches),
                    aggregation_saved_mib=round(_safe_diagnostic(aggregation_saved_mib),2))
        item['trainer_pid'] = os.getpid()
        for key in OBJECTIVE_FIELDS:
            if objective_metrics is not None and key in objective_metrics:
                item[key] = finite_metric(objective_metrics[key])
        # v15043: the legacy telemetry record was ~1 KiB even when every
        # optional gauge was absent or zero.  Sparse JSONL reduces local
        # disk writes without changing signed events or graph semantics.
        # Keep essential zero-valued counters and real 0.0 loss/accuracy.
        required = frozenset(('wall_time_epoch','elapsed_s','steps','loss',
                              'steps_per_s','emitted','inbound_applied','inbox',
                              'channels','state','publish_steps',
                              'accuracy','pt_accuracy','sft_accuracy',
                              'sft_preference_accuracy','ppo_reference_match',
                              'ppo_reward','ppo_kl','ppo_critic_loss'))
        # Keep zero diagnostics (including sanitized invalid inputs) for
        # backwards-compatible programmatic readers; omit only absent data.
        item = {key: val for key, val in item.items()
                if key in required or (val is not None and val != [])}
        try:
            self.file.write(json.dumps(item, separators=(',', ':'), allow_nan=False) + '\n')
            self._trim()
        except OSError:
            # The visual monitor is best-effort. Disk trouble must not abort
            # the trainer or corrupt the signed training event journal.
            try:
                self.file.close()
            except OSError:
                pass
            self.file = None
            return False
        return True

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


def recent_samples(path: Path | None, *, max_samples: int = 320,
                   max_bytes: int = 160 * 1024) -> list[dict]:
    if path is None or not Path(path).is_file():
        return []
    try:
        with Path(path).open('rb') as source:
            return _recent_from_file(source, max_samples=max_samples, max_bytes=max_bytes)
    except OSError:
        return []


def _recent_from_file(source, *, max_samples, max_bytes, length=None):
    if type(max_bytes) is not int or max_bytes <= 0:
        return []
    if length is None:
        source.seek(0, os.SEEK_END)
        length = source.tell()
    start = max(0, length - max_bytes)
    source.seek(max(0, start - 1))
    boundary = not start or source.read(1) == b'\n'
    content = source.read(length - start)
    lines = content.split(b'\n')
    if not boundary:
        lines = lines[1:]
    # The last split item is either a trailing empty entry (complete JSONL)
    # or an unfinished record. Any complete but malformed entries immediately
    # before it must not hide the last *valid* graph sample. In particular,
    # history_samples(max_samples=1) needs to survive torn writes and crashes.
    if type(max_samples) is not int or max_samples <= 0:
        return []
    lines = lines[:-1]
    output = []
    for raw in reversed(lines):
        if not raw:
            continue
        try:
            item = json.loads(raw, parse_constant=lambda _: None)
            if (type(item) is dict and type(item.get('steps')) is int and
                    type(item.get('elapsed_s')) in (float, int) and
                    math.isfinite(item['elapsed_s']) and
                    item.get('state') in _TELEMETRY_STATES):
                output.append(item)
                if len(output) >= max_samples:
                    break
        except (ValueError, UnicodeError, TypeError, OverflowError):
            continue
    output.reverse()
    return output


ALLOWED_HISTORY_WINDOWS = frozenset((0, 300, 1800, 7200, 21600, 86400, 604800))


def _history_samples_file(path: Path | None, *, window_seconds: int = 1800,
                    max_points: int = 420) -> list[dict]:
    """Bounded-I/O plotting for a growing, single-writer JSONL run.

    Binary search by elapsed monotonic seconds, then sample positions across
    the on-disk interval. Number of reads and JSON decodes is O(max_points +
    log(file_bytes)), not O(total training updates). Latest point is preserved.
    This is a graph *preview*, not a lossless export or aggregate statistic.
    """
    if type(window_seconds) is not int or window_seconds not in ALLOWED_HISTORY_WINDOWS:
        raise ValueError('unsupported history period')
    if type(max_points) is not int or not 32 <= max_points <= 2400:
        raise ValueError('invalid history point budget')
    if path is None or not Path(path).is_file():
        return []
    def row_at(f, offset: int, size: int):
        if offset >= size:
            return None, size
        # Skip partial records when seeking into the middle of a JSONL line.
        f.seek(max(0, offset - 1))
        if offset and f.read(1) != b'\n':
            f.readline(16384)
        start=f.tell()
        if start >= size:
            return None, start
        raw=f.readline(16384)
        if not raw.endswith(b'\n') or len(raw) >= 16384 or f.tell() > size:
            return None, start
        try:
            item=json.loads(raw, parse_constant=lambda _: None)
            if (type(item) is dict and type(item.get('steps')) is int and
                type(item.get('elapsed_s')) in (int,float) and
                math.isfinite(float(item['elapsed_s'])) and
                item.get('state') in _TELEMETRY_STATES):
                return item,start
        except (ValueError, UnicodeError, TypeError, OverflowError):
            pass
        return None,start
    try:
        with Path(path).open('rb') as f:
            f.seek(0, os.SEEK_END)
            size=f.tell()
            if not size:return []
            # Last complete line (the writer can be appending a partial line).
            latest=_recent_from_file(f, max_samples=1, max_bytes=16384, length=size)
            if not latest:return []
            last=latest[-1]
            target=(float(last['elapsed_s'])-window_seconds) if window_seconds else -float('inf')
            begin=0
            if window_seconds:
                lo,hi=0,size
                for _ in range(40):
                    if hi-lo <= 4096:break
                    mid=(lo+hi)//2
                    sample,pos=row_at(f,mid,size)
                    if sample is None:hi=mid
                    elif float(sample['elapsed_s']) < target:lo=pos+1
                    else:hi=mid
                begin=max(0,lo-16384)
                # Binary search gives a vicinity; scan the bounded 20KiB
                # local region to find the first sample >= requested cutoff.
                f.seek(begin)
                if begin:f.readline(16384)
                for _ in range(128):
                    at=f.tell()
                    if at>=size:break
                    raw=f.readline(16384)
                    if not raw.endswith(b'\n'):break
                    try:
                        obj=json.loads(raw)
                        if (type(obj) is dict and
                                float(obj.get('elapsed_s',-1))>=target):
                            begin=at;break
                    except (ValueError,TypeError,OverflowError):pass
            # Equal-byte-position stratified sampling: caps disk I/O even
            # after months of telemetry and preserves the final exact value.
            samples=[];seen=set()
            width=max(0,size-begin)
            for i in range(max_points-1):
                offset=begin+(width*i)//max(1,max_points-1)
                item,position=row_at(f,offset,size)
                if item is None or position in seen or float(item['elapsed_s'])<target:
                    continue
                seen.add(position)
                samples.append(item)
            # The exact most-recent measurement is always included.
            if (not samples or (samples[-1].get('elapsed_s'),samples[-1].get('steps'))
                    != (last['elapsed_s'],last['steps'])):
                samples.append(last)
            return sorted(samples,key=lambda o:(o['elapsed_s'],o['steps']))
    except (OSError,ValueError):
        return []


def history_samples(path: Path | None, *, window_seconds: int = 1800,
                    max_points: int = 420) -> list[dict]:
    """Whole-run preview across archived old measurements and the live tail.

    Both files have independent bounded storage; this only reads the local
    archive (<=4096 rows) and stratified live JSONL samples, never the journal.
    """
    if type(window_seconds) is not int or window_seconds not in ALLOWED_HISTORY_WINDOWS:
        raise ValueError('unsupported history period')
    if type(max_points) is not int or not 32 <= max_points <= 2400:
        raise ValueError('invalid history point budget')
    live = _history_samples_file(path, window_seconds=window_seconds,
                                 max_points=max_points)
    if path is None:
        return live
    archive = _archive_path(Path(path))
    if not archive.is_file() or archive.is_symlink():
        return live
    old = []
    try:
        with archive.open('rb') as source:
            for raw in _bounded_records(source):
                obj = _archive_record(raw)
                if obj is not None:
                    old.append(obj)
                    if len(old) > _ARCHIVE_POINTS * 2:
                        old = _condense_archive(old)
    except OSError:
        return live
    if not old:
        return live
    latest = live[-1] if live else old[-1]
    cutoff = float(latest['elapsed_s']) - window_seconds if window_seconds else -float('inf')
    combined = []
    seen = set()
    for row in live + old:
        key = _archive_key(row)
        if key in seen or float(row['elapsed_s']) < cutoff:
            continue
        seen.add(key)
        combined.append(row)
    combined.sort(key=_archive_key)
    if len(combined) <= max_points:
        return combined
    return [combined[i * (len(combined) - 1) // (max_points - 1)]
            for i in range(max_points)]
