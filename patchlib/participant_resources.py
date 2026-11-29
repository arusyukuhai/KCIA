"""Per-worker cooperative resource protection, not an OS security sandbox.

Limits apply to the local trainer, never to the GUI or other applications.
RAM checks occur at step boundaries; CUDA/MPS allocator fractions apply where
supported; the journal already has a separate enforced disk cap/reserve.
"""
from __future__ import annotations

import math
import os

_MIB = 1024 ** 2
from dataclasses import dataclass


class ResourceBudgetExceeded(RuntimeError):
    pass


@dataclass
class ResourcePolicy:
    max_cpu_threads: int = 4
    max_memory_gib: float = 0.0  # 0: auto from available physical memory
    gpu_memory_fraction: float = 0.8
    max_training_minutes: float = 0.0  # legacy compatibility field; never stops training

    def __post_init__(self):
        if type(self.max_cpu_threads) is not int or not 1 <= self.max_cpu_threads <= 64:
            raise ValueError('max_cpu_threads must be 1..64')
        for name in ('max_memory_gib','gpu_memory_fraction','max_training_minutes'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(name + ' must be a finite number')
        if not 0 <= self.max_memory_gib <= 1024:
            raise ValueError('max_memory_gib must be 0..1024')
        if not 0.1 <= self.gpu_memory_fraction <= 0.95:
            raise ValueError('gpu_memory_fraction must be 0.1..0.95')
        if not 0 <= self.max_training_minutes <= 100000:
            raise ValueError('max_training_minutes must be 0..100000')


class ResourceGuard:
    def __init__(self, policy: ResourcePolicy, *, process=None, memory=None, gpu=None):
        self.policy=policy
        self.training_seconds=0.
        self._process=process
        self._memory=memory
        # Injected memory probes in tests/simulations must not be mixed with
        # unrelated real container cgroups. Live workers use psutil instead.
        self._cgroup_probe=(memory is None)
        self._gpu=gpu
        self.max_rss_bytes=0
        self.applied=False
        self.effective_cpu_threads=policy.max_cpu_threads
        # v150.26: a post-load recalibration is legitimate. Repeatedly
        # ratcheting this limit *during* an RSS-pressure hold can chase a
        # real memory leak all the way to the host/cgroup OOM killer.
        self._auto_budget_frozen=False

    def configure(self, *, device: str = 'cpu', torch_module=None):
        if self.applied:
            return
        if torch_module is None:
            import torch as torch_module
        # The GUI may set a *stricter* worker limit in its environment.
        # Never raise the child thread count above that explicit protection.
        effective=self.policy.max_cpu_threads
        worker_max=os.environ.get('KCIA_WORKER_THREADS','')
        if worker_max.isdigit() and int(worker_max)>0:
            effective=min(effective,int(worker_max))
        self.effective_cpu_threads=effective
        torch_module.set_num_threads(effective)
        gpu_backend = None
        if device.startswith('cuda'):
            gpu_backend = getattr(torch_module,'cuda',None)
        elif device.startswith('mps'):
            gpu_backend = getattr(torch_module,'mps',None)
        if gpu_backend is not None and hasattr(gpu_backend,'set_per_process_memory_fraction'):
            if device.startswith('cuda:'):
                gpu_backend.set_per_process_memory_fraction(self.policy.gpu_memory_fraction, device=device)
            else:
                gpu_backend.set_per_process_memory_fraction(self.policy.gpu_memory_fraction)
        if self._process is None or self._memory is None:
            try:
                import psutil
                if self._process is None: self._process=psutil.Process(os.getpid())
                if self._memory is None: self._memory=psutil.virtual_memory
            except ImportError as exc:
                # Both automatic and explicit memory ceilings require RSS
                # readings. Silently continuing without psutil would claim
                # RAM protection while running with NO memory limit at all.
                if self._process is None or (self.policy.max_memory_gib == 0 and self._memory is None):
                    raise ResourceBudgetExceeded(
                        'RAM resource monitoring unavailable: install psutil') from exc
        if self._process is None or not callable(getattr(self._process, 'memory_info', None)):
            raise ResourceBudgetExceeded('RAM resource monitoring unavailable: missing process RSS reader')
        if self.policy.max_memory_gib:
            self.max_rss_bytes=int(self.policy.max_memory_gib*1024**3)
        elif self._process is not None and self._memory is not None:
            # Limit NEW consumption to 75% of currently available RAM. Respect
            # an overall 80%-of-total ceiling to keep the host responsive.
            vm=self._memory()
            baseline=int(self._process.memory_info().rss)
            # In containers psutil reports HOST memory, not the cgroup limit.
            # Budget only the tighter host/cgroup available headroom.
            available=self._available_bytes()
            if available is None:
                available=int(vm.available)
            self.max_rss_bytes=max(baseline, min(
                baseline + int(available*.75), int(vm.total*.80)))
        if self.max_rss_bytes <= 0:
            raise ResourceBudgetExceeded('RAM resource protection could not determine a safe limit')
        self.applied=True

    def _available_bytes(self):
        """Real host AND cgroup headroom. Never confuse host RAM with Colab quota."""
        if self._memory is None:
            return None
        try:
            vm = self._memory()
            available = max(0, int(vm.available))
            # Containers need the tighter memory cgroup headroom. On macOS
            # this helper returns None and psutil's host reading is used.
            from .large_event_budget_v15020 import _cgroup_available_bytes
            group = _cgroup_available_bytes() if self._cgroup_probe else None
            if group is not None:
                available = min(available, group)
            return available
        except (OSError, ValueError, AttributeError):
            return None

    def refresh_auto_budget(self):
        """Re-evaluate AUTO RSS after model loading, if real RAM headroom exists.

        The original ceiling was frozen *before* HF model loading. This can
        reject a healthy process after a normal lazy allocation. Explicit
        user limits are NEVER raised here; nor is memory overcommit allowed
        when the OS/cgroup is already low on available memory.
        """
        if (not self.applied or self.policy.max_memory_gib or
                self._memory is None or self._auto_budget_frozen):
            return False
        try:
            vm = self._memory()
            rss = int(self._process.memory_info().rss)
            available = self._available_bytes()
            total = int(vm.total)
            reserve = max(256 * _MIB, int(total * .06))
            if available is None or available <= reserve * 2:
                return False
            # Only spend a fraction of *currently available* RAM, reserving
            # space for the OS and other applications. This is not a promise
            # that the allocated memory will remain free later.
            candidate = min(rss + (available - reserve) // 2, int(total * .92))
            if candidate > self.max_rss_bytes:
                self.max_rss_bytes = candidate
                return True
        except (OSError, ValueError, AttributeError):
            return False
        return False

    def freeze_auto_budget(self):
        """Freeze the post-model-load ceiling; only an explicit new policy may change it.

        RSS pressure may still reclaim caches or HOLD local training; it must
        not automatically normalize an indefinitely increasing RSS value.
        """
        if self.applied:
            self._auto_budget_frozen=True

    def allows_optional_capture(self, bytes_to_clone: int) -> bool:
        """Preflight an OPTIONAL optimizer snapshot, not signed durable events.

        Capturing immutable CPU optimizer tensors briefly duplicates memory.
        If this does not fit, skip this checkpoint; the last checkpoint and
        verified journal remain intact for eventual recovery.
        """
        if type(bytes_to_clone) is not int or bytes_to_clone < 0:
            raise ValueError('invalid optional capture size')
        if self._process is None or not self.applied:
            return False
        # Include in-flight serialization and Python allocator overhead.
        demand = bytes_to_clone + bytes_to_clone // 2 + 32 * _MIB
        rss = int(self._process.memory_info().rss)
        if rss + demand > self.max_rss_bytes:
            return False
        available = self._available_bytes()
        if available is not None and available < demand + 128 * _MIB:
            return False
        return True

    def critically_low(self) -> bool:
        """Only fail closed when OS/cgroup exhaustion is imminent."""
        available = self._available_bytes()
        if available is None:
            return False
        try:
            total = int(self._memory().total)
        except (OSError, ValueError, AttributeError):
            total = 0
        if total < 1024**3:  # also accommodates tiny injected test environments
            reserve = max(1,total//50)
        else:
            reserve = max(128 * _MIB, min(512 * _MIB, total // 50))
        return available < reserve

    def observe_step(self, elapsed_seconds: float):
        if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError('invalid local compute duration')
        self.training_seconds+=elapsed_seconds

    def check(self):
        # Time quota deliberately removed: resource protection remains memory/disk based.
        # Old GUI preferences or CLI values must never silently halt an active run.
        if self.max_rss_bytes and self._process is not None:
            # A manually configured cap may exceed a container's ACTUAL RAM.
            # Detect an imminent cgroup/host OOM even below that cap.
            if self.critically_low():
                raise ResourceBudgetExceeded('trainer host/cgroup available RAM critically low')
            rss=self._process.memory_info().rss
            if rss > self.max_rss_bytes:
                raise ResourceBudgetExceeded('trainer RSS budget reached: %.2f GiB > %.2f GiB' %
                    (rss/1024**3,self.max_rss_bytes/1024**3))
