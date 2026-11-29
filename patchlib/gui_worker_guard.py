"""Stop a GUI-owned training process if its owner abruptly disappears.

Standalone CLI training has no KCIA_GUI_PARENT_PID, so it is unaffected.
The trainer installs its existing SIGTERM handler later during startup; when
that handler is present, this requests its normal graceful shutdown.
"""
from __future__ import annotations
import os
import signal
import sys
import threading

_windows_stop = threading.Event()

def bind_windows_shutdown(loop, shutdown):
    if os.name != 'nt' or not _windows_guard_active:return
    async def watch():
        import asyncio
        while not shutdown.is_set():
            if _windows_stop.is_set():
                shutdown.set();return
            await asyncio.sleep(.2)
    return loop.create_task(watch(),name='kcia-windows-stop')

_windows_guard_active=False


def enable_gui_parent_watchdog(*, interval: float = 2.0) -> bool:
    raw = os.environ.pop('KCIA_GUI_PARENT_PID', None)
    if not raw:
        return False
    try:
        expected = int(raw)
    except (TypeError, ValueError):
        raise SystemExit('Invalid GUI parent PID; refusing unattended training')
    if expected <= 1 or os.getppid() != expected:
        raise SystemExit('KCIA GUI owner already stopped; refusing unattended training')

    if os.name == 'nt':
        global _windows_guard_active
        import psutil
        from pathlib import Path
        parent=psutil.Process(expected)
        stopfile=os.environ.pop('KCIA_GUI_STOP_FILE', '')
        if not stopfile:raise SystemExit('missing GUI graceful stop channel')
        _windows_guard_active=True
        def monitor_windows():
            import time
            while not _windows_stop.is_set():
                if not parent.is_running() or Path(stopfile).exists():
                    _windows_stop.set();return
                time.sleep(interval)
        threading.Thread(target=monitor_windows,daemon=True,name='KCIAGUIParentWatchdog').start()
        return True

    def monitor():
        import time
        while True:
            time.sleep(interval)
            if os.getppid() == expected:
                continue
            print('[KCIA] GUI owner disappeared; requesting training shutdown',
                  file=sys.stderr, flush=True)
            os.kill(os.getpid(), signal.SIGTERM)
            return

    threading.Thread(target=monitor, daemon=True, name='KCIAGUIParentWatchdog').start()
    return True
