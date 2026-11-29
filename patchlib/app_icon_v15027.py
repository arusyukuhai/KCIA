"""KCIA's native macOS application icon, from the symbol in web/assets/kcia.svg.

The source SVG's three symbol paths are reproduced without the wordmark.
No external image/font downloads, no modification to a signed .app bundle.
"""
from __future__ import annotations

from pathlib import Path
import base64
import sys

ICON_ROOT = Path(__file__).resolve().parent.parent / 'web' / 'assets'


def favicon_link() -> str:
    """Self-contained asset; works in pywebview HTML and loopback origins."""
    data = (ICON_ROOT / 'kcia-icon.svg').read_bytes()
    encoded = base64.b64encode(data).decode('ascii')
    return '<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,' + encoded + '">'


def install_macos_dock_icon(path: Path | None = None) -> bool:
    """Schedule AppKit's Dock image setter on Cocoa's main runloop.

    Returns False when Cocoa bindings are absent. This is cosmetic only: a
    missing optional PyObjC package must never prevent the training GUI.
    """
    if sys.platform != 'darwin':
        return False
    target = Path(path) if path is not None else ICON_ROOT / 'kcia-icon.png'
    if not target.is_file():
        return False
    try:
        import AppKit
        from PyObjCTools import AppHelper
    except ImportError:
        return False

    def apply():
        image = AppKit.NSImage.alloc().initWithContentsOfFile_(str(target))
        if image is not None:
            AppKit.NSApplication.sharedApplication().setApplicationIconImage_(image)

    AppHelper.callAfter(apply)
    return True


def register_native_icon(window) -> bool:
    """Register after-load to avoid a premature NSApplication/renderer reset."""
    if sys.platform != 'darwin':
        return False
    event = getattr(getattr(window, 'events', None), 'loaded', None)
    if event is None:
        return install_macos_dock_icon()
    event += install_macos_dock_icon
    return True
