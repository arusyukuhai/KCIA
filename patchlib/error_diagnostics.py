"""Lightweight persistent diagnostics, never the original exception graph."""
from .core import PatchError
from .elastic_control_v110 import HandshakeError


def detached_error(exc: BaseException) -> Exception:
    """Preserve routing categories, but not args, traceback or chained causes.

    Construct only known simple exception classes. Arbitrary exception subclasses
    may require structured arguments or retain entire request/response objects.
    The original exception remains untouched for the immediate logging/raise path.
    """
    message = str(exc)[:4096]
    for cls in (HandshakeError, PatchError, TimeoutError, ConnectionError,
                OSError, ValueError, TypeError, RuntimeError):
        if isinstance(exc, cls):
            if type(exc) is not cls and cls not in (HandshakeError, PatchError):
                message = f'{type(exc).__name__}: {message}'
            return cls(message)
    return RuntimeError(f'{type(exc).__name__}: {message}')
