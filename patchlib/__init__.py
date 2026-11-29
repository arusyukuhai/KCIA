"""Architecture-neutral parameter adaptation and P2P patch exchange."""
# The PyTorch MPS fallback must be enabled *before* torch is imported.
# Keep explicit user settings intact. This is local-only, never signed state.
import os as _os
import sys as _sys
if _sys.platform == 'darwin':
    _os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
from .core import UniversalAdapter, encode_patch, decode_patch, PatchError
