"""Method C package for SIFT/ORB -> Graph -> GAT -> Shared DQN baseline."""

import sys
from types import ModuleType

# Mock torch_sparse / torch_scatter if missing or broken (e.g. ABI mismatch on server)
for _ext in ("torch_sparse", "torch_scatter", "torch_cluster"):
    if _ext not in sys.modules or sys.modules[_ext] is None:
        try:
            __import__(_ext)
        except (ImportError, OSError):
            _m = ModuleType(_ext)
            class _SparseTensor:
                pass
            _m.SparseTensor = _SparseTensor
            sys.modules[_ext] = _m
