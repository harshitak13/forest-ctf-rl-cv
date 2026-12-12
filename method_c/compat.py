"""Compatibility fallbacks for torch_scatter, torch_sparse, and torch_cluster."""

from __future__ import annotations

import sys
from types import ModuleType


class DynamicFallbackModule(ModuleType):
    """Module proxy that returns dynamic stubs for unknown attributes instead of raising ImportError."""

    def __getattr__(self, name: str):
        if name and name[0].isupper():
            class DummyClass:
                def __init__(self, *args, **kwargs):
                    pass
            DummyClass.__name__ = name
            return DummyClass

        def dummy_fn(*args, **kwargs):
            return None

        dummy_fn.__name__ = name
        return dummy_fn


def setup_pyg_fallbacks() -> None:
    try:
        import torch
    except ImportError:
        return

    # 1. Fallback for torch_sparse
    need_sparse_mock = False
    if "torch_sparse" not in sys.modules or sys.modules["torch_sparse"] is None:
        try:
            import torch_sparse
            if not hasattr(torch_sparse, "coalesce") or not hasattr(torch_sparse, "SparseTensor"):
                need_sparse_mock = True
        except (ImportError, OSError):
            need_sparse_mock = True
    elif not hasattr(sys.modules["torch_sparse"], "coalesce"):
        need_sparse_mock = True

    if need_sparse_mock:
        m = DynamicFallbackModule("torch_sparse")

        class _SparseTensor:
            pass

        class _SparseStorage:
            pass

        m.SparseTensor = _SparseTensor
        m.SparseStorage = _SparseStorage

        def coalesce(index, value=None, m=None, n=None, op="add"):
            if m is None:
                m = int(index[0].max().item()) + 1 if index.numel() > 0 else 0
            if n is None:
                n = int(index[1].max().item()) + 1 if index.numel() > 0 else 0
            if value is None:
                tensor = torch.sparse_coo_tensor(
                    index, torch.ones(index.size(1), device=index.device), (m, n)
                ).coalesce()
                return tensor.indices(), None
            tensor = torch.sparse_coo_tensor(index, value, (m, n)).coalesce()
            return tensor.indices(), tensor.values()

        m.coalesce = coalesce
        sys.modules["torch_sparse"] = m

    # 2. Fallback for torch_scatter
    need_scatter_mock = False
    if "torch_scatter" not in sys.modules or sys.modules["torch_scatter"] is None:
        try:
            import torch_scatter
            if not hasattr(torch_scatter, "gather_csr") or not hasattr(torch_scatter, "scatter"):
                need_scatter_mock = True
        except (ImportError, OSError):
            need_scatter_mock = True
    elif not hasattr(sys.modules["torch_scatter"], "gather_csr"):
        need_scatter_mock = True

    if need_scatter_mock:
        m = DynamicFallbackModule("torch_scatter")

        def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
            if dim < 0:
                dim = src.dim() + dim
            if dim_size is None:
                dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
            shape = list(src.shape)
            shape[dim] = dim_size
            if index.dim() < src.dim():
                idx_shape = [1] * src.dim()
                idx_shape[dim] = index.shape[0]
                broadcast_shape = list(src.shape)
                broadcast_shape[dim] = index.shape[0]
                index = index.view(idx_shape).expand(broadcast_shape)
            if out is None:
                out = torch.zeros(shape, dtype=src.dtype, device=src.device)
            if reduce in ("sum", "add"):
                return out.scatter_add(dim, index, src)
            elif hasattr(out, "scatter_reduce"):
                red = "amax" if reduce == "max" else ("amin" if reduce == "min" else reduce)
                return out.scatter_reduce(dim, index, src, reduce=red, include_self=False)
            else:
                return out.scatter_add(dim, index, src)

        def scatter_add(src, index, dim=-1, out=None, dim_size=None):
            return scatter(src, index, dim=dim, out=out, dim_size=dim_size, reduce="sum")

        def scatter_max(src, index, dim=-1, out=None, dim_size=None):
            res = scatter(src, index, dim=dim, out=out, dim_size=dim_size, reduce="max")
            return res, torch.zeros_like(res, dtype=torch.long)

        def scatter_min(src, index, dim=-1, out=None, dim_size=None):
            res = scatter(src, index, dim=dim, out=out, dim_size=dim_size, reduce="min")
            return res, torch.zeros_like(res, dtype=torch.long)

        def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
            return scatter(src, index, dim=dim, out=out, dim_size=dim_size, reduce="mean")

        def gather_csr(src, indptr, out=None):
            count = indptr[1:] - indptr[:-1]
            index = torch.repeat_interleave(torch.arange(count.numel(), device=indptr.device), count)
            return src.index_select(0, index)

        def segment_csr(src, indptr, out=None, reduce="sum"):
            count = indptr[1:] - indptr[:-1]
            index = torch.repeat_interleave(torch.arange(count.numel(), device=indptr.device), count)
            return scatter(src, index, dim=0, out=out, dim_size=count.numel(), reduce=reduce)

        for k, v in locals().copy().items():
            if not k.startswith("_") and callable(v):
                setattr(m, k, v)

        sys.modules["torch_scatter"] = m

    # 3. Fallback for torch_cluster
    if "torch_cluster" not in sys.modules or sys.modules["torch_cluster"] is None:
        try:
            __import__("torch_cluster")
        except (ImportError, OSError):
            sys.modules["torch_cluster"] = DynamicFallbackModule("torch_cluster")

    # 4. Fallback for torch_spline_conv
    if "torch_spline_conv" not in sys.modules or sys.modules["torch_spline_conv"] is None:
        try:
            __import__("torch_spline_conv")
        except (ImportError, OSError):
            sys.modules["torch_spline_conv"] = DynamicFallbackModule("torch_spline_conv")

    # 5. Fallback for torch.ops namespaces (torch_cluster, torch_spline_conv, etc.)
    class DummyOpNamespace:
        def __getattr__(self, name: str):
            def dummy_op(*args, **kwargs):
                return None
            return dummy_op

    for _ns in ("torch_cluster", "torch_spline_conv", "torch_sparse", "torch_scatter"):
        try:
            setattr(torch.ops, _ns, DummyOpNamespace())
        except Exception:
            pass

    # 6. Prevent torch._dynamo lazy-import failures in Optimizer.add_param_group
    try:
        import torch.optim.optimizer
        orig_fn = torch.optim.Optimizer.add_param_group
        if hasattr(orig_fn, "__wrapped__"):
            torch.optim.Optimizer.add_param_group = orig_fn.__wrapped__
    except Exception:
        pass

    try:
        import torch._dynamo
    except Exception:
        m = DynamicFallbackModule("torch._dynamo")
        def disable(fn=None, recursive=True, wrapping=True):
            if fn is not None:
                return fn
            return lambda f: f
        m.disable = disable
        sys.modules["torch._dynamo"] = m


setup_pyg_fallbacks()
