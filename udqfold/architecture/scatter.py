"""The two dim-0 scatter operations needed for inference, using only PyTorch."""

import torch


def scatter_sum(src, index, dim=0, dim_size=None):
    if dim != 0:
        raise ValueError("Only dim=0 is supported")
    size = int(index.max()) + 1 if dim_size is None and index.numel() else (dim_size or 0)
    result = src.new_zeros((size,) + src.shape[1:])
    return result.index_add_(0, index, src)


def scatter_softmax(src, index, dim=0, dim_size=None):
    if dim != 0 or src.ndim != 1:
        raise ValueError("Only a one-dimensional source and dim=0 are supported")
    size = int(index.max()) + 1 if dim_size is None and index.numel() else (dim_size or 0)
    maxima = src.new_full((size,), -torch.inf)
    maxima.scatter_reduce_(0, index, src, reduce="amax", include_self=True)
    values = (src - maxima[index]).exp()
    return values / scatter_sum(values, index, dim_size=size)[index]
