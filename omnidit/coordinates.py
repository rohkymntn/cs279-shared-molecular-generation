# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Coordinate gauge for free generation with translation-equivariant models."""
import torch


def recenter_free(x,batch,reference=None):
    """Center unconstrained examples; retain the reference centroid if supplied.

    The center uses CA/ligand anchors, matching dataset centering. Examples
    with any observed valid token are unchanged. Pair geometry is preserved.
    Only the supplied input coordinates and role masks enter this operation.
    """
    valid=batch['valid'];free=(batch['generated']|~valid).all(-1)
    weights=valid[...,None].to(x.dtype)
    count=weights.sum(1).clamp_min(1)
    center=(x[:,:,1]*weights).sum(1)/count
    target=(reference[:,:,1]*weights).sum(1)/count if reference is not None else torch.zeros_like(center)
    shift=(target-center)[:,None,None,:]
    return torch.where((free[:,None]&valid)[:,:,None,None],x+shift,x)
