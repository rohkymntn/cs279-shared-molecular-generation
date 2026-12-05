# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Learned point attention in residue frames, following the IPA construction.

Independent implementation of the geometric query/key and value operations
used by AlphaFold/OpenFold and FrameFlow. Coordinates use nanometre units.
The existing shared DiT supplies scalar attention, text conditioning and MLPs.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


class LearnedFramePoints(nn.Module):
    def __init__(self, width, heads, points=4):
        super().__init__()
        self.heads = heads
        self.points = points
        self.query_key = nn.Linear(width, heads * points * 6)
        self.value = nn.Linear(width, heads * points * 3)
        self.log_weight = nn.Parameter(torch.full((heads,), math.log(math.expm1(1.))))

    def forward(self, hidden, context):
        anchor, rotation, protein = context
        b, n, _ = hidden.shape
        qk = self.query_key(hidden).float().reshape(b, n, 2, self.heads, self.points, 3)
        values = self.value(hidden).float().reshape(b, n, self.heads, self.points, 3)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            # Ligands have a position and no residue orientation. Their value
            # points coincide at the ligand atom, preserving SE(3) covariance.
            qk = qk * protein[..., None, None, None, None]
            values = values * protein[..., None, None, None]
            world_qk = torch.einsum('bnij,bnkhpj->bnkhpi', rotation, qk)
            world_qk = world_qk + anchor[:, :, None, None, None]
            q, k = world_qk.unbind(2)
            q = q.permute(0, 2, 1, 3, 4).flatten(-2)
            k = k.permute(0, 2, 1, 3, 4).flatten(-2)
            squared = q.square().sum(-1)[..., None] + k.square().sum(-1)[..., None, :]
            squared = (squared - 2 * (q @ k.transpose(-1, -2))).clamp_min(0)
            weight = F.softplus(self.log_weight) * .5 * math.sqrt(2 / (9 * self.points))
            bias = -squared * weight[None, :, None, None] * protein[:, None, :, None]
            world_values = torch.einsum('bnij,bnhpj->bnhpi', rotation, values)
            world_values = world_values + anchor[:, :, None, None]
        return bias, world_values

    @staticmethod
    def aggregate(weights, world_values, context):
        anchor, rotation, protein = context
        with torch.autocast(device_type=weights.device.type, enabled=False):
            average = torch.einsum('bhij,bjhpc->bihpc', weights.float(), world_values.float())
            local = torch.einsum('bnji,bnhpj->bnhpi', rotation, average - anchor[:, :, None, None])
            norms = torch.linalg.vector_norm(local, dim=-1, keepdim=True)
            return torch.cat([local, norms], -1).flatten(2) * protein[..., None]
