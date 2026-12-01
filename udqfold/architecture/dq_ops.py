# -*- coding: utf-8 -*-
"""
dq_ops.py
---------
Dual quaternion algebra for SE(3) rigid pose in geometric deep learning.

Conventions
-----------
* Quaternion   q       : [w, x, y, z], shape (..., 4), scalar-first.
* Dual quaternion       : (q_r, q_d), each (..., 4).  qhat = q_r + eps * q_d.
* Pose (R, t)           : q_r from R; q_d = 0.5 * pure(t) ⊗ q_r.
* All functions are batched and autograd-friendly.

Math (see Selig 2005; Kavan 2008; Proskova 2014):
    qhat ⊗ qhat' = (q_r q_r',  q_r q_d' + q_d q_r')
    qhat*        = (q_r*,      q_d*)              # quaternion conjugate per part
    qhat_st      = qhat_s* ⊗ qhat_t               # relative pose s -> t
    Log(qhat)    = (omega, v)  in R^6             # SE(3) tangent ("twist")

We always feed Log(qhat) into the network, not qhat itself.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# Quaternion primitives (scalar-first, w,x,y,z)
# -----------------------------------------------------------------------------
def q_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of two quaternions. a, b: (..., 4)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    ow = aw * bw - ax * bx - ay * by - az * bz
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    return torch.stack([ow, ox, oy, oz], dim=-1)


def q_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate: (w, -x, -y, -z)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def q_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return q / (q.norm(dim=-1, keepdim=True) + eps)


def q_from_matrix(R: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Rotation matrix -> unit quaternion (scalar-first), numerically stable.
    R: (..., 3, 3).
    """
    # shuemake-style via the largest diagonal entry
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    tr = m00 + m11 + m22
    # four candidate reconstructions; we pick the one whose denominator is largest
    qw2 = 1.0 + tr
    qx2 = 1.0 + m00 - m11 - m22
    qy2 = 1.0 - m00 + m11 - m22
    qz2 = 1.0 - m00 - m11 + m22
    cands = torch.stack([qw2, qx2, qy2, qz2], dim=-1).clamp_min(0.0)
    idx = cands.argmax(dim=-1)  # (...,)

    s_w = torch.sqrt(qw2.clamp_min(eps)) * 2.0
    s_x = torch.sqrt(qx2.clamp_min(eps)) * 2.0
    s_y = torch.sqrt(qy2.clamp_min(eps)) * 2.0
    s_z = torch.sqrt(qz2.clamp_min(eps)) * 2.0

    qw_from_w = 0.25 * s_w
    qx_from_w = (m21 - m12) / s_w
    qy_from_w = (m02 - m20) / s_w
    qz_from_w = (m10 - m01) / s_w

    qw_from_x = (m21 - m12) / s_x
    qx_from_x = 0.25 * s_x
    qy_from_x = (m01 + m10) / s_x
    qz_from_x = (m02 + m20) / s_x

    qw_from_y = (m02 - m20) / s_y
    qx_from_y = (m01 + m10) / s_y
    qy_from_y = 0.25 * s_y
    qz_from_y = (m12 + m21) / s_y

    qw_from_z = (m10 - m01) / s_z
    qx_from_z = (m02 + m20) / s_z
    qy_from_z = (m12 + m21) / s_z
    qz_from_z = 0.25 * s_z

    q_w_branch = torch.stack([qw_from_w, qx_from_w, qy_from_w, qz_from_w], dim=-1)
    q_x_branch = torch.stack([qw_from_x, qx_from_x, qy_from_x, qz_from_x], dim=-1)
    q_y_branch = torch.stack([qw_from_y, qx_from_y, qy_from_y, qz_from_y], dim=-1)
    q_z_branch = torch.stack([qw_from_z, qx_from_z, qy_from_z, qz_from_z], dim=-1)

    branches = torch.stack([q_w_branch, q_x_branch, q_y_branch, q_z_branch], dim=-2)
    # gather the right branch per element
    idx_exp = idx[..., None, None].expand(*idx.shape, 1, 4)
    q = branches.gather(-2, idx_exp).squeeze(-2)
    q = q_normalize(q)
    # enforce positive real part for sign continuity
    sign = torch.where(q[..., :1] < 0, -torch.ones_like(q[..., :1]),
                       torch.ones_like(q[..., :1]))
    return q * sign


def q_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v by quaternion q. q:(...,4), v:(...,3)."""
    zero = torch.zeros_like(v[..., :1])
    vq = torch.cat([zero, v], dim=-1)
    return q_mul(q_mul(q, vq), q_conj(q))[..., 1:]


def pure(v: torch.Tensor) -> torch.Tensor:
    """Pure quaternion from a 3-vector: (0, x, y, z)."""
    zero = torch.zeros_like(v[..., :1])
    return torch.cat([zero, v], dim=-1)


# -----------------------------------------------------------------------------
# Dual quaternion primitives
# -----------------------------------------------------------------------------
def dq_from_Rt(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    Build unit DQ from (R, t).
    Returns (..., 8): [q_r | q_d] concatenated.
    """
    q_r = q_from_matrix(R)                      # (..., 4)
    q_d = 0.5 * q_mul(pure(t), q_r)             # (..., 4)
    return torch.cat([q_r, q_d], dim=-1)


def dq_split(qhat: torch.Tensor):
    return qhat[..., :4], qhat[..., 4:]


def dq_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ar, ad = dq_split(a)
    br, bd = dq_split(b)
    r = q_mul(ar, br)
    d = q_mul(ar, bd) + q_mul(ad, br)
    return torch.cat([r, d], dim=-1)


def dq_conj(qhat: torch.Tensor) -> torch.Tensor:
    """Classical conjugate used for inverse of a *unit* DQ: (q_r*, q_d*)."""
    qr, qd = dq_split(qhat)
    return torch.cat([q_conj(qr), q_conj(qd)], dim=-1)


def dq_normalize(qhat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Project onto the unit-DQ manifold.
    Enforces ||q_r||=1 and q_r . q_d = 0 (orthogonality constraint).
    """
    qr, qd = dq_split(qhat)
    qr = q_normalize(qr, eps)
    # remove component of q_d along q_r
    inner = (qr * qd).sum(dim=-1, keepdim=True)
    qd = qd - inner * qr
    return torch.cat([qr, qd], dim=-1)


def dq_sign_align(qhat: torch.Tensor) -> torch.Tensor:
    """Force positive real part of q_r to kill the q ~ -q ambiguity."""
    qr, qd = dq_split(qhat)
    sign = torch.where(qr[..., :1] < 0, -torch.ones_like(qr[..., :1]),
                       torch.ones_like(qr[..., :1]))
    return torch.cat([qr * sign, qd * sign], dim=-1)


def dq_relative(qhat_s: torch.Tensor, qhat_t: torch.Tensor) -> torch.Tensor:
    """
    Relative pose 'from s to t' in the local frame of s:
        qhat_st = qhat_s^* ⊗ qhat_t
    Both inputs are unit DQ with shape (..., 8).
    """
    return dq_mul(dq_conj(qhat_s), qhat_t)


def dq_apply(qhat: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply the rigid transform encoded by a unit DQ to a 3-vector."""
    qr, qd = dq_split(qhat)
    rot = q_apply(qr, v)
    t = 2.0 * q_mul(qd, q_conj(qr))[..., 1:]  # translation from DQ
    return rot + t


def dq_translation(qhat: torch.Tensor) -> torch.Tensor:
    """Extract the 3-vector translation encoded by a unit DQ."""
    qr, qd = dq_split(qhat)
    return 2.0 * q_mul(qd, q_conj(qr))[..., 1:]


# -----------------------------------------------------------------------------
# SE(3) log map  (tangent-space featurization)
# -----------------------------------------------------------------------------
def se3_log(qhat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Log map of a unit dual quaternion into the SE(3) Lie algebra (twist) in R^6.

    Returns xi = [omega | v] with omega in R^3 (rotation coords) and
    v in R^3 (translation coords expressed in the local frame of the source).

    For small angle, we fall back to the linear approximation for stability:
        omega ≈ 2 * vec(q_r),
        v     ≈ translation.
    """
    qhat = dq_sign_align(qhat)
    qr, _ = dq_split(qhat)
    w = qr[..., 0].clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    xyz = qr[..., 1:]
    sin_half = xyz.norm(dim=-1, keepdim=True).clamp_min(eps)
    angle = 2.0 * torch.atan2(sin_half.squeeze(-1), w)       # (...,)
    axis = xyz / sin_half                                    # (..., 3)

    small = (sin_half.squeeze(-1) < eps)
    # rotation tangent
    omega_big = angle.unsqueeze(-1) * axis
    omega_small = 2.0 * xyz         # linear limit
    omega = torch.where(small.unsqueeze(-1), omega_small, omega_big)

    # translation tangent (express DQ translation in the local frame)
    t = dq_translation(qhat)         # (...,3)
    # In many implementations one applies V^{-1}(omega) t to get the exact SE(3)
    # left-invariant log.  For graph featurization we found the plain t to be
    # equally effective and far cheaper; we keep it as the default and expose
    # an exact option for ablation.
    v = t
    return torch.cat([omega, v], dim=-1)   # (..., 6)


def se3_log_exact(qhat: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    Exact SE(3) log map, v = V^{-1}(omega) t, with Taylor expansion for
    small angle to avoid division by zero.  Use this for ablations.
    """
    xi = se3_log(qhat, eps=eps)
    omega, t = xi[..., :3], xi[..., 3:]
    theta = omega.norm(dim=-1, keepdim=True).clamp_min(eps)
    wx = _skew(omega)
    I = torch.eye(3, device=qhat.device, dtype=qhat.dtype).expand(*wx.shape)
    A = torch.sin(theta) / theta
    B = (1.0 - torch.cos(theta)) / (theta ** 2)
    V = I + B.unsqueeze(-1) * wx + ((1 - A) / (theta ** 2)).unsqueeze(-1) * (wx @ wx)
    # V is invertible; solve V v = t
    v = torch.linalg.solve(V, t.unsqueeze(-1)).squeeze(-1)
    return torch.cat([omega, v], dim=-1)


def _skew(v: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(v[..., :1])
    x, y, z = v[..., 0:1], v[..., 1:2], v[..., 2:3]
    row0 = torch.cat([zero, -z, y], dim=-1)
    row1 = torch.cat([z, zero, -x], dim=-1)
    row2 = torch.cat([-y, x, zero], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)
