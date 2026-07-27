# Ported from SSRS-main/RS3Mamba (RS3Mamba.py + SwinUMamba VSS stack) for mmseg.
# Requires: timm, einops. mamba_ssm CUDA kernels optional.
#
# Important: `import mamba_ssm` runs mamba_ssm/__init__.py -> utils/generation.py ->
# `from transformers.generation import ...`. Recent transformers require PyTorch >= 2.4 and
# print "Disabling PyTorch..." on older torch; avoid importing the top-level package by
# loading only ops/selective_scan_interface.py from the installed wheel (same as SSRS needs).
#
# Set MAMBA_FORCE_TORCH_SCAN=1 to always use the slow pure-PyTorch scan (no mamba-ssm).

import math
import os
import re
import sys
from pathlib import Path
import types
import warnings
import importlib
import importlib.util
from functools import partial
from typing import Callable

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, trunc_normal_

from ..builder import HEADS
from .decode_head import BaseDecodeHead


def _load_mamba_selective_scan_interface():
    """Load selective_scan_fn / selective_scan_ref like SSRS SwinUMamba, without `import mamba_ssm`."""
    key = 'mamba_ssm.ops.selective_scan_interface'
    if key in sys.modules:
        mod = sys.modules[key]
        return mod.selective_scan_fn, mod.selective_scan_ref

    # Another import path already registered the parent package; load submodule only.
    if 'mamba_ssm' in sys.modules:
        try:
            mod = importlib.import_module(key)
            return mod.selective_scan_fn, mod.selective_scan_ref
        except Exception:
            return None, None

    path_interface = None
    try:
        import importlib.metadata as ilm
    except ImportError:  # pragma: no cover
        ilm = None
    if ilm is not None:
        for dist_name in ('mamba-ssm', 'mamba_ssm'):
            try:
                dist_files = ilm.files(dist_name)
            except ilm.PackageNotFoundError:
                continue
            if not dist_files:
                continue
            for fr in dist_files:
                parts = getattr(fr, 'parts', None)
                if (
                    parts is not None and len(parts) >= 2
                    and parts[-2] == 'ops'
                    and parts[-1] == 'selective_scan_interface.py'
                ):
                    loc = fr.locate()
                    if loc.is_file():
                        path_interface = loc
                        break
            if path_interface is not None:
                break

    if path_interface is None:
        try:
            import site
            for root in site.getsitepackages():
                cand = Path(root) / 'mamba_ssm' / 'ops' / 'selective_scan_interface.py'
                if cand.is_file():
                    path_interface = cand
                    break
        except Exception:
            pass

    if path_interface is None:
        return None, None

    path_interface = Path(path_interface)
    pkg_root = path_interface.parent.parent
    ops_root = path_interface.parent
    created = []

    try:
        stub_pkg = types.ModuleType('mamba_ssm')
        stub_pkg.__path__ = [str(pkg_root)]
        sys.modules['mamba_ssm'] = stub_pkg
        created.append('mamba_ssm')

        stub_ops = types.ModuleType('mamba_ssm.ops')
        stub_ops.__path__ = [str(ops_root)]
        sys.modules['mamba_ssm.ops'] = stub_ops
        created.append('mamba_ssm.ops')

        spec = importlib.util.spec_from_file_location(
            key, str(path_interface), submodule_search_locations=[str(ops_root)])
        if spec is None or spec.loader is None:
            raise ImportError('selective_scan_interface: invalid spec')
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
        return mod.selective_scan_fn, mod.selective_scan_ref
    except Exception:
        for name in reversed(created):
            sys.modules.pop(name, None)
        sys.modules.pop(key, None)
        return None, None


selective_scan_fn, selective_scan_ref = _load_mamba_selective_scan_interface()

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"

_TORCH_SCAN_LEN_WARNED = False


def _meshgrid_ij(*tensors):
    """torch.meshgrid indexing='ij' only exists since PyTorch 1.10."""
    try:
        return torch.meshgrid(*tensors, indexing='ij')
    except TypeError:
        return torch.meshgrid(*tensors)


def _silu(x):
    """SiLU / swish: F.silu is PyTorch >= 1.7."""
    if hasattr(F, 'silu'):
        return F.silu(x)
    return x * torch.sigmoid(x)


def _silu_module():
    if hasattr(nn, 'SiLU'):
        return nn.SiLU()

    class _SiLUModule(nn.Module):

        def forward(self, x):
            return _silu(x)

    return _SiLUModule()


def selective_scan_torch_fallback(
        u,
        delta,
        A,
        B,
        C,
        D=None,
        z=None,
        delta_bias=None,
        delta_softplus=False,
        return_last_state=False,
        **kwargs):
    """Pure PyTorch selective scan (no mamba_ssm). Same I/O as mamba selective_scan_fn.

    Shapes (as used by SS2D / vmamba):
        u, delta: (B, D, L)
        A: (D, N)
        B, C: (B, G, N, L) with D = G * (D//G)
        D: (D,) optional skip

    Implementation: affine recurrence as 2x2 matmul chain (fewer CUDA launches per step
    than elementwise loops). Sequence length L = H*W can still be large — install
    mamba-ssm + matching torch for a fast kernel, or use smaller feature maps.
    """
    global _TORCH_SCAN_LEN_WARNED
    if z is not None:
        raise NotImplementedError('selective_scan_torch_fallback does not support z gate')
    input_dtype = u.dtype
    u = u.float()
    delta = delta.float()
    A = A.float()
    B = B.float()
    C = C.float()
    bsz, d_inner_total, l_seq = u.shape
    n_state = A.shape[1]
    n_groups = B.shape[1]
    d_group = d_inner_total // n_groups
    device = u.device

    if not _TORCH_SCAN_LEN_WARNED and l_seq > 4096:
        _TORCH_SCAN_LEN_WARNED = True
        warnings.warn(
            f'R3SMamba torch selective_scan: sequence length L={l_seq} is large; '
            'each SS2D does O(L) batched matmuls — training will be slow without '
            'mamba-ssm. Consider upgrading PyTorch/CUDA and pip installing mamba-ssm, '
            'or use a smaller input / heavier downsampling before VSS.',
            UserWarning,
            stacklevel=3)

    if delta_bias is not None:
        delta = delta + delta_bias.view(1, d_inner_total, 1).float()
    if delta_softplus:
        delta = F.softplus(delta)

    # int indices (Python // avoids Tensor __floordiv__ deprecation on all torch versions)
    g_for_d = torch.tensor(
        [i // d_group for i in range(d_inner_total)],
        device=device,
        dtype=torch.long,
    )

    a_row = A[None, :, :, None].expand(bsz, d_inner_total, n_state, l_seq)
    dt_a = delta[:, :, None, :] * a_row
    dA = torch.exp(dt_a)
    scale_b = torch.where(
        a_row.abs() < 1e-4,
        delta[:, :, None, :],
        (dA - 1.0) / a_row.clamp(min=-1e4, max=1e4))
    b_coef = B[:, g_for_d, :, :]
    ut = u[:, :, None, :]
    v = scale_b * b_coef * ut

    mm = u.new_zeros(bsz, d_inner_total, n_state, l_seq, 2, 2)
    mm[..., 0, 0] = dA
    mm[..., 0, 1] = v
    mm[..., 1, 1] = 1.0
    flat = mm.reshape(bsz * d_inner_total * n_state, l_seq, 2, 2)
    bn = flat.shape[0]
    acc = flat[:, 0].contiguous()
    outs = []
    for t in range(l_seq):
        if t > 0:
            acc = torch.bmm(flat[:, t], acc)
        h = acc[:, 0, 1].view(bsz, d_inner_total, n_state)
        c_coef = C[:, g_for_d, :, t]
        yt = (c_coef * h).sum(dim=-1)
        if D is not None:
            yt = yt + D.float().view(1, -1) * u[:, :, t]
        outs.append(yt)
    y = torch.stack(outs, dim=-1).to(dtype=input_dtype)
    if return_last_state:
        h_last = acc[:, 0, 1].view(bsz, d_inner_total, n_state)
        return y, h_last
    return y


def _resolve_selective_scan():
    force = os.environ.get('MAMBA_FORCE_TORCH_SCAN', '0').lower() in (
        '1', 'true', 'yes')
    if not force:
        if selective_scan_fn is not None:
            return selective_scan_fn
        if selective_scan_ref is not None:
            return selective_scan_ref
    return selective_scan_torch_fallback


# ---------------------------------------------------------------------------
# VSSM encoder (from SSRS SwinUMamba.py)
# ---------------------------------------------------------------------------


class PatchEmbed2D(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96,
                 norm_layer=None, **kwargs):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchMerging2D(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        b, h, w, c = x.shape
        shape_fix = [-1, -1]
        if (w % 2 != 0) or (h % 2 != 0):
            shape_fix[0] = h // 2
            shape_fix[1] = w // 2

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]

        if shape_fix[0] > 0:
            x0 = x0[:, :shape_fix[0], :shape_fix[1], :]
            x1 = x1[:, :shape_fix[0], :shape_fix[1], :]
            x2 = x2[:, :shape_fix[0], :shape_fix[1], :]
            x3 = x3[:, :shape_fix[0], :shape_fix[1], :]

        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(b, h // 2, w // 2, 4 * c)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class SS2D(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=3,
        expand=2,
        dt_rank='auto',
        dt_min=0.001,
        dt_max=0.1,
        dt_init='random',
        dt_scale=1.0,
        dt_init_floor=1e-4,
        dropout=0.,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        scan = _resolve_selective_scan()
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(
            self.d_model / 16) if dt_rank == 'auto' else dt_rank

        self.in_proj = nn.Linear(
            self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = _silu_module()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2),
                      bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2),
                      bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2),
                      bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2),
                      bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(
            torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min,
                         dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min,
                         dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min,
                         dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min,
                         dt_max, dt_init_floor, **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(
            torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(
            torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs

        self.A_logs = self.A_log_init(
            self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)

        self.selective_scan = scan
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(
            self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init='random',
                dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == 'constant':
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == 'random':
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs)
            * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        a = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            'n -> d n',
            d=d_inner,
        ).contiguous()
        a_log = torch.log(a)
        if copies > 1:
            a_log = repeat(a_log, 'd n -> r d n', r=copies)
            if merge:
                a_log = a_log.flatten(0, 1)
        a_log = nn.Parameter(a_log)
        a_log._no_weight_decay = True
        return a_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        d = torch.ones(d_inner, device=device)
        if copies > 1:
            d = repeat(d, 'n1 -> r n1', r=copies)
            if merge:
                d = d.flatten(0, 1)
        d = nn.Parameter(d)
        d._no_weight_decay = True
        return d

    def forward_core(self, x: torch.Tensor):
        b, c, h, w = x.shape
        l = h * w
        k = 4
        x_hwwh = torch.stack([
            x.view(b, -1, l),
            torch.transpose(x, dim0=2, dim1=3).contiguous().view(b, -1, l)
        ], dim=1).view(b, 2, -1, l)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)
        x_dbl = torch.einsum(
            'b k d l, k c d -> b k c l',
            xs.view(b, k, -1, l), self.x_proj_weight)
        dts, bs, cs = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum(
            'b k r l, k d r -> b k d l',
            dts.view(b, k, -1, l), self.dt_projs_weight)
        xs = xs.float().view(b, -1, l)
        dts = dts.contiguous().float().view(b, -1, l)
        bs = bs.float().view(b, k, -1, l)
        cs = cs.float().view(b, k, -1, l)
        ds = self.Ds.float().view(-1)
        as_ = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_bias = self.dt_projs_bias.float().view(-1)
        out_y = self.selective_scan(
            xs, dts, as_, bs, cs, ds, z=None,
            delta_bias=dt_bias, delta_softplus=True,
            return_last_state=False,
        ).view(b, k, -1, l)
        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(b, 2, -1, l)
        wh_y = torch.transpose(
            out_y[:, 1].view(b, -1, w, h), dim0=2, dim1=3
        ).contiguous().view(b, -1, l)
        invwh_y = torch.transpose(
            inv_y[:, 1].view(b, -1, w, h), dim0=2, dim1=3
        ).contiguous().view(b, -1, l)
        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        b, h, w, c = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(b, h, w, -1)
        y = self.out_norm(y)
        y = y * _silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class VSSBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
        **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(
            d_model=hidden_dim, dropout=attn_drop_rate,
            d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path)

    def forward(self, inp: torch.Tensor):
        return inp + self.drop_path(self.self_attention(self.ln_1(inp)))


class VSSLayer(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        attn_drop=0.,
        drop_path=0.,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        d_state=16,
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
            )
            for i in range(depth)])

        def _init_weights(module: nn.Module):
            for name, p in module.named_parameters():
                if name in ['out_proj.weight']:
                    p = p.clone().detach_()
                    nn.init.kaiming_uniform_(p, a=math.sqrt(5))
        self.apply(_init_weights)

        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class VSSMEncoder(nn.Module):
    """Same interface as SSRS (returns list of tensors incl. stem input)."""

    def __init__(self, patch_size=4, in_chans=3, depths=(2, 2, 9, 2),
                 dims=(96, 192, 384, 768), d_state=16, drop_rate=0.,
                 attn_drop_rate=0., drop_path_rate=0.2,
                 norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, **kwargs):
        super().__init__()
        self.num_layers = len(depths)
        if isinstance(dims, int):
            dims = [int(dims * 2 ** i) for i in range(self.num_layers)]
        self.embed_dim = dims[0]
        self.dims = dims
        self.patch_embed = PatchEmbed2D(
            patch_size=patch_size, in_chans=in_chans, embed_dim=self.embed_dim,
            norm_layer=norm_layer if patch_norm else None)
        self.ape = False
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = VSSLayer(
                dim=dims[i_layer],
                depth=depths[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                **kwargs,
            )
            self.layers.append(layer)
            if i_layer < self.num_layers - 1:
                self.downsamples.append(
                    PatchMerging2D(dim=dims[i_layer], norm_layer=norm_layer))
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x_ret = [x]
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)
        for s, layer in enumerate(self.layers):
            x = layer(x)
            x_ret.append(x.permute(0, 3, 1, 2))
            if s < len(self.downsamples):
                x = self.downsamples[s](x)
        return x_ret


# ---------------------------------------------------------------------------
# RS3Mamba CNN / fusion / decoder (from SSRS RS3Mamba.py)
# ---------------------------------------------------------------------------


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1,
                 stride=1, norm_layer=nn.BatchNorm2d, bias=False):
        pad = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                dilation=dilation, stride=stride, padding=pad),
            norm_layer(out_channels),
            nn.ReLU6())


class ConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1,
                 stride=1, norm_layer=nn.BatchNorm2d, bias=False):
        pad = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                dilation=dilation, stride=stride, padding=pad),
            norm_layer(out_channels))


class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1,
                 stride=1, bias=False):
        pad = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                dilation=dilation, stride=stride, padding=pad))


class SeparableConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 dilation=1, norm_layer=nn.BatchNorm2d):
        pad = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels, in_channels, kernel_size, stride=stride,
                dilation=dilation, padding=pad, groups=in_channels, bias=False),
            norm_layer(out_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False))


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.ReLU6, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1, 1, 0, bias=True)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1, 1, 0, bias=True)
        self.drop = nn.Dropout(drop, inplace=True)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class GlobalLocalAttention(nn.Module):
    def __init__(self, dim=256, num_heads=16, qkv_bias=False, window_size=8,
                 relative_pos_embedding=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // self.num_heads
        self.scale = head_dim ** -0.5
        self.ws = window_size
        self.relative_pos_embedding = relative_pos_embedding

        self.qkv = Conv(dim, 3 * dim, kernel_size=1, bias=qkv_bias)
        self.local1 = ConvBN(dim, dim, kernel_size=3)
        self.local2 = ConvBN(dim, dim, kernel_size=1)
        self.proj = SeparableConvBN(dim, dim, kernel_size=window_size)
        self.attn_x = nn.AvgPool2d(
            kernel_size=(window_size, 1), stride=1,
            padding=(window_size // 2 - 1, 0))
        self.attn_y = nn.AvgPool2d(
            kernel_size=(1, window_size), stride=1,
            padding=(0, window_size // 2 - 1))

        if self.relative_pos_embedding:
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * window_size - 1) * (2 * window_size - 1),
                            num_heads))
            coords_h = torch.arange(self.ws)
            coords_w = torch.arange(self.ws)
            coords = torch.stack(_meshgrid_ij(coords_h, coords_w))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = (
                coords_flatten[:, :, None] - coords_flatten[:, None, :])
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.ws - 1
            relative_coords[:, :, 1] += self.ws - 1
            relative_coords[:, :, 0] *= 2 * self.ws - 1
            relative_position_index = relative_coords.sum(-1)
            self.register_buffer('relative_position_index', relative_position_index)
            trunc_normal_(self.relative_position_bias_table, std=.02)

    def pad(self, x, ps):
        _, _, h, w = x.size()
        if w % ps != 0:
            x = F.pad(x, (0, ps - w % ps), mode='reflect')
        if h % ps != 0:
            x = F.pad(x, (0, 0, 0, ps - h % ps), mode='reflect')
        return x

    def pad_out(self, x):
        return F.pad(x, pad=(0, 1, 0, 1), mode='reflect')

    def forward(self, x):
        b, c, h, w = x.shape
        local = self.local2(x) + self.local1(x)
        x = self.pad(x, self.ws)
        _, _, hp, wp = x.shape
        qkv = self.qkv(x)
        q, k, v = rearrange(
            qkv,
            'b (qkv h d) (hh ws1) (ww ws2) -> qkv (b hh ww) h (ws1 ws2) d',
            h=self.num_heads, d=c // self.num_heads, hh=hp // self.ws,
            ww=wp // self.ws, qkv=3, ws1=self.ws, ws2=self.ws)
        dots = (q @ k.transpose(-2, -1)) * self.scale
        if self.relative_pos_embedding:
            relative_position_bias = self.relative_position_bias_table[
                self.relative_position_index.view(-1)].view(
                    self.ws * self.ws, self.ws * self.ws, -1)
            relative_position_bias = relative_position_bias.permute(
                2, 0, 1).contiguous()
            dots = dots + relative_position_bias.unsqueeze(0)
        attn = dots.softmax(dim=-1) @ v
        attn = rearrange(
            attn,
            '(b hh ww) h (ws1 ws2) d -> b (h d) (hh ws1) (ww ws2)',
            h=self.num_heads, d=c // self.num_heads, hh=hp // self.ws,
            ww=wp // self.ws, ws1=self.ws, ws2=self.ws)
        attn = attn[:, :, :h, :w]
        out = (self.attn_x(F.pad(attn, pad=(0, 0, 0, 1), mode='reflect')) +
               self.attn_y(F.pad(attn, pad=(0, 1, 0, 0), mode='reflect')))
        out = out + local
        out = self.pad_out(out)
        out = self.proj(out)
        return out[:, :, :h, :w]


class Block(nn.Module):
    def __init__(self, dim=256, num_heads=16, mlp_ratio=4., qkv_bias=False,
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.ReLU6,
                 norm_layer=nn.BatchNorm2d, window_size=8):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = GlobalLocalAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias,
            window_size=window_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim, hidden_features=mlp_hidden_dim,
            out_features=dim, act_layer=act_layer, drop=drop)
        self.norm2 = norm_layer(dim)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class WF(nn.Module):
    def __init__(self, in_channels=128, decode_channels=128, eps=1e-8):
        super().__init__()
        self.pre_conv = Conv(in_channels, decode_channels, kernel_size=1)
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), True)
        self.eps = eps
        self.post_conv = ConvBNReLU(decode_channels, decode_channels, kernel_size=3)

    def forward(self, x, res):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        weights = nn.ReLU()(self.weights)
        fuse_weights = weights / (torch.sum(weights, dim=0) + self.eps)
        x = fuse_weights[0] * self.pre_conv(res) + fuse_weights[1] * x
        x = self.post_conv(x)
        return x


class FeatureRefinementHead(nn.Module):
    def __init__(self, in_channels=64, decode_channels=64):
        super().__init__()
        self.pre_conv = Conv(in_channels, decode_channels, kernel_size=1)
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), True)
        self.eps = 1e-8
        self.post_conv = ConvBNReLU(decode_channels, decode_channels, kernel_size=3)
        self.pa = nn.Sequential(
            nn.Conv2d(decode_channels, decode_channels, 3, padding=1,
                      groups=decode_channels),
            nn.Sigmoid())
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            Conv(decode_channels, decode_channels // 16, kernel_size=1),
            nn.ReLU6(),
            Conv(decode_channels // 16, decode_channels, kernel_size=1),
            nn.Sigmoid())
        self.shortcut = ConvBN(decode_channels, decode_channels, kernel_size=1)
        self.proj = SeparableConvBN(decode_channels, decode_channels, kernel_size=3)
        self.act = nn.ReLU6()

    def forward(self, x, res):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        weights = nn.ReLU()(self.weights)
        fuse_weights = weights / (torch.sum(weights, dim=0) + self.eps)
        x = fuse_weights[0] * self.pre_conv(res) + fuse_weights[1] * x
        x = self.post_conv(x)
        shortcut = self.shortcut(x)
        pa = self.pa(x) * x
        ca = self.ca(x) * x
        x = pa + ca
        x = self.proj(x) + shortcut
        return self.act(x)


class RS3Decoder(nn.Module):
    """UNetFormer-style decoder; last 1x1 cls is absent (mmseg `conv_seg`)."""

    def __init__(self, encoder_channels=(64, 128, 256, 512), decode_channels=64,
                 dropout=0.1, window_size=8):
        super().__init__()
        self.pre_conv = ConvBN(encoder_channels[-1], decode_channels, kernel_size=1)
        self.b4 = Block(dim=decode_channels, num_heads=8, window_size=window_size)
        self.b3 = Block(dim=decode_channels, num_heads=8, window_size=window_size)
        self.p3 = WF(encoder_channels[-2], decode_channels)
        self.b2 = Block(dim=decode_channels, num_heads=8, window_size=window_size)
        self.p2 = WF(encoder_channels[-3], decode_channels)
        self.p1 = FeatureRefinementHead(encoder_channels[-4], decode_channels)
        self.segmentation_head = nn.Sequential(
            ConvBNReLU(decode_channels, decode_channels),
            nn.Dropout2d(p=dropout, inplace=True))
        self._init_weight()

    def forward(self, res1, res2, res3, res4, h, w):
        x = self.b4(self.pre_conv(res4))
        x = self.p3(x, res3)
        x = self.b3(x)
        x = self.p2(x, res2)
        x = self.b2(x)
        x = self.p1(x, res1)
        x = self.segmentation_head(x)
        return F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)

    def _init_weight(self):
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class FusionAttention(nn.Module):
    def __init__(self, dim=256, ssmdims=256, num_heads=16, qkv_bias=False,
                 window_size=8, relative_pos_embedding=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // self.num_heads
        self.scale = head_dim ** -0.5
        self.ws = window_size
        self.relative_pos_embedding = relative_pos_embedding

        self.qkv = Conv(dim, 3 * dim, kernel_size=1, bias=qkv_bias)
        self.local1 = ConvBN(ssmdims, dim, kernel_size=3)
        self.local2 = ConvBN(ssmdims, dim, kernel_size=1)
        self.proj = SeparableConvBN(dim, dim, kernel_size=window_size)
        self.attn_x = nn.AvgPool2d(
            kernel_size=(window_size, 1), stride=1,
            padding=(window_size // 2 - 1, 0))
        self.attn_y = nn.AvgPool2d(
            kernel_size=(1, window_size), stride=1,
            padding=(0, window_size // 2 - 1))

        if self.relative_pos_embedding:
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * window_size - 1) * (2 * window_size - 1),
                            num_heads))
            coords_h = torch.arange(self.ws)
            coords_w = torch.arange(self.ws)
            coords = torch.stack(_meshgrid_ij(coords_h, coords_w))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = (
                coords_flatten[:, :, None] - coords_flatten[:, None, :])
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.ws - 1
            relative_coords[:, :, 1] += self.ws - 1
            relative_coords[:, :, 0] *= 2 * self.ws - 1
            relative_position_index = relative_coords.sum(-1)
            self.register_buffer('relative_position_index', relative_position_index)
            trunc_normal_(self.relative_position_bias_table, std=.02)

    def pad(self, x, ps):
        _, _, h, w = x.size()
        if w % ps != 0:
            x = F.pad(x, (0, ps - w % ps), mode='reflect')
        if h % ps != 0:
            x = F.pad(x, (0, 0, 0, ps - h % ps), mode='reflect')
        return x

    def pad_out(self, x):
        return F.pad(x, pad=(0, 1, 0, 1), mode='reflect')

    def forward(self, x, y):
        b, c, h, w = x.shape
        local = self.local2(y) + self.local1(y)
        x = self.pad(x, self.ws)
        _, _, hp, wp = x.shape
        qkv = self.qkv(x)
        q, k, v = rearrange(
            qkv,
            'b (qkv h d) (hh ws1) (ww ws2) -> qkv (b hh ww) h (ws1 ws2) d',
            h=self.num_heads, d=c // self.num_heads, hh=hp // self.ws,
            ww=wp // self.ws, qkv=3, ws1=self.ws, ws2=self.ws)
        dots = (q @ k.transpose(-2, -1)) * self.scale
        if self.relative_pos_embedding:
            relative_position_bias = self.relative_position_bias_table[
                self.relative_position_index.view(-1)].view(
                    self.ws * self.ws, self.ws * self.ws, -1)
            relative_position_bias = relative_position_bias.permute(
                2, 0, 1).contiguous()
            dots = dots + relative_position_bias.unsqueeze(0)
        attn = dots.softmax(dim=-1) @ v
        attn = rearrange(
            attn,
            '(b hh ww) h (ws1 ws2) d -> b (h d) (hh ws1) (ww ws2)',
            h=self.num_heads, d=c // self.num_heads, hh=hp // self.ws,
            ww=wp // self.ws, ws1=self.ws, ws2=self.ws)
        attn = attn[:, :, :h, :w]
        out = (self.attn_x(F.pad(attn, pad=(0, 0, 0, 1), mode='reflect')) +
               self.attn_y(F.pad(attn, pad=(0, 1, 0, 0), mode='reflect')))
        out = out + local
        out = self.pad_out(out)
        out = self.proj(out)
        return out[:, :, :h, :w]


class FusionBlock(nn.Module):
    def __init__(self, dim=256, ssmdims=256, num_heads=16, mlp_ratio=4.,
                 qkv_bias=False, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.ReLU6, norm_layer=nn.BatchNorm2d, window_size=8):
        super().__init__()
        self.normx = norm_layer(dim)
        self.normy = norm_layer(ssmdims)
        self.attn = FusionAttention(
            dim, ssmdims, num_heads=num_heads, qkv_bias=qkv_bias,
            window_size=window_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim, hidden_features=mlp_hidden_dim, out_features=dim,
            act_layer=act_layer, drop=drop)
        self.norm2 = norm_layer(dim)

    def forward(self, x, y):
        x = x + self.drop_path(self.attn(self.normx(x), self.normy(y)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class RS3MambaNet(nn.Module):
    """Same topology as SSRS `RS3Mamba` (ResNet stages + VSSM + fusion + decoder)."""

    def __init__(self,
                 in_channels=3,
                 stem_in_channels=None,
                 decode_channels=64,
                 dropout=0.1,
                 backbone_name='swsl_resnet18',
                 pretrained=True,
                 window_size=8,
                 vss_patch_size=2,
                 vss_depths=(2, 2, 9, 2),
                 vss_dims=(96, 192, 384, 768)):
        super().__init__()
        stem_in_channels = stem_in_channels or in_channels
        self._stem_in = stem_in_channels
        self.backbone = timm.create_model(
            backbone_name, features_only=True, output_stride=32,
            out_indices=(1, 2, 3, 4), pretrained=pretrained,
            in_chans=in_channels)
        self.conv1 = self.backbone.conv1
        self.bn1 = self.backbone.bn1
        self.act1 = self.backbone.act1
        self.maxpool = self.backbone.maxpool
        self.layers = nn.ModuleList([
            self.backbone.layer1, self.backbone.layer2,
            self.backbone.layer3, self.backbone.layer4])

        self.stem = nn.Sequential(
            nn.Conv2d(self._stem_in, 48, kernel_size=7, stride=2, padding=3),
            nn.InstanceNorm2d(48, eps=1e-5, affine=True),
        )
        self.vssm_encoder = VSSMEncoder(
            patch_size=vss_patch_size, in_chans=48, depths=vss_depths, dims=vss_dims)
        encoder_channels = self.backbone.feature_info.channels()
        ssm_dims = list(vss_dims)

        self.fuse = nn.ModuleList([
            FusionBlock(encoder_channels[i], ssm_dims[i])
            for i in range(4)])
        self.decoder = RS3Decoder(
            encoder_channels, decode_channels, dropout, window_size)

    def forward(self, x):
        h, w = x.size(-2), x.size(-1)
        x_ssm = x[:, : self._stem_in] if self._stem_in < x.size(1) else x
        ssmx = self.stem(x_ssm)
        vss_outs = self.vssm_encoder(ssmx)
        ress = []
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.maxpool(x)
        for i in range(len(self.layers)):
            x = self.layers[i](x)
            x = self.fuse[i](x, vss_outs[i + 1])
            ress.append(x)
        return self.decoder(ress[0], ress[1], ress[2], ress[3], h, w)


def load_rs3mamba_vssm_checkpoint(model, ckpt_path):
    """Load VMamba-Tiny style weights into `model.vssm_encoder` (SSRS mapping)."""
    skip_params = [
        'norm.weight', 'norm.bias', 'head.weight', 'head.bias',
        'patch_embed.proj.weight', 'patch_embed.proj.bias',
        'patch_embed.norm.weight', 'patch_embed.norm.bias']
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model_dict = model.state_dict()
    for k, v in state.items():
        if k in skip_params:
            continue
        kr = f'vssm_encoder.{k}'
        if 'downsample' in kr:
            i_ds = int(re.findall(r'layers\.(\d+)\.downsample', kr)[0])
            kr = kr.replace(f'layers.{i_ds}.downsample', f'downsamples.{i_ds}')
        if kr in model_dict and v.shape == model_dict[kr].shape:
            model_dict[kr] = v
    model.load_state_dict(model_dict)


@HEADS.register_module()
class R3SMamba(BaseDecodeHead):
    """SSRS RS3Mamba as full-image decode head (`mamba-ssm` CUDA scan optional; see module doc)."""

    def __init__(self,
                 in_channels=6,
                 stem_use_first_n_channels=None,
                 decode_channels=64,
                 dropout_ratio=0.1,
                 backbone_name='swsl_resnet18',
                 pretrained=True,
                 window_size=8,
                 vss_patch_size=2,
                 vss_depths=(2, 2, 9, 2),
                 vss_dims=(96, 192, 384, 768),
                 vss_pretrained=None,
                 align_corners=False,
                 **kwargs):
        stem_n = stem_use_first_n_channels or in_channels
        super().__init__(
            in_channels=in_channels,
            channels=decode_channels,
            align_corners=align_corners,
            **kwargs)
        self.net = RS3MambaNet(
            in_channels=in_channels,
            stem_in_channels=stem_n,
            decode_channels=decode_channels,
            dropout=dropout_ratio,
            backbone_name=backbone_name,
            pretrained=pretrained,
            window_size=window_size,
            vss_patch_size=vss_patch_size,
            vss_depths=vss_depths,
            vss_dims=vss_dims,
        )
        if vss_pretrained is not None:
            load_rs3mamba_vssm_checkpoint(self.net, vss_pretrained)

    def forward(self, inputs):
        x = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
        feat = self.net(x)
        return self.cls_seg(feat)
