import torch
from torch import nn, einsum
from torch.nn import Module
from torch.amp import autocast

from einops import rearrange

def exists(val):
    return val is not None

class SinusoidalEmbeddings(Module):
    def __init__(
        self,
        dim,
        scale_base = None,
        use_xpos = False,
        theta = 10000
    ):
        super().__init__()
        self.dim = dim
        self.theta = theta

        inv_freq = 1. / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

        # xpos related

        self.use_xpos = use_xpos
        self.scale_base = scale_base

        assert not (use_xpos and not exists(scale_base)), 'scale base must be defined if using xpos'

        scale = (torch.arange(0, dim, 2) + 0.4 * dim) / (1.4 * dim)
        self.register_buffer('scale', scale, persistent = False)

    @autocast('cuda', enabled = False)
    def forward(self, x):
        seq_len, device, dtype = x.shape[-2], x.device, x.dtype

        # when the input is double precision, derive the frequencies in double precision on the fly
        # so that positions are exact. otherwise use the (single precision) buffers, as before

        use_double = dtype == torch.float64

        if use_double:
            inv_freq = 1. / (self.theta ** (torch.arange(0, self.dim, 2, device = device, dtype = torch.float64) / self.dim))
        else:
            inv_freq = self.inv_freq

        freq_dtype = inv_freq.dtype

        t = torch.arange(seq_len, device = x.device).type_as(inv_freq)
        freqs = torch.einsum('i , j -> i j', t, inv_freq)
        freqs =  torch.cat((freqs, freqs), dim = -1)

        if not self.use_xpos:
            return freqs, torch.ones(1, device = device, dtype = freq_dtype)

        if use_double:
            base_scale = (torch.arange(0, self.dim, 2, device = device, dtype = torch.float64) + 0.4 * self.dim) / (1.4 * self.dim)
        else:
            base_scale = self.scale

        power = (t - (seq_len // 2)) / self.scale_base
        scale = base_scale ** rearrange(power, 'n -> n 1')
        scale = torch.cat((scale, scale), dim = -1)

        return freqs, scale

def rotate_half(x):
    x = rearrange(x, 'b ... (r d) -> b ... r d', r = 2)
    x1, x2 = x.unbind(dim = -2)
    return torch.cat((-x2, x1), dim = -1)

@autocast('cuda', enabled = False)
def apply_rotary_pos_emb(q, k, freqs, scale = 1, q_offset = None):
    q_len = q.shape[-2]

    # the queries do not necessarily line up with the tail of `freqs`
    # (e.g. when the gathered key window looks forward at well)
    # in which case the caller passes the offset of the query window within `freqs`

    q_slice = slice(-q_len, None) if not exists(q_offset) else slice(q_offset, q_offset + q_len)

    q_freqs = freqs[..., q_slice, :]

    inv_scale = scale ** -1

    if isinstance(scale, torch.Tensor) and scale.ndim == 2:
        scale = scale[..., q_slice, :]

    q = (q * q_freqs.cos() * scale) + (rotate_half(q) * q_freqs.sin() * scale)
    k = (k * freqs.cos() * inv_scale) + (rotate_half(k) * freqs.sin() * inv_scale)
    return q, k
