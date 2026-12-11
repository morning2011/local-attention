import pytest

import torch
from local_attention.local_attention import LocalAttention
from local_attention.rotary import SinusoidalEmbeddings, apply_rotary_pos_emb
from local_attention.transformer import LocalMHA, DynamicPositionBias

@pytest.mark.parametrize('use_rotary_pos_emb', (True, False))
@pytest.mark.parametrize('use_attn_bias', (True, False))
@pytest.mark.parametrize('exact_windowsize', (True, False))
@pytest.mark.parametrize('window_size', (128, 1000))
def test_cache(
    use_rotary_pos_emb,
    use_attn_bias,
    exact_windowsize,
    window_size
):

    attn_bias = None
    if use_attn_bias:
        attn_bias_mlp = DynamicPositionBias(
            dim = 32,
            heads = 8
        )

        attn_bias_mlp.eval()
        attn_bias = attn_bias_mlp(window_size, window_size * 2)

    mha = LocalMHA(
      dim = 512,
      heads = 8,
      gate_values_per_head = False,
      window_size = window_size,
      exact_windowsize = exact_windowsize,
      use_rotary_pos_emb = use_rotary_pos_emb,
      causal = True
    )

    mha.eval()

    seq = torch.randn(2, 1000, 512)

    _, cache = mha(seq, return_cache = True)

    next_token = torch.randn(2, 1, 512)
    seq_with_next_token = torch.cat((seq, next_token), dim = 1)

    out_without_cache = mha(seq_with_next_token, attn_bias = attn_bias)[:, -1]
    out_with_cache = mha(next_token, cache = cache, attn_bias = attn_bias)[:, -1]

    assert torch.allclose(out_without_cache, out_with_cache, atol = 1e-6)

def full_attention(
    q, k, v,
    window_size,
    causal,
    look_backward,
    look_forward,
    dim_head,
    use_xpos = False,
    xpos_scale_base = None
):
    """Reference dense attention, restricted to the same visible window, with rope by absolute position."""

    rel_pos = SinusoidalEmbeddings(dim_head, use_xpos = use_xpos, scale_base = xpos_scale_base).to(q.dtype)

    freqs, xpos_scale = rel_pos(torch.zeros(1, q.shape[-2], dim_head, dtype = q.dtype))
    q, k = apply_rotary_pos_emb(q, k, freqs, scale = xpos_scale)

    n = q.shape[-2]
    sim = torch.einsum('b h i d, b h j d -> b h i j', q, k) * (dim_head ** -0.5)

    i = torch.arange(n, device = q.device)
    backward = i[:, None] - i[None, :]

    if causal:
        visible = (backward >= 0) & (backward <= window_size * look_backward)
    else:
        visible = (backward <= window_size * look_backward) & (backward >= -window_size * look_forward)

    sim = sim.masked_fill(~visible, -torch.finfo(sim.dtype).max)
    return torch.einsum('b h i j, b h j d -> b h i d', sim.softmax(dim = -1), v)


@pytest.mark.parametrize('causal', (True, False))
@pytest.mark.parametrize('look_backward', (1, 2))
@pytest.mark.parametrize('look_forward', (0, 1, 2))
@pytest.mark.parametrize('use_xpos', (True, False))
def test_rotary_matches_full_attention(
    causal,
    look_backward,
    look_forward,
    use_xpos
):
    if causal and look_forward > 0:
        return

    window_size = 4
    seq_len = 40
    dim_head = 8

    torch.manual_seed(0)

    q = torch.randn(1, 2, seq_len, dim_head, dtype = torch.float64)
    k = torch.randn(1, 2, seq_len, dim_head, dtype = torch.float64)
    v = torch.randn(1, 2, seq_len, dim_head, dtype = torch.float64)

    attn = LocalAttention(
        window_size = window_size,
        causal = causal,
        look_backward = look_backward,
        look_forward = look_forward,
        exact_windowsize = True,
        dim = dim_head,
        scale = dim_head ** -0.5,
        use_xpos = use_xpos,
        xpos_scale_base = window_size // 2
    )

    out = attn(q, k, v)

    expected = full_attention(
        q, k, v,
        window_size = window_size,
        causal = causal,
        look_backward = look_backward,
        look_forward = look_forward,
        dim_head = dim_head,
        use_xpos = use_xpos,
        xpos_scale_base = window_size // 2
    )

    assert (out - expected).abs().max().item() < 1e-10
