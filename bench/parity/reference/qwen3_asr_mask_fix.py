"""Pass qwen-asr 0.0.6's ragged audio windows to attention on the CPU.

The package asks for eager attention, but its audio tower ends up with sdpa.
Neither gets a mask: only flash attention receives the windows.
"""

REVISION = "synapse-qwen3-asr-mask-fix-v1"


def install(tower):
    import torch

    if tower.config._attn_implementation not in ("eager", "sdpa"):
        raise ValueError("the CPU audio mask fix requires eager or sdpa attention")
    forward = tower.forward
    mask = None

    def layer_inputs(_layer, args, kwargs):
        nonlocal mask
        hidden_states, cu_seqlens = args
        # A single window is already unrestricted. Keep its numerical path
        # unchanged, including the absence of an additive zero in the scores.
        if cu_seqlens.numel() <= 2:
            return args, kwargs
        if mask is None:
            mask = tower._prepare_attention_mask(hidden_states, cu_seqlens)
            first_boundary = int(cu_seqlens[1])
            assert mask[0, 0, first_boundary - 1, first_boundary] <= torch.finfo(mask.dtype).min
        return args, {**kwargs, "attention_mask": mask}

    def masked_forward(*args, **kwargs):
        nonlocal mask
        try:
            return forward(*args, **kwargs)
        finally:
            # Share the mask across layers, not across recordings.
            mask = None

    handles = [layer.register_forward_pre_hook(layer_inputs, with_kwargs=True) for layer in tower.layers]
    tower.forward = masked_forward

    def remove():
        for handle in handles:
            handle.remove()
        tower.forward = forward

    return remove
