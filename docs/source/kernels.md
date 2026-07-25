# cuEquivariance Kernels 

OF3 supports cuEquivariance [triangle_multiplicative_update](https://docs.nvidia.com/cuda/cuequivariance/api/generated/cuequivariance_torch.triangle_multiplicative_update.html) and [triangle_attention](https://docs.nvidia.com/cuda/cuequivariance/api/generated/cuequivariance_torch.triangle_attention.html) kernels which can speed up inference/training of the model.
Note: cuEquivariance acceleration can be used while DeepSpeed acceleration is enabled. 
      cuEquivariance would take precedence, and then would fall back to either DeepSpeed (if enabled) or PyTorch for the shapes it does not handle efficiently.
      Notably, it would fall back for shorter sequences (threshold controlled by `CUEQ_TRIATTN_FALLBACK_THRESHOLD` environment variable), and for shapes with hidden dimension > 128 (diffusion transformer shapes).

To enable cuequivariance with pixi, use the `openfold3-cuda12-pypi` or `openfold3-cuda13-pypi` environment. Below is a example inference command

```bash
pixi run -e openfold3-cuda12-pypi \
  run_openfold predict --query-json=query_ubiquitin.json  --runner-yaml=cuequivariance.yml
```

For other workflows, cuequivariance must first be installed with the cuequivariance optional dependency, e.g.

```bash
pip install openfold3[cuequivariance]
```

Then, to enable these kernels via the runner.yaml, add the following:

```yaml
# cuequivariance.yml
model_update:
  presets: 
    - "predict"
    - "low_mem"  # for lower memory systems
  custom:
    settings:
      memory:
        eval:
          use_cueq_triangle_kernels: true
          use_deepspeed_evo_attention: true  # set this to False to use cueq only
```

This runner.yml is specifically for inference, but similar settings can be used for training. 

## Attention pair bias

OF3 also supports the cuEquivariance [attention_pair_bias](https://docs.nvidia.com/cuda/cuequivariance/api/generated/cuequivariance_torch.attention_pair_bias.html) op, which runs a whole `AttentionPairBias` layer (AF3 Algorithm 24) as a single call: the LayerNorm of the single representation, the q/k/v/gate projections, the pair bias `Linear(LayerNorm(z))`, the masked softmax attention, the output gate and the output projection. It consumes the layer's own parameters, so it needs no checkpoint changes and can be toggled on a trained model.

Enable it with a separate flag, since its support envelope differs from the triangle kernels:

```yaml
model_update:
  custom:
    settings:
      memory:
        eval:
          use_cueq_attention_pair_bias: true
```

This flag is independent of `use_cueq_triangle_kernels`; the two can be enabled together. Where it applies, it takes precedence over the other kernel options for that layer.

It covers the Pairformer trunk and the confidence Pairformer only. The diffusion transformer and the atom transformer keep the eager path and fall back silently, because the op applies a fixed LayerNorm to the single representation, whereas those layers use AdaLN, a per-token affine derived from the single embedding `s` that cannot be folded into static LayerNorm weights. Layers requesting high precision attention also fall back, as the op has no fp32-softmax mode.

The op does support multiplicity, that is several single representations sharing one pair representation, and this adapter passes those shapes through. Note only that the fused whole-operation kernel is restricted to multiplicity 1; higher multiplicities are still handled, by the pair projection plus attention route.

Like the triangle kernels, the op falls back to its own native PyTorch implementation for short sequences (threshold controlled by the `CUEQ_ATTENTION_PAIR_BIAS_FALLBACK_THRESHOLD` environment variable) and for devices, dtypes and shapes outside its measured envelope. Its fastest routes require BF16 or FP16 activations on H100 or B200.
