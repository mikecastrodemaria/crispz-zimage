"""Unit tests for i2l/i2l_lora_convert.py (Style -> LoRA, Z-Image-i2L).

Two guards:
  1. the rename DiffSynth -> diffusers is exact, strict and keeps A/B paired;
  2. the renamed keys match the REAL module names of diffusers' ZImageTransformer2DModel
     (a tiny config, no weights downloaded) and load through the pipe's own
     load_lora_weights path without being dropped.

Run:  .venv/Scripts/python tests/test_i2l_convert.py
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "i2l"))

import torch  # noqa: E402

import i2l_lora_convert as C  # noqa: E402

MODULES = ["attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0",
           "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]


def _i2l_sd(dim, hidden, n_layers=2, n_refiner=1, rank=8):
    """A synthetic state dict with the exact key layout i2L emits."""
    shapes = {"attention.to_q": (dim, dim), "attention.to_k": (dim, dim),
              "attention.to_v": (dim, dim), "attention.to_out.0": (dim, dim),
              "feed_forward.w1": (dim, hidden), "feed_forward.w2": (hidden, dim),
              "feed_forward.w3": (dim, hidden)}
    sd = {}
    for block, n in (("layers", n_layers), ("noise_refiner", n_refiner),
                     ("context_refiner", n_refiner)):
        for i in range(n):
            for m in MODULES:
                d_in, d_out = shapes[m]
                sd[f"{block}.{i}.{m}.lora_A.default.weight"] = torch.randn(rank, d_in) * 0.01
                sd[f"{block}.{i}.{m}.lora_B.default.weight"] = torch.randn(d_out, rank) * 0.01
    return sd


def test_convert_key():
    assert C.convert_key("layers.12.attention.to_q.lora_A.default.weight") == \
        "transformer.layers.12.attention.to_q.lora_A.weight"
    assert C.convert_key("context_refiner.1.attention.to_out.0.lora_B.default.weight") == \
        "transformer.context_refiner.1.attention.to_out.0.lora_B.weight"
    assert C.convert_key("noise_refiner.0.feed_forward.w2.lora_A.weight") == \
        "transformer.noise_refiner.0.feed_forward.w2.lora_A.weight"
    for bad in ("layers.0.attention.qkv.lora_A.default.weight",
                "layers.0.adaLN_modulation.0.lora_A.default.weight",
                "layers.x.attention.to_q.lora_A.default.weight"):
        try:
            C.convert_key(bad)
        except C.I2LKeyError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_to_diffusers_strict():
    sd = _i2l_sd(16, 32)
    out = C.to_diffusers(sd)
    assert len(out) == len(sd)
    assert all(k.startswith("transformer.") and ".default." not in k for k in out)
    s = C.summarize(sd)
    assert s["rank"] == 8 and s["pairs"] == len(sd) // 2, s
    assert s["blocks"] == {"context_refiner": 1, "layers": 2, "noise_refiner": 1}, s
    lone = dict(sd)
    lone.pop("layers.0.attention.to_q.lora_B.default.weight")
    try:
        C.to_diffusers(lone)
        raise AssertionError("missing lora_B accepted")
    except C.I2LKeyError:
        pass
    bad_rank = dict(sd)
    bad_rank["layers.0.attention.to_q.lora_B.default.weight"] = torch.zeros(16, 3)
    try:
        C.to_diffusers(bad_rank)
        raise AssertionError("rank mismatch accepted")
    except C.I2LKeyError:
        pass


def _tiny_transformer():
    try:
        from diffusers import ZImageTransformer2DModel
    except Exception as e:
        print(f"SKIP diffusers ZImageTransformer2DModel unavailable: {e}")
        return None
    import inspect
    params = inspect.signature(ZImageTransformer2DModel.__init__).parameters
    cfg = dict(dim=64, n_layers=2, n_refiner_layers=1, n_heads=2, n_kv_heads=2,
               cap_feat_dim=32, axes_dims=[8, 12, 12], axes_lens=[64, 32, 32])
    cfg = {k: v for k, v in cfg.items() if k in params}
    return ZImageTransformer2DModel(**cfg)


def test_keys_match_diffusers_modules():
    model = _tiny_transformer()
    if model is None:
        return
    names = {n for n, _ in model.named_modules()}
    dim = model.config.dim if hasattr(model.config, "dim") else 64
    hidden = None
    for n, mod in model.named_modules():
        if n.endswith("layers.0.feed_forward.w1"):
            hidden = mod.out_features
    assert hidden, "feed_forward.w1 not found: diffusers Z-Image layout changed"
    n_ref = len(model.noise_refiner)
    out = C.to_diffusers(_i2l_sd(dim, hidden, n_layers=len(model.layers), n_refiner=n_ref))
    missing = sorted({k.removeprefix("transformer.").rsplit(".lora_", 1)[0] for k in out}
                     - names)
    assert not missing, f"i2L targets absent from diffusers: {missing[:5]}"
    # Shapes agree with the real Linear layers.
    mods = dict(model.named_modules())
    for k, v in out.items():
        mod = mods[k.removeprefix("transformer.").rsplit(".lora_", 1)[0]]
        if ".lora_A." in k:
            assert v.shape[1] == mod.in_features, k
        else:
            assert v.shape[0] == mod.out_features, k


def test_loads_through_peft():
    """The converted file injects an adapter into EVERY target (nothing dropped)."""
    model = _tiny_transformer()
    if model is None:
        return
    try:
        from diffusers.loaders.lora_pipeline import ZImageLoraLoaderMixin
        from safetensors.torch import load_file, save_file
    except Exception as e:
        print(f"SKIP lora loader unavailable: {e}")
        return
    hidden = [m.out_features for n, m in model.named_modules()
              if n.endswith("layers.0.feed_forward.w1")][0]
    dim = model.config.dim
    out = C.to_diffusers(_i2l_sd(dim, hidden, n_layers=len(model.layers),
                                 n_refiner=len(model.noise_refiner)))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "i2l.safetensors")
        save_file(out, p)
        sd = ZImageLoraLoaderMixin.lora_state_dict(d, weight_name="i2l.safetensors")
        if isinstance(sd, tuple):
            sd = sd[0]
        assert set(sd) == set(load_file(p)), "the loader rewrote/dropped keys"

        class _Pipe(ZImageLoraLoaderMixin):
            transformer_name = "transformer"
            hf_device_map = None
            components = {}

            def __init__(self, t):
                self.transformer = t

        pipe = _Pipe(model)
        pipe.load_lora_weights(d, weight_name="i2l.safetensors", adapter_name="i2l")
    wrapped = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and "i2l" in m.lora_A]
    assert len(wrapped) == len(out) // 2, (len(wrapped), len(out) // 2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"OK {name}")
    print("all i2l convert tests passed")
