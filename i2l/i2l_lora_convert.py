"""Key conversion for the LoRAs produced by DiffSynth-Studio's Z-Image-i2L.

Pure Python on purpose: no torch import, no diffsynth import. It runs in the isolated
.venv-i2l (i2l_make_lora.py) AND in the main crispz venv (tests), and works on any
mapping {key: tensor-like}.

What i2L outputs (DiffSynth / PEFT internal naming, rank 4 per input image, the images
concatenated along the rank by diffsynth.utils.lora.merge_lora):

    layers.12.attention.to_q.lora_A.default.weight        [rank, 3840]
    layers.12.attention.to_q.lora_B.default.weight        [3840, rank]
    noise_refiner.0.feed_forward.w1.lora_A.default.weight ...
    context_refiner.1.attention.to_out.0.lora_B.default.weight ...

DiffSynth applies it as W + B @ A (scale 1, no alpha). The module names are the SAME as
diffusers' ZImageTransformer2DModel (attention.to_q/to_k/to_v/to_out.0,
feed_forward.w1/w2/w3, layers / noise_refiner / context_refiner), so the conversion is a
rename only:

    transformer.layers.12.attention.to_q.lora_A.weight

No `.alpha` is written: diffusers then uses lora_alpha = rank -> a scale of 1.0, i.e.
exactly DiffSynth's behaviour. The file loads through the plain load_lora_weights path
(no converter, no crispz repair).
"""
import re

TARGET_PREFIX = "transformer."
_BLOCKS = ("layers", "noise_refiner", "context_refiner")
_MODULES = ("attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0",
            "feed_forward.w1", "feed_forward.w2", "feed_forward.w3")
_KEY_RE = re.compile(
    r"^(?:diffusion_model\.|transformer\.)?"
    r"(?P<block>" + "|".join(_BLOCKS) + r")\.(?P<idx>\d+)\."
    r"(?P<module>" + "|".join(re.escape(m) for m in _MODULES) + r")\."
    r"lora_(?P<ab>[AB])\.(?:default\.)?weight$"
)


class I2LKeyError(ValueError):
    """A key that is not part of the known i2L output layout."""


def convert_key(key):
    """'layers.3.attention.to_q.lora_A.default.weight' -> diffusers key. Raises I2LKeyError."""
    m = _KEY_RE.match(key)
    if not m:
        raise I2LKeyError(f"unexpected i2L LoRA key: {key!r}")
    return (f"{TARGET_PREFIX}{m['block']}.{m['idx']}.{m['module']}"
            f".lora_{m['ab']}.weight")


def to_diffusers(state_dict):
    """Renames a whole i2L state dict to the diffusers Z-Image layout.

    Strict: an unknown key raises instead of being dropped silently (a LoRA that loads
    with half its layers missing looks like 'a weak style', not like a bug). Checks that
    every lora_A has its lora_B and that their ranks agree when shapes are available.
    """
    out = {}
    for k, v in state_dict.items():
        nk = convert_key(k)
        if nk in out:
            raise I2LKeyError(f"two keys map onto {nk!r}")
        out[nk] = v
    for k in out:
        if ".lora_A." in k:
            kb = k.replace(".lora_A.", ".lora_B.")
            if kb not in out:
                raise I2LKeyError(f"lora_A without lora_B: {k!r}")
            a, b = out[k], out[kb]
            sa, sb = getattr(a, "shape", None), getattr(b, "shape", None)
            if sa is not None and sb is not None and len(sa) == 2 and len(sb) == 2:
                if sa[0] != sb[1]:
                    raise I2LKeyError(f"rank mismatch on {k!r}: A{tuple(sa)} vs B{tuple(sb)}")
        elif ".lora_B." in k and k.replace(".lora_B.", ".lora_A.") not in out:
            raise I2LKeyError(f"lora_B without lora_A: {k!r}")
    return out


def summarize(state_dict):
    """{'pairs': n, 'rank': r or None, 'blocks': {'layers': 30, ...}} for logs/metadata."""
    blocks, rank, pairs = {}, None, 0
    for k, v in state_dict.items():
        m = _KEY_RE.match(k)
        if not m or m["ab"] != "A":
            continue
        pairs += 1
        blocks.setdefault(m["block"], set()).add(int(m["idx"]))
        shape = getattr(v, "shape", None)
        if shape is not None and len(shape) == 2:
            rank = int(shape[0])
    return {"pairs": pairs, "rank": rank,
            "blocks": {b: len(ix) for b, ix in sorted(blocks.items())}}
