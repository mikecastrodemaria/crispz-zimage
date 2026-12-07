# Style -> LoRA (Z-Image-i2L)

Turns 1 to ~8 style images into a Z-Image LoRA in one forward pass, no training, with
[DiffSynth-Studio/Z-Image-i2L](https://huggingface.co/DiffSynth-Studio/Z-Image-i2L)
(Apache-2.0). The LoRA lands in `loras/i2l/` and loads in crispz-zimage like any other
LoRA.

## Why a separate environment

i2L only exists in DiffSynth-Studio (installed from git). crispz-zimage pins diffusers to a
commit and `transformers<5`. Mixing both in one venv is a lottery, so DiffSynth lives in
`.venv-i2l` and the app will call `i2l_make_lora.py` as a subprocess. The main `.venv` is
never touched.

## Install (once)

```
install_i2l.bat          (Windows)
./install_i2l.sh         (Linux / WSL)
```

Needs Python 3.10+ and git. The models (SigLIP2-G384, DINOv3-7B, i2L decoder, ~20 GB)
download on the first run into `models-i2l/` (gitignored). `--source modelscope` if Hugging
Face is slow.

## From the app

Tab **Style -> LoRA** (next to Face Swap): drop the images, give a name, **Make LoRA**. The
LoRA is written to `<loras_dir>/i2l/` and loaded in slot 1. VRAM mode `auto` picks
`balanced` when 16 GB or more are free, else `low`. The crispz model can be unloaded first
(checkbox, on by default); no generation runs while the LoRA is being made.

## Make a LoRA from the command line

```
i2l_make_lora.bat path\to\style_folder --name mystyle
i2l_make_lora.bat a.jpg b.jpg c.jpg d.jpg --name mystyle --vram low
```

| `--vram`   | What stays on the GPU                     | Peak / time (measured)   |
|------------|-------------------------------------------|--------------------------|
| `full`     | every model                               | 17.9 GB torch / 17 s     |
| `balanced` | one model at a time (default)             | 12.5 GB torch / ~18 s    |
| `low`      | layer-by-layer streaming from RAM         | 0.16 GB torch / 31 s     |

Measured on an RTX 5090 (WDDM, display on), 4 images, models already cached.

`--report vram.json` writes the per-phase peak VRAM (torch's own peak and the device-wide
used memory) and timings. `--preview "a prompt"` also renders one reference image with
DiffSynth itself (Z-Image base, LoRA on the positive branch only, cfg 4, 50 steps,
sigma_shift 8): it downloads Z-Image base (~12 GB) + the Turbo text encoder/VAE.

## Use it in crispz-zimage

The LoRA targets **Z-Image base**, not Turbo. Recommended: base checkpoint, guidance 4,
~50 steps (30 is often enough), LoRA weight 1.0. Turbo compatibility is not documented by
the authors: that is part of what step 3 measures.

The file is written in the diffusers layout (`transformer.layers.N.attention.to_q.lora_A.weight`,
no alpha = scale 1, exactly DiffSynth's W + B·A). `--format diffsynth` keeps the raw keys.

## Notes

- Rank = 4 per input image (the per-image LoRAs are concatenated, A scaled by 1/N).
- Images are center-cropped/resized to 1024x1024 by the encoders.
- Differences with DiffSynth's own render: crispz applies the LoRA to both CFG branches;
  DiffSynth applies it to the positive branch only. `--preview` is the reference to
  compare against.
