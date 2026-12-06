# Style -> LoRA (Z-Image-i2L) : prototype, step 1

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

## Make a LoRA

```
i2l_make_lora.bat path\to\style_folder --name mystyle
i2l_make_lora.bat a.jpg b.jpg c.jpg d.jpg --name mystyle --vram low
```

| `--vram`   | What stays on the GPU                     | Expected peak (estimate) |
|------------|-------------------------------------------|--------------------------|
| `full`     | every model                               | ~20 GB+                  |
| `balanced` | one model at a time (default)             | ~14-16 GB (DINOv3-7B)    |
| `low`      | layer-by-layer streaming from RAM         | a few GB, slowest        |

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
