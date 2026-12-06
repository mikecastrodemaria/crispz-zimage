"""Style -> LoRA with DiffSynth-Studio's Z-Image-i2L (prototype, step 1).

Runs in the ISOLATED .venv-i2l (install_i2l.bat / install_i2l.sh), never in the main
crispz venv: DiffSynth-Studio comes from git and wants its own transformers/peft, while
crispz pins diffusers to a commit and transformers < 5. The app will call this script as
a subprocess, so the two worlds never share an interpreter.

What it does:
  1..N style images -> SigLIP2-G384 + DINOv3-7B embeddings -> the i2L decoder -> a LoRA
  (rank 4 per image) for Z-Image BASE, saved as .safetensors in the diffusers layout that
  crispz's LoRA loader reads as is (see i2l_lora_convert.py).

Only the encoders and the i2L decoder are loaded to MAKE the LoRA: no Z-Image
transformer, no text encoder. --preview additionally renders one reference image with
DiffSynth's own pipeline (Z-Image base, LoRA on the positive branch only, the official
settings), to compare against what crispz produces with the same file.

VRAM modes (--vram):
  full      every model resident on the GPU (fastest, ~20 GB+ peak)
  balanced  one model on the GPU at a time, the others parked in RAM (default)
  low       layer-by-layer streaming from RAM (slowest, a few GB)

Usage:
  .venv-i2l/Scripts/python i2l/i2l_make_lora.py img1.jpg img2.jpg ... --name mystyle
  .venv-i2l/Scripts/python i2l/i2l_make_lora.py style_folder/ --vram low --report vram.json
  .venv-i2l/Scripts/python i2l/i2l_make_lora.py style_folder/ --preview "a cat on a stone"
"""
import argparse
import gc
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from i2l_lora_convert import summarize, to_diffusers  # noqa: E402

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
I2L_REPO = "DiffSynth-Studio/Z-Image-i2L"
ENCODERS_REPO = "DiffSynth-Studio/General-Image-Encoders"
BASE_REPO = "Tongyi-MAI/Z-Image"
TURBO_REPO = "Tongyi-MAI/Z-Image-Turbo"
# The official negative prompt of the i2L model card (English version).
NEGATIVE = ("yellowish, greenish, blurry, low resolution, low quality image, distorted limbs, "
            "eerie appearance, ugly, AI look, noise, grid artifacts, JPEG compression stripes, "
            "abnormal limbs, watermark, garbled text, meaningless characters")


def _log(msg):
    print(f"[i2l] {msg}", flush=True)


def collect_images(inputs):
    paths = []
    for p in inputs:
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                if f.lower().endswith(IMAGE_EXT):
                    paths.append(os.path.join(p, f))
        elif os.path.isfile(p):
            paths.append(p)
        else:
            raise SystemExit(f"[i2l] not found: {p}")
    if not paths:
        raise SystemExit("[i2l] no input image")
    return paths


def default_loras_dir():
    """loras_dir from config.txt when set, else ./loras (same rule as the app)."""
    cfg = os.path.join(ROOT, "config.txt")
    try:
        with open(cfg, encoding="utf-8") as f:
            d = json.load(f).get("loras_dir") or ""
        if d:
            return d
    except Exception:
        pass
    return os.path.join(ROOT, "loras")


class VramMeter:
    """Peak VRAM + wall time per phase. Two figures per phase: torch's own peak
    (max_memory_allocated, what the models really need) and the device-wide used memory
    (mem_get_info, what the driver sees: includes the CUDA context, the display, the
    other processes). On a WDDM card the second one is what decides a spill to RAM."""

    def __init__(self, torch):
        self.t = torch
        self.cuda = torch.cuda.is_available()
        self.phases = []

    def device_info(self):
        if not self.cuda:
            return {"device": "cpu"}
        free, total = self.t.cuda.mem_get_info()
        return {"device": self.t.cuda.get_device_name(0),
                "total_gb": round(total / 2**30, 2),
                "free_at_start_gb": round(free / 2**30, 2),
                "torch": self.t.__version__, "cuda": self.t.version.cuda,
                "platform": platform.platform()}

    def run(self, name, fn, *a, **kw):
        if self.cuda:
            self.t.cuda.synchronize()
            self.t.cuda.reset_peak_memory_stats()
        t0 = time.time()
        out = fn(*a, **kw)
        entry = {"phase": name, "seconds": round(time.time() - t0, 2)}
        if self.cuda:
            self.t.cuda.synchronize()
            free, total = self.t.cuda.mem_get_info()
            entry["torch_peak_gb"] = round(self.t.cuda.max_memory_allocated() / 2**30, 2)
            entry["device_used_gb"] = round((total - free) / 2**30, 2)
        self.phases.append(entry)
        _log(f"{name}: {entry}")
        return out


def vram_kwargs(mode, torch, device):
    """ModelConfig kwargs + vram_limit for a mode (DiffSynth's VRAM management)."""
    bf16 = torch.bfloat16
    if mode == "full":
        return {}, None
    if mode == "balanced":
        return {"offload_dtype": bf16, "offload_device": "cpu",
                "onload_dtype": bf16, "onload_device": device,
                "computation_dtype": bf16, "computation_device": device}, None
    # low: parameters stay in RAM, streamed to the GPU layer by layer
    return {"offload_dtype": bf16, "offload_device": "cpu",
            "onload_dtype": bf16, "onload_device": "cpu",
            "preparing_dtype": bf16, "preparing_device": device,
            "computation_dtype": bf16, "computation_device": device}, 0


def make_lora(args, torch, meter):
    from PIL import Image
    from diffsynth.pipelines.z_image import (
        ModelConfig, ZImagePipeline, ZImageUnit_Image2LoRADecode, ZImageUnit_Image2LoRAEncode)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        _log("WARNING: no CUDA device, this will be extremely slow")
    vk, vram_limit = vram_kwargs(args.vram, torch, device)
    common = {"local_model_path": args.models_dir, "download_source": args.source}
    configs = [
        ModelConfig(model_id=ENCODERS_REPO, origin_file_pattern="SigLIP2-G384/model.safetensors", **common, **vk),
        ModelConfig(model_id=ENCODERS_REPO, origin_file_pattern="DINOv3-7B/model.safetensors", **common, **vk),
        ModelConfig(model_id=I2L_REPO, origin_file_pattern="model.safetensors", **common, **vk),
    ]
    pipe = meter.run("load_encoders", ZImagePipeline.from_pretrained,
                     torch_dtype=torch.bfloat16, device=device, model_configs=configs,
                     tokenizer_config=None, vram_limit=vram_limit)
    images = [Image.open(p).convert("RGB") for p in args.images]

    enc = ZImageUnit_Image2LoRAEncode()
    with torch.no_grad():
        e_sig = meter.run("encode_siglip2", enc.encode_images_using_siglip2, pipe, images)
        e_dino = meter.run("encode_dinov3", enc.encode_images_using_dinov3, pipe, images)
        x = torch.concat([e_sig, e_dino], dim=-1)
        raw = meter.run("decode_lora", lambda: ZImageUnit_Image2LoRADecode().process(
            pipe, image2lora_x=x)["lora"])
    raw = {k: v.detach().to("cpu", torch.bfloat16).contiguous() for k, v in raw.items()}
    del pipe, enc, x, e_sig, e_dino
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return raw


def render_preview(args, torch, meter, raw_lora):
    """One reference render with DiffSynth itself: Z-Image base, LoRA on the positive
    branch only (asymmetric CFG), the official settings. The baseline crispz must match."""
    from diffsynth.pipelines.z_image import ModelConfig, ZImagePipeline

    device = "cuda"
    bf16 = torch.bfloat16
    # The hot-loading of a LoRA needs DiffSynth's VRAM management on the DiT.
    vk = {"offload_dtype": bf16, "offload_device": "cpu", "onload_dtype": bf16,
          "onload_device": "cpu", "preparing_dtype": bf16, "preparing_device": device,
          "computation_dtype": bf16, "computation_device": device}
    common = {"local_model_path": args.models_dir, "download_source": args.source}
    limit = torch.cuda.mem_get_info(device)[1] / 2**30 - 0.5 if args.vram != "low" else 0
    pipe = meter.run("load_zimage_base", ZImagePipeline.from_pretrained,
                     torch_dtype=bf16, device=device,
                     model_configs=[
                         ModelConfig(model_id=BASE_REPO, origin_file_pattern="transformer/*.safetensors", **common, **vk),
                         ModelConfig(model_id=TURBO_REPO, origin_file_pattern="text_encoder/*.safetensors", **common, **vk),
                         ModelConfig(model_id=TURBO_REPO, origin_file_pattern="vae/diffusion_pytorch_model.safetensors", **common, **vk),
                     ],
                     tokenizer_config=ModelConfig(model_id=TURBO_REPO, origin_file_pattern="tokenizer/", **common),
                     vram_limit=limit)
    lora = {k: v.to(device=device, dtype=bf16) for k, v in raw_lora.items()}
    img = meter.run("preview_render", pipe, prompt=args.preview, negative_prompt=NEGATIVE,
                    seed=args.seed, cfg_scale=4, num_inference_steps=args.steps,
                    positive_only_lora=lora, sigma_shift=8,
                    height=args.size, width=args.size)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description="Z-Image-i2L: style images -> LoRA (Z-Image base)")
    ap.add_argument("images", nargs="+", help="image files and/or folders (1 to ~8 images)")
    ap.add_argument("--name", default=None, help="LoRA file name (no extension)")
    ap.add_argument("--out", default=None, help="output .safetensors path (overrides --name)")
    ap.add_argument("--vram", choices=("full", "balanced", "low"), default="balanced")
    ap.add_argument("--models-dir", default=os.environ.get("DIFFSYNTH_MODEL_BASE_PATH")
                    or os.path.join(ROOT, "models-i2l"),
                    help="where DiffSynth downloads its models (default ./models-i2l)")
    ap.add_argument("--source", choices=("huggingface", "modelscope"), default="huggingface")
    ap.add_argument("--format", choices=("diffusers", "diffsynth"), default="diffusers",
                    help="diffusers = loads in crispz as is; diffsynth = raw i2L keys")
    ap.add_argument("--preview", default=None, metavar="PROMPT",
                    help="also render a reference image with DiffSynth (downloads Z-Image base)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--report", default=None, help="write the VRAM/timing report as JSON")
    args = ap.parse_args(argv)

    args.images = collect_images(args.images)
    if len(args.images) > 8:
        _log(f"WARNING: {len(args.images)} images; the model card uses 4 (rank grows by 4 per image)")
    name = args.name or "i2l_" + time.strftime("%Y%m%d_%H%M%S")
    out = args.out or os.path.join(default_loras_dir(), "i2l", name + ".safetensors")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    import torch
    from safetensors.torch import save_file

    meter = VramMeter(torch)
    info = meter.device_info()
    _log(f"{len(args.images)} image(s), vram={args.vram}, device={info}")
    t0 = time.time()
    raw = make_lora(args, torch, meter)

    sd = to_diffusers(raw) if args.format == "diffusers" else raw
    summ = summarize(raw)
    meta = {"crispz_i2l": "1", "format": args.format, "base_model": BASE_REPO,
            "source_model": I2L_REPO, "source_images": str(len(args.images)),
            "rank": str(summ["rank"]), "lora_pairs": str(summ["pairs"]),
            "recommended": "Z-Image base, cfg 4, 50 steps, sigma_shift 8, weight 1.0"}
    save_file(sd, out, metadata=meta)
    _log(f"saved {out} ({summ['pairs']} pairs, rank {summ['rank']}, {summ['blocks']})")

    if args.preview:
        if not torch.cuda.is_available():
            _log("preview skipped: needs CUDA")
        else:
            img = render_preview(args, torch, meter, raw)
            pv = os.path.splitext(out)[0] + "_preview.png"
            img.save(pv)
            _log(f"preview saved {pv}")

    report = {"device": info, "vram_mode": args.vram, "images": len(args.images),
              "total_seconds": round(time.time() - t0, 2), "phases": meter.phases,
              "lora": out, "lora_summary": summ}
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        _log(f"report written to {args.report}")
    print("I2L_RESULT " + json.dumps({"lora": out, "seconds": report["total_seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
