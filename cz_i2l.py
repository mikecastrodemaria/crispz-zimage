"""Style -> LoRA backend (DiffSynth-Studio Z-Image-i2L), UI-independent.

The model itself never runs in this process: DiffSynth lives in its own venv (.venv-i2l,
install_i2l.bat / .sh) and i2l/i2l_make_lora.py runs as a SUBPROCESS. This module only
finds that interpreter, builds the command line, streams the log and parses the result.

While the subprocess runs, crispz's _GPU_LOCK is held by a worker thread: no generation
can start on the same card in the meantime (the two would fight for VRAM and, on a WDDM
card, spill silently into system RAM). The lock is an RLock, i.e. thread-bound, so it is
taken and released by that single worker thread, never by the Gradio generator (whose
steps may run on different threads).

Measured on an RTX 5090, 4 images (2026-12-06): full 17.9 GB torch peak / 17 s;
balanced 12.5 GB / ~18 s; low 0.16 GB / 31 s.
"""
import json
import os
import queue
import re
import subprocess
import sys
import threading

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(ROOT, "i2l", "i2l_make_lora.py")
VENV_DIR = os.path.join(ROOT, ".venv-i2l")
RESULT_TAG = "I2L_RESULT "
MODES = ("auto", "balanced", "low", "full")
# 'auto' picks balanced when this much VRAM is FREE (DINOv3-7B = 12.5 GB peak, plus the
# CUDA context and a margin), else low (streams the weights, ~2 GB, ~2x slower).
BALANCED_MIN_FREE_GB = 16.0
MAX_IMAGES = 8


def venv_python():
    """The .venv-i2l interpreter, or None. CZ_I2L_PYTHON overrides it (tests, custom env)."""
    override = os.environ.get("CZ_I2L_PYTHON")
    if override:
        return override if os.path.isfile(override) else None
    for rel in (("Scripts", "python.exe"), ("bin", "python")):
        p = os.path.join(VENV_DIR, *rel)
        if os.path.isfile(p):
            return p
    return None


def available():
    """(ok, message) for the UI."""
    py = venv_python()
    if not py:
        inst = "install_i2l.bat" if os.name == "nt" else "./install_i2l.sh"
        return False, (f"Style -> LoRA is not installed. Run `{inst}` once (isolated "
                       ".venv-i2l, ~30 GB of models downloaded on the first run).")
    if not os.path.isfile(SCRIPT):
        return False, f"missing {SCRIPT}"
    return True, f"Ready ({py})."


def safe_name(name):
    """A file-system safe LoRA name: letters, digits, - _ . only, no extension."""
    name = (name or "").strip()
    name = re.sub(r"\.(safetensors|ckpt|pt)$", "", name, flags=re.I)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return name[:80]


def unique_path(folder, name):
    """folder/name.safetensors, or name_2, name_3... : an existing LoRA is never overwritten."""
    base = os.path.join(folder, name + ".safetensors")
    if not os.path.exists(base):
        return base
    i = 2
    while os.path.exists(os.path.join(folder, f"{name}_{i}.safetensors")):
        i += 1
    return os.path.join(folder, f"{name}_{i}.safetensors")


def pick_mode(requested, free_gb):
    """'auto' -> balanced or low from the FREE VRAM (None = unknown -> low, the safe one)."""
    if requested in ("balanced", "low", "full"):
        return requested
    if free_gb is not None and free_gb >= BALANCED_MIN_FREE_GB:
        return "balanced"
    return "low"


def free_vram_gb():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.mem_get_info()[0] / 2**30
    except Exception:
        pass
    return None


def build_command(py, images, out_path, mode, report=None):
    cmd = [py, SCRIPT, *images, "--out", out_path, "--vram", mode]
    if report:
        cmd += ["--report", report]
    return cmd


def parse_result(line):
    """{'lora': path, 'seconds': s} from the script's last line, else None."""
    if not line.startswith(RESULT_TAG):
        return None
    try:
        return json.loads(line[len(RESULT_TAG):])
    except ValueError:
        return None


def run(images, out_path, mode, lock=None, before=None):
    """Runs the script; yields ('log', line) for every output line, then ('done', result)
    or ('error', message). `lock`: held by the worker thread for the whole run.
    `before`: called by that thread once the lock is held (e.g. crispz's free_vram)."""
    py = venv_python()
    if not py:
        yield ("error", available()[1])
        return
    q = queue.Queue()

    def _worker():
        held = False
        try:
            if lock is not None:
                q.put(("log", "[ui] waiting for the GPU (a generation may be running)..."))
                lock.acquire()
                held = True
            if before is not None:
                before()
            m = pick_mode(mode, free_vram_gb())
            q.put(("log", f"[ui] VRAM mode: {m}"))
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            env.pop("PYTHONPATH", None)          # never leak crispz's paths into DiffSynth
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            proc = subprocess.Popen(build_command(py, images, out_path, m), cwd=ROOT, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace",
                                    creationflags=flags)
            result = None
            for line in proc.stdout:
                line = line.rstrip()
                r = parse_result(line)
                if r is not None:
                    result = r
                q.put(("log", line))
            rc = proc.wait()
            if rc == 0 and result:
                q.put(("done", result))
            else:
                q.put(("error", f"i2l_make_lora.py exited with code {rc}"))
        except Exception as e:
            q.put(("error", f"{type(e).__name__}: {e}"))
        finally:
            if held:
                lock.release()
            q.put(None)

    threading.Thread(target=_worker, name="i2l", daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        yield item


def lora_slot_name(out_path, lora_dirs):
    """The name the LoRA dropdowns use for out_path: relative to its loras folder, '/'
    separators (cz_pipeline.list_loras convention). None if it is outside every folder."""
    ap = os.path.normcase(os.path.abspath(out_path))
    for d in lora_dirs:
        if not d:
            continue
        ad = os.path.normcase(os.path.abspath(d))
        if ap.startswith(ad + os.sep):
            return os.path.relpath(os.path.abspath(out_path), os.path.abspath(d)).replace(os.sep, "/")
    return None


if __name__ == "__main__":       # quick manual check: python cz_i2l.py
    print(available()[1], file=sys.stderr)
