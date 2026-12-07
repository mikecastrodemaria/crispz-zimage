"""Unit tests for cz_i2l (Style -> LoRA backend): names, paths, auto mode, the result
line, and a full streamed run against a FAKE interpreter (no DiffSynth, no GPU).

Run:  .venv/Scripts/python tests/test_i2l_backend.py
"""
import os
import sys
import tempfile
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_i2l as I  # noqa: E402


def test_safe_name():
    assert I.safe_name("  My Style!.safetensors ") == "My_Style"
    assert I.safe_name("../../evil") == "evil"
    assert I.safe_name("") == ""
    assert len(I.safe_name("a" * 300)) == 80


def test_unique_path_never_overwrites():
    with tempfile.TemporaryDirectory() as d:
        p1 = I.unique_path(d, "s")
        assert p1.endswith("s.safetensors")
        open(p1, "w").close()
        p2 = I.unique_path(d, "s")
        assert p2.endswith("s_2.safetensors")
        open(p2, "w").close()
        assert I.unique_path(d, "s").endswith("s_3.safetensors")


def test_pick_mode():
    assert I.pick_mode("auto", 30.0) == "balanced"
    assert I.pick_mode("auto", 10.0) == "low"
    assert I.pick_mode("auto", None) == "low"
    assert I.pick_mode("full", 1.0) == "full"


def test_parse_result_and_slot_name():
    assert I.parse_result('I2L_RESULT {"lora": "x.safetensors", "seconds": 3}')["lora"] == "x.safetensors"
    assert I.parse_result("[i2l] hello") is None
    assert I.parse_result("I2L_RESULT {broken") is None
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "i2l", "s.safetensors")
        assert I.lora_slot_name(out, [d]) == "i2l/s.safetensors"
        assert I.lora_slot_name(out, [os.path.join(d, "other")]) is None


def _fake_python(folder, body):
    """A launcher the backend runs as if it were .venv-i2l's python: a real interpreter
    executing a small script that ignores SCRIPT and plays a scenario."""
    script = os.path.join(folder, "fake_i2l.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(body)
    if os.name == "nt":
        launcher = os.path.join(folder, "fake.bat")
        with open(launcher, "w") as f:
            f.write(f'@"{sys.executable}" "{script}" %*\n')
    else:
        launcher = os.path.join(folder, "fake.sh")
        with open(launcher, "w") as f:
            f.write(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
        os.chmod(launcher, 0o755)
    return launcher


OK_BODY = r'''
import json, sys
args = sys.argv[2:]            # argv[1] = the real i2l_make_lora.py path, ignored
out = args[args.index("--out") + 1]
mode = args[args.index("--vram") + 1]
open(out, "wb").close()
print("[i2l] mode", mode, flush=True)
print("I2L_RESULT " + json.dumps({"lora": out, "seconds": 1.0}), flush=True)
'''

FAIL_BODY = r'''
import sys
print("Traceback: boom", flush=True)
sys.exit(3)
'''


def _collect(gen):
    return list(gen)


def test_run_streams_and_holds_lock():
    with tempfile.TemporaryDirectory() as d:
        os.environ["CZ_I2L_PYTHON"] = _fake_python(d, OK_BODY)
        try:
            lock = threading.RLock()
            seen = {}

            def before():
                # runs in the worker with the lock held: another thread cannot take it
                got = []
                t = threading.Thread(target=lambda: got.append(lock.acquire(blocking=False)))
                t.start()
                t.join()
                seen["other_thread_got_lock"] = got[0]

            out = os.path.join(d, "lora.safetensors")
            items = _collect(I.run([__file__], out, "low", lock=lock, before=before))
            kinds = [k for k, _ in items]
            assert kinds[-1] == "done", items
            assert items[-1][1]["lora"] == out
            assert any("mode low" in str(v) for k, v in items if k == "log"), items
            assert seen["other_thread_got_lock"] is False
            assert lock.acquire(blocking=False), "lock not released after the run"
            lock.release()
            assert os.path.isfile(out)
        finally:
            os.environ.pop("CZ_I2L_PYTHON", None)


def test_run_reports_failure():
    with tempfile.TemporaryDirectory() as d:
        os.environ["CZ_I2L_PYTHON"] = _fake_python(d, FAIL_BODY)
        try:
            items = _collect(I.run([__file__], os.path.join(d, "x.safetensors"), "low"))
            assert items[-1][0] == "error" and "code 3" in items[-1][1], items
            assert any("boom" in str(v) for _, v in items)
        finally:
            os.environ.pop("CZ_I2L_PYTHON", None)


def test_not_installed():
    os.environ["CZ_I2L_PYTHON"] = os.path.join(tempfile.gettempdir(), "does-not-exist-i2l")
    try:
        ok, msg = I.available()
        assert not ok and "install_i2l" in msg
        items = _collect(I.run(["a.png"], "x.safetensors", "auto"))
        assert items == [("error", msg)]
    finally:
        os.environ.pop("CZ_I2L_PYTHON", None)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"OK {name}")
    print("all i2l backend tests passed")
