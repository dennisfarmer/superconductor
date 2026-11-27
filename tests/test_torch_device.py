"""The "shared" device: the GPU only when nvidia-smi reports Default compute mode.
Does not need a GPU.

Run with `python tests/test_torch_device.py` (or pytest).
"""
import os
import subprocess
from contextlib import contextmanager

from superconductor_client import torch_device


@contextmanager
def patched(smi_stdout="Default\n", smi_error=None, state="ok", visible=None):
    """nvidia-smi prints `smi_stdout` (or raises `smi_error`), cuda_state() is `state`,
    CUDA_VISIBLE_DEVICES is `visible` (None: unset). Yields the nvidia-smi calls."""
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if smi_error:
            raise smi_error
        return subprocess.CompletedProcess(cmd, 0, stdout=smi_stdout, stderr="")

    saved = subprocess.run, torch_device.cuda_state, os.environ.get("CUDA_VISIBLE_DEVICES")
    subprocess.run, torch_device.cuda_state = run, (lambda: state)
    if visible is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible
    try:
        yield calls
    finally:
        subprocess.run, torch_device.cuda_state = saved[0], saved[1]
        if saved[2] is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved[2]


def test_shared_uses_the_gpu_in_default_mode():
    with patched("Default\n", state="ok"):
        assert torch_device.resolve_device("shared") == "cuda"


def test_shared_without_a_usable_gpu_is_cpu():
    with patched("Default\n", state="absent"):
        assert torch_device.resolve_device("shared") == "cpu"


def test_shared_leaves_an_exclusive_gpu_to_the_server():
    # free right now, but the music server needs it
    with patched("Exclusive_Process\n", state="ok"):
        assert torch_device.resolve_device("shared") == "cpu"
    with patched("Prohibited\n", state="ok"):
        assert torch_device.resolve_device("shared") == "cpu"


def test_shared_without_nvidia_smi_is_cpu():
    with patched(smi_error=FileNotFoundError("nvidia-smi"), state="ok"):
        assert torch_device.resolve_device("shared") == "cpu"


def test_compute_mode_asks_about_the_first_visible_gpu():
    with patched("Default\n", visible="1,0") as calls:
        assert torch_device.cuda_compute_mode() == "Default"
    assert calls[0][-2:] == ["-i", "1"]


def test_empty_visible_devices_hides_the_gpu():
    with patched("Default\n", visible="") as calls:
        assert torch_device.cuda_compute_mode() is None
    assert not calls


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
