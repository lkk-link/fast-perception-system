"""Build the read-only surface kernel for the current checkout and CUDA device."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "app/surface_links.cu"
LIB = HERE / "libn8_surface.so"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def target(workstation_test):
    arch = platform.machine()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the selected Python environment")
    capability = torch.cuda.get_device_capability()
    allowed = ("x86_64", (12, 0)) if workstation_test else ("aarch64", (8, 7))
    if (arch, capability) != allowed:
        raise RuntimeError(f"Expected {allowed}, found {(arch, capability)}")
    return arch, "sm_%d%d" % capability


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workstation-test", action="store_true",
                        help="Only for the 5090 regression test, never deploy its output")
    args = parser.parse_args()
    arch, gpu = target(args.workstation_test)
    nvcc = Path(os.environ["CUDA_HOME"]) / "bin/nvcc"
    version = subprocess.check_output([str(nvcc), "--version"], text=True)
    expected = json.loads((HERE.parent / "n8p_verified_inputs.json").read_bytes())
    if sha(SOURCE) != expected["app/surface_links.cu"]:
        raise RuntimeError("N8-P CUDA source differs from verified candidate")
    flags = ["-O3", "-std=c++17", "-arch=" + gpu, "--shared", "-Xcompiler=-fPIC"]
    with tempfile.TemporaryDirectory(dir=HERE) as scratch:
        tmp = Path(scratch) / LIB.name
        subprocess.run([str(nvcc), *flags, str(SOURCE), "-o", str(tmp)], check=True)
        ctypes.CDLL(str(tmp)).surface_links
        record = dict(host=arch, gpu=gpu, device=torch.cuda.get_device_name(),
                      torch=torch.__version__, torch_cuda=torch.version.cuda,
                      nvcc=version.strip(), flags=flags, source_sha256=sha(SOURCE),
                      library_sha256=sha(tmp), workstation_test=args.workstation_test)
        manifest = Path(scratch) / "build_manifest.json"
        manifest.write_text(json.dumps(record, indent=2) + "\n")
        tmp.replace(LIB)
        manifest.replace(HERE / manifest.name)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
