import ast
import functools
import os
import re
import subprocess
import warnings
from pathlib import Path

from packaging.version import Version, parse
from setuptools import find_packages, setup

import torch
from torch.utils.cpp_extension import (
    BuildExtension,
    CUDAExtension,
    CUDA_HOME,
)


this_dir = os.path.dirname(os.path.abspath(__file__))


@functools.lru_cache(maxsize=None)
def cuda_archs() -> str:
    return os.getenv("torch_lap_cuda_ARCHS", "75;80;86;89;90;100;120").split(";")


def get_cuda_bare_metal_version(cuda_dir):
    raw_output = subprocess.check_output(
        [cuda_dir + "/bin/nvcc", "-V"], universal_newlines=True
    )
    output = raw_output.split()
    release_idx = output.index("release") + 1
    bare_metal_version = parse(output[release_idx].split(",")[0])

    return raw_output, bare_metal_version


def check_if_cuda_home_none(global_option: str) -> None:
    if CUDA_HOME is not None:
        return
    # warn instead of error because user could be downloading prebuilt wheels, so nvcc won't be necessary
    # in that case.
    warnings.warn(
        f"{global_option} was requested, but nvcc was not found.  Are you sure your environment has nvcc available?  "
        "If you're installing within a container from https://hub.docker.com/r/pytorch/pytorch, "
        "only images whose names contain 'devel' will provide nvcc."
    )


def append_nvcc_threads(nvcc_extra_args):
    nvcc_threads = os.getenv("NVCC_THREADS") or "4"
    return nvcc_extra_args + ["--threads", nvcc_threads]


ext_modules = []

print("\n\ntorch.__version__  = {}\n\n".format(torch.__version__))

check_if_cuda_home_none("torch_lap_cuda")
if CUDA_HOME is None:
    raise RuntimeError(
        "CUDA_HOME is not set and nvcc was not found; cannot build CUDA extension."
    )
nvcc_flags = []

_, bare_metal_version = get_cuda_bare_metal_version(CUDA_HOME)
if bare_metal_version < Version("11.0"):
    raise RuntimeError(
        "torch_lap_cuda is only supported on CUDA 11.0 and above.  "
        "Note: make sure nvcc has a supported version by running nvcc -V."
    )


min_cuda_for_arch = {
    "75": Version("11.0"),
    "80": Version("11.1"),
    "86": Version("11.1"),
    "89": Version("11.8"),
    "90": Version("12.0"),
    "100": Version("12.8"),
    "120": Version("12.8"),
}
enabled_archs = [
    arch for arch in cuda_archs()
    if arch in min_cuda_for_arch and bare_metal_version >= min_cuda_for_arch[arch]
]
for i, arch in enumerate(enabled_archs):
    nvcc_flags.append("-gencode")
    # Embed PTX for the highest compiled arch so newer GPUs JIT-compile cleanly.
    code = f"[sm_{arch},compute_{arch}]" if i == len(enabled_archs) - 1 else f"sm_{arch}"
    nvcc_flags.append(f"arch=compute_{arch},code={code}")

ext_modules.append(
    CUDAExtension(
        name="torch_lap_cuda_lib",
        sources=["csrc/lap_torch.cu"],
        extra_compile_args={
            "cxx": ["-O3", "-std=c++17"],
            "nvcc": append_nvcc_threads(
                [
                    "-O3",
                    "-std=c++17",
                ]
                + nvcc_flags
            ),
        },
        include_dirs=[
            Path(this_dir) / "csrc",
        ],
    )
)


def get_package_version():
    with open(Path(this_dir) / "torch_lap_cuda" / "__init__.py", "r") as f:
        version_match = re.search(r"^__version__\s*=\s*(.*)$", f.read(), re.MULTILINE)
    public_version = ast.literal_eval(version_match.group(1))
    local_version = os.environ.get("torch_lap_cuda_LOCAL_VERSION")
    if local_version:
        return f"{public_version}+{local_version}"
    else:
        return str(public_version)


setup(
    version=get_package_version(),
    packages=find_packages(include=["torch_lap_cuda"]),
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
)
