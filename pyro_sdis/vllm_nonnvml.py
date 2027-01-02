"""Run `python -m rccascade <args>` with vLLM's CUDA platform picked without NVML.

After a driver update without a reboot, NVML on the 3090 reports a driver/library version mismatch, so vLLM
finds no platform although CUDA works. This sets the non-NVML CUDA platform (torch.cuda based) before any other
vLLM import. Use with VLLM_ENABLE_V1_MULTIPROCESSING=0 so the engine stays in this process.
usage: python vllm_nonnvml.py score --dataset ... (same arguments as python -m rccascade)"""
import runpy, sys

import vllm.platforms as vp
from vllm.platforms.cuda import NonNvmlCudaPlatform

vp._current_platform = NonNvmlCudaPlatform()
sys.argv = ["rccascade"] + sys.argv[1:]
runpy.run_module("rccascade", run_name="__main__", alter_sys=True)
