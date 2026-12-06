"""Use precompiled CUDA kernels, not optional runtime-compiled overrides.

Same policy as the GB10-tested docker-breeze-tts runtime. This keeps compilers
out of the serving image and does not move any tensor computation to CPU.
"""


def aten_cuda_only(op_symbol, dispatch_key, nodes):
    return [] if dispatch_key == "CUDA" else nodes
