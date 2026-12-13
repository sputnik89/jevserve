"""Fail early on incompatible GPU/runtime; no checkpoint is required."""

import importlib.metadata
import platform
import sys


def check_gpu(device="cuda:0"):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run on the GPU machine with a compatible NVIDIA driver/PyTorch wheel.")
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Default BF16 configuration requires a BF16-capable CUDA device")
    # Actual kernels reveal driver/wheel incompatibility before a 2.4 GB model download.
    a = torch.ones((32, 32), dtype=torch.bfloat16, device=device)
    b = a @ a
    torch.cuda.synchronize(device)
    if not torch.isfinite(b).all().item():
        raise RuntimeError("CUDA matrix multiply returned nonfinite values")
    from torch._native import triton_utils
    triton_utils.deregister_op_overrides()
    from transformers import Qwen3Config, Qwen3Model
    # Construction verifies that the release architecture is available in this runtime.
    tiny = Qwen3Model(Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                 num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                 head_dim=8, max_position_embeddings=64)).eval().to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        result = tiny(input_ids=torch.tensor([[1, 2]], device=device), use_cache=False).last_hidden_state
    torch.cuda.synchronize(device)
    if not torch.isfinite(result).all().item():
        raise RuntimeError("Qwen3 CUDA preflight produced nonfinite values")
    from backend.utils.process_memory import ProcessMemorySampler
    properties = torch.cuda.get_device_properties(device)
    sampler = ProcessMemorySampler(getattr(properties, "uuid", None))
    try:
        sampler.start()
        sampling = sampler.stop()
    finally:
        sampler.close()
    return {"passed": True, "python": sys.version, "platform": platform.platform(),
            "gpu": properties.name, "device": device, "total_memory_bytes": properties.total_memory,
            "cuda_runtime": torch.version.cuda, "process_sampling": sampling,
            "packages": {name: importlib.metadata.version(name) for name in
                         ("torch", "transformers", "safetensors", "numpy", "huggingface-hub", "datasets", "nvidia-ml-py")}}
