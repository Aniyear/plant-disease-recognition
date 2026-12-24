"""Environment smoke test: versions, GPU, and a short mixed-precision training run.

Runs a few forward/backward steps of EfficientNet-B0 and ResNet-50 on random 224x224
batches to check that CUDA works and to measure peak VRAM and throughput, which
sets the batch size for later experiments.

Usage (from the repo root):
    python scripts/check_env.py
"""

from __future__ import annotations

import time

import timm
import torch
import torchvision


def benchmark(model_name: str, batch_size: int, steps: int = 10) -> None:
    device = "cuda"
    model = timm.create_model(model_name, pretrained=False, num_classes=38).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(batch_size, 3, 224, 224, device=device)
    y = torch.randint(0, 38, (batch_size,), device=device)

    torch.cuda.reset_peak_memory_stats()
    for i in range(steps + 2):
        if i == 2:  # skip warm-up steps
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"{model_name:<16} bs={batch_size:<3} peak VRAM {peak:4.2f} GiB  "
          f"{steps * batch_size / dt:6.0f} img/s (train, AMP)")
    del model, opt
    torch.cuda.empty_cache()


def main() -> None:
    print(f"torch {torch.__version__} | torchvision {torchvision.__version__} | timm {timm.__version__}")
    if not torch.cuda.is_available():
        print("CUDA is NOT available: training will be very slow. Check the driver / torch build.")
        return
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory / 2**30:.1f} GiB, CUDA {torch.version.cuda}")
    torch.backends.cudnn.benchmark = True
    benchmark("efficientnet_b0", 64)
    benchmark("resnet50", 32)


if __name__ == "__main__":
    main()
