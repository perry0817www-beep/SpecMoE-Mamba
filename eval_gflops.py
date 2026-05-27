import os
import csv
import time
import gc
import torch
from thop import profile, clever_format
from collections import OrderedDict




from models.specmoe_mamba import SpecMoEMambaRestorationNet
from models.specmoe_mamba_layers import SpecMoEMambaBlock





ABLATION_CONFIGS = OrderedDict([
    (
        "(a) CNN Baseline",
        {
            "exp": "a",
            "spatial_mode": "cnn",
            "use_moe": False,
            "use_spectral_stream": False,
        }
    ),
    (
        "(a-2) Transformer Baseline",
        {
            "exp": "a2",
            "spatial_mode": "transformer",
            "use_moe": False,
            "use_spectral_stream": False,
        }
    ),
    (
        "(b) + Mamba",
        {
            "exp": "b",
            "spatial_mode": "mamba",
            "use_moe": False,
            "use_spectral_stream": False,
        }
    ),
    (
        "(c) CNN + SBM-FFN",
        {
            "exp": "c",
            "spatial_mode": "cnn",
            "use_moe": False,
            "use_spectral_stream": True,
        }
    ),
    (
        "(d) Mamba + MoE",
        {
            "exp": "d",
            "spatial_mode": "mamba",
            "use_moe": True,
            "use_spectral_stream": False,
        }
    ),
    (
        "(e) Mamba + SBM-FFN",
        {
            "exp": "e",
            "spatial_mode": "mamba",
            "use_moe": False,
            "use_spectral_stream": True,
        }
    ),
    (
        "(f) Ours (All)",
        {
            "exp": "f",
            "spatial_mode": "mamba",
            "use_moe": True,
            "use_spectral_stream": True,
        }
    ),
])






def count_params(model, print_by_module=False):
    module_params = OrderedDict()

    for name, module in model.named_modules():
        total = sum(p.numel() for p in module.parameters(recurse=False))
        trainable = sum(
            p.numel() for p in module.parameters(recurse=False)
            if p.requires_grad
        )

        if total > 0:
            module_params[name] = {
                "total": total,
                "trainable": trainable
            }

    if print_by_module:
        print("=== Parameter count by module ===")
        for name, stats in module_params.items():
            print(
                f"{name:50s} | "
                f"total: {stats['total']:>10d} | "
                f"trainable: {stats['trainable']:>10d}"
            )

    total_all = sum(p.numel() for p in model.parameters())
    trainable_all = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if print_by_module:
        print("=" * 80)
        print(
            f"{'TOTAL':50s} | "
            f"total: {total_all:>10d} | "
            f"trainable: {trainable_all:>10d}"
        )

    return module_params, total_all, trainable_all






def flops_selective_scan_fn(B=1, L=256, D=768, N=16, with_D=True, with_Z=False):
    flops = 9 * B * L * D * N
    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L
    return flops


class SpecMoESelectiveScanProfiler:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.handles = []
        self.total_flops = 0.0

    def _hook(self, blk: SpecMoEMambaBlock, inputs, outputs):
        if len(inputs) == 0:
            return
        x = inputs[0]
        if x is None or x.dim() != 4:
            return

        B = int(x.shape[0])
        H = int(x.shape[1])
        W = int(x.shape[2])
        L = H * W

        op = getattr(blk, "op", None)
        if op is None:
            return


        A_logs = getattr(op, "A_logs", None)
        if A_logs is None:
            return

        D_total = int(A_logs.shape[0])
        N = int(A_logs.shape[1])

        flops = flops_selective_scan_fn(
            B=B, L=L, D=D_total, N=N,
            with_D=True, with_Z=False
        )
        self.total_flops += float(flops)

    def install(self):
        for m in self.model.modules():
            if isinstance(m, SpecMoEMambaBlock):
                self.handles.append(m.register_forward_hook(self._hook))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []






def build_specmoe_ablation_model(
    device,
    dim=48,
    num_blocks=(1, 2, 4),
    num_refinement_blocks=4,
    spatial_mode="mamba",
    use_moe=True,
    use_spectral_stream=True,
):
    model = SpecMoEMambaRestorationNet(
        inp_channels=3,
        out_channels=3,
        dim=dim,
        use_multiscale_residual=True,
        num_blocks=num_blocks,
        num_refinement_blocks=num_refinement_blocks,
        spatial_mode=spatial_mode,
        use_moe=use_moe,
        use_spectral_stream=use_spectral_stream,
    ).to(device).eval()

    return model






def measure_flops_and_params(model, dummy, print_by_module=False):
    _, total_p, trainable_p = count_params(model, print_by_module=print_by_module)

    with torch.no_grad():
        macs_all, params_thop = profile(model, inputs=(dummy,), verbose=False)

    gflops_thop_all = (2 * macs_all) / 1e9
    macs_str, params_str = clever_format([macs_all, params_thop], "%.3f")

    prof = SpecMoESelectiveScanProfiler(model)
    prof.install()
    with torch.no_grad():
        _ = model(dummy)
    prof.remove()

    gflops_scan = prof.total_flops / 1e9
    gflops_complete = gflops_thop_all + gflops_scan

    result = {
        "params_m": total_p / 1e6,
        "trainable_params_m": trainable_p / 1e6,
        "macs_thop": macs_all,
        "params_thop": params_thop,
        "macs_str": macs_str,
        "params_str": params_str,
        "gflops_thop_all": gflops_thop_all,
        "gflops_scan": gflops_scan,
        "gflops_complete": gflops_complete,
    }
    return result






def measure_inference_time(
    model,
    dummy,
    device,
    warmup_iters=50,
    test_iters=100,
):
    print(f"Running {warmup_iters} warm-up iterations...")
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = model(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()

    print(f"Timing over {test_iters} iterations...")

    if device.type == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        torch.cuda.synchronize()
        start_event.record()

        with torch.no_grad():
            for _ in range(test_iters):
                _ = model(dummy)

        end_event.record()
        torch.cuda.synchronize()

        total_time_ms = start_event.elapsed_time(end_event)
    else:
        start_time = time.time()
        with torch.no_grad():
            for _ in range(test_iters):
                _ = model(dummy)
        total_time_ms = (time.time() - start_time) * 1000.0

    avg_time_ms = total_time_ms / test_iters
    fps = 1000.0 / avg_time_ms

    return {
        "avg_time_ms": avg_time_ms,
        "fps": fps,
        "total_time_ms": total_time_ms,
    }






def run_specmoe_ablation(
    name,
    cfg,
    device,
    H=256,
    W=256,
    dim=48,
    num_blocks=(1, 2, 4),
    num_refinement_blocks=4,
    warmup_iters=50,
    test_iters=100,
    print_by_module=False,
):
    print("\n" + "=" * 90)
    print(f"Running ablation: {name}")
    print("=" * 90)
    print(f"Spatial Mode: {cfg['spatial_mode']}")
    print(f"MoE         : {cfg['use_moe']}")
    print(f"SBM-FFN     : {cfg['use_spectral_stream']}")
    print(f"Input size  : 1 x 3 x {H} x {W}")
    print("=" * 90)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = build_specmoe_ablation_model(
        device=device,
        dim=dim,
        num_blocks=num_blocks,
        num_refinement_blocks=num_refinement_blocks,
        spatial_mode=cfg["spatial_mode"],
        use_moe=cfg["use_moe"],
        use_spectral_stream=cfg["use_spectral_stream"],
    )

    dummy = torch.randn(1, 3, H, W, device=device)




    complexity = measure_flops_and_params(
        model=model,
        dummy=dummy,
        print_by_module=print_by_module
    )

    print(f"[Params] total={complexity['params_m']:.3f}M | trainable={complexity['trainable_params_m']:.3f}M")
    print(f"[THOP] MACs={complexity['macs_str']} | params(thop)={complexity['params_str']}")
    print(f"[GFLOPs] THOP(all) = {complexity['gflops_thop_all']:.3f}")
    print(f"[GFLOPs] Analytic(selective-scan) = {complexity['gflops_scan']:.3f}")
    print(f"[GFLOPs] COMPLETE = {complexity['gflops_complete']:.3f}")




    timing = measure_inference_time(
        model=model,
        dummy=dummy,
        device=device,
        warmup_iters=warmup_iters,
        test_iters=test_iters
    )

    print(f"[Inference Time] Average Latency: {timing['avg_time_ms']:.3f} ms / image")
    print(f"[Inference Time] Throughput: {timing['fps']:.2f} FPS")

    result = {
        "exp": cfg["exp"],
        "name": name,
        "spatial_mode": cfg["spatial_mode"],
        "moe": cfg["use_moe"],
        "sbm_ffn": cfg["use_spectral_stream"],
        "params_m": complexity["params_m"],
        "trainable_params_m": complexity["trainable_params_m"],
        "gflops_thop": complexity["gflops_thop_all"],
        "gflops_scan": complexity["gflops_scan"],
        "gflops_complete": complexity["gflops_complete"],
        "time_ms": timing["avg_time_ms"],
        "fps": timing["fps"],
    }

    del model
    del dummy

    if device.type == "cuda":
        torch.cuda.empty_cache()

    gc.collect()

    return result






def save_results_csv(results, save_path):
    fieldnames = [
        "exp", "name", "spatial_mode", "moe", "sbm_ffn",
        "params_m", "trainable_params_m",
        "gflops_thop", "gflops_scan", "gflops_complete",
        "time_ms", "fps",
    ]

    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f"\n✅ CSV saved to: {save_path}")






def checkmark(flag):
    return r"\checkmark" if flag else ""

def format_mode(mode):
    if mode == "mamba":
        return "Mamba"
    elif mode == "transformer":
        return "Transformer"
    else:
        return "CNN"

def print_latex_rows(results):
    print("\n" + "=" * 90)
    print("LaTeX-friendly rows:")
    print("=" * 90)

    for r in results:
        row = (
            f"({r['exp']}) "
            f"& {format_mode(r['spatial_mode']):<12} "
            f"& {checkmark(r['moe']):<10} "
            f"& {checkmark(r['sbm_ffn']):<10} "
            f"& {r['params_m']:.2f} "
            f"& {r['gflops_complete']:.2f} "
            f"& {r['time_ms']:.2f} \\\\"
        )
        print(row)

    print("=" * 90)






def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True

    print(f"Using device: {device}")


    H = W = 256
    dim = 48
    num_blocks = (1, 2, 4)
    num_refinement_blocks = 4


    warmup_iters = 50
    test_iters = 100

    print_by_module = False
    output_csv = "ablation_complexity_time_results.csv"
    results = []

    for name, cfg in ABLATION_CONFIGS.items():
        result = run_specmoe_ablation(
            name=name,
            cfg=cfg,
            device=device,
            H=H,
            W=W,
            dim=dim,
            num_blocks=num_blocks,
            num_refinement_blocks=num_refinement_blocks,
            warmup_iters=warmup_iters,
            test_iters=test_iters,
            print_by_module=print_by_module,
        )
        results.append(result)

    save_results_csv(results, output_csv)
    print_latex_rows(results)

    print("\nAll ablation complexity and inference-time measurements are finished.")


if __name__ == "__main__":
    main()
