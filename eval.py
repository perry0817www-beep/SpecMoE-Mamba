import os
import argparse
import yaml
import csv
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


from models.specmoe_mamba import SpecMoEMambaRestorationNet

from utils.benchmark_metrics import PSNR, SSIM
from utils.non_ref_uwbenchmark import torch_uciqe, torch_uiqm
import torch.nn as nn

try:
    from thop import profile
    THOP_AVAILABLE = True
except Exception:
    THOP_AVAILABLE = False


IMG_EXTENSIONS = (
    '.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff',
    '.JPG', '.JPEG', '.PNG', '.BMP'
)





def append_to_csv(csv_path, data_dict):
    file_exists = os.path.isfile(csv_path)
    fieldnames = list(data_dict.keys())

    with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(data_dict)





def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def is_image_file(filename: str) -> bool:
    return filename.endswith(IMG_EXTENSIONS)


def list_image_files(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Directory not found: {folder}")
    return [f for f in os.listdir(folder) if is_image_file(f)]


def build_paired_paths(input_dir: str, target_dir: str) -> List[Tuple[str, str, str]]:
    input_files = set(list_image_files(input_dir))
    target_files = set(list_image_files(target_dir))
    common_files = sorted(input_files & target_files)

    if len(common_files) == 0:
        raise RuntimeError(
            f"No matched image pairs found.\n"
            f"input_dir: {input_dir}\n"
            f"target_dir: {target_dir}"
        )

    pairs = []
    for name in common_files:
        pairs.append((
            os.path.join(input_dir, name),
            os.path.join(target_dir, name),
            name
        ))
    return pairs


def build_unpaired_paths(input_dir: str) -> List[Tuple[str, str]]:
    files = sorted([f for f in os.listdir(input_dir) if is_image_file(f)])
    if len(files) == 0:
        raise RuntimeError(f"No images found in: {input_dir}")
    return [(os.path.join(input_dir, f), f) for f in files]


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor


def resize_pil(img: Image.Image, size: int) -> Image.Image:
    return img.resize((size, size), Image.BICUBIC)


def avg_dict(sum_dict: Dict[str, float], n: int) -> Dict[str, float]:
    if n <= 0:
        return {}
    return {k: v / n for k, v in sum_dict.items()}


def compute_model_complexity(model: nn.Module, crop_size: int, device: torch.device):
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_m = params / 1e6

    if not THOP_AVAILABLE:
        return params_m, None

    model.eval()
    dummy_input = torch.randn(1, 3, crop_size, crop_size, device=device)

    macs, _ = profile(model, inputs=(dummy_input,), verbose=False)
    gflops = (macs * 2) / 1e9

    return params_m, gflops


def measure_inference_time(
    model: nn.Module,
    crop_size: int,
    device: torch.device,
    warmup: int = 50,
    runs: int = 200,
):
    model.eval()
    dummy_input = torch.randn(1, 3, crop_size, crop_size, device=device)


    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)

        timings = []

        with torch.no_grad():
            for _ in range(runs):
                starter.record()
                _ = model(dummy_input)
                ender.record()

                torch.cuda.synchronize(device)
                curr_time = starter.elapsed_time(ender)
                timings.append(curr_time)

        avg_time_ms = float(np.mean(timings))

    else:
        timings = []

        with torch.no_grad():
            for _ in range(runs):
                start_time = time.perf_counter()
                _ = model(dummy_input)
                end_time = time.perf_counter()
                timings.append((end_time - start_time) * 1000.0)

        avg_time_ms = float(np.mean(timings))

    return avg_time_ms





class BenchmarkPairedEvalDataset(Dataset):
    def __init__(self, dataset_dir: str, crop_size: int = 256):
        self.dataset_dir = dataset_dir
        self.crop_size = crop_size
        self.input_dir = os.path.join(dataset_dir, "input")
        self.target_dir = os.path.join(dataset_dir, "target")
        self.samples = build_paired_paths(self.input_dir, self.target_dir)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        inp_path, tar_path, filename = self.samples[index]
        inp_img = Image.open(inp_path).convert("RGB")
        tar_img = Image.open(tar_path).convert("RGB")

        inp_img = resize_pil(inp_img, self.crop_size)
        tar_img = resize_pil(tar_img, self.crop_size)

        return {
            "in_img": pil_to_tensor(inp_img),
            "label": pil_to_tensor(tar_img),
            "filename": filename,
        }


class BenchmarkUnpairedEvalDataset(Dataset):
    def __init__(self, dataset_dir: str, crop_size: int = 256):
        self.dataset_dir = dataset_dir
        self.crop_size = crop_size

        candidate_input = os.path.join(dataset_dir, "input")
        if os.path.isdir(candidate_input):
            self.input_dir = candidate_input
        else:
            self.input_dir = dataset_dir

        self.samples = build_unpaired_paths(self.input_dir)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        inp_path, filename = self.samples[index]
        inp_img = Image.open(inp_path).convert("RGB")
        inp_img = resize_pil(inp_img, self.crop_size)

        return {
            "in_img": pil_to_tensor(inp_img),
            "filename": filename,
        }





def eval_paired(model, dataloader, psnr_model, ssim_model, lpips_model, device):
    model.eval()
    psnr_sum, ssim_sum, lpips_sum, n_img = 0.0, 0.0, 0.0, 0
    no_ref_sums = {"UCIQE": 0.0, "UIQM": 0.0}

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Eval paired"):
            in_img = batch["in_img"].to(device)
            gt = batch["label"].to(device)

            out1, out2, out3 = model(in_img)
            restored = out1.clamp(0, 1)

            B = restored.size(0)

            psnr_batch = psnr_model(restored, gt).mean().item()
            ssim_batch = ssim_model(restored, gt).mean().item()
            lpips_batch = lpips_model(restored, gt).mean().item()

            psnr_sum += psnr_batch * B
            ssim_sum += ssim_batch * B
            lpips_sum += lpips_batch * B
            n_img += B

            for i in range(B):
                no_ref_sums["UCIQE"] += float(torch_uciqe(restored[i]).item())
                no_ref_sums["UIQM"] += float(torch_uiqm(restored[i]).item())

    avg_psnr = psnr_sum / max(n_img, 1)
    avg_ssim = ssim_sum / max(n_img, 1)
    avg_lpips = lpips_sum / max(n_img, 1)
    avg_no_ref = avg_dict(no_ref_sums, n_img)

    return avg_psnr, avg_ssim, avg_lpips, avg_no_ref, n_img


def eval_unpaired(model, dataloader, device):
    model.eval()
    uciqe_sum, uiqm_sum, n_img = 0.0, 0.0, 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Eval unpaired"):
            in_img = batch["in_img"].to(device)

            out1, out2, out3 = model(in_img)
            restored = out1.clamp(0, 1)

            B = restored.size(0)
            for i in range(B):
                uciqe_sum += float(torch_uciqe(restored[i]).item())
                uiqm_sum += float(torch_uiqm(restored[i]).item())
                n_img += 1

    avg_uciqe = uciqe_sum / max(n_img, 1)
    avg_uiqm = uiqm_sum / max(n_img, 1)

    return avg_uciqe, avg_uiqm, n_img





def build_benchmark_dataloaders(cfg):
    dataset_root = os.path.abspath(cfg["dataset_root"])
    batch_size = cfg["batch_size"]
    num_workers = cfg["num_workers"]
    crop_size = cfg["crop_size"]

    ref_root = os.path.join(dataset_root, "testset(ref)")
    nonref_root = os.path.join(dataset_root, "testset(non-ref)")

    paired_uieb = BenchmarkPairedEvalDataset(os.path.join(ref_root, "test-UIEB"), crop_size)
    paired_euvp = BenchmarkPairedEvalDataset(os.path.join(ref_root, "test-EUVP"), crop_size)
    paired_lsui = BenchmarkPairedEvalDataset(os.path.join(ref_root, "test-LSUI"), crop_size)

    paired_uieb_loader = DataLoader(
        paired_uieb,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    paired_euvp_loader = DataLoader(
        paired_euvp,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    paired_lsui_loader = DataLoader(
        paired_lsui,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    unpaired_uieb = BenchmarkUnpairedEvalDataset(os.path.join(nonref_root, "test-UIEB-unpaired"), crop_size)
    unpaired_euvp = BenchmarkUnpairedEvalDataset(os.path.join(nonref_root, "test-EUVP-unpaired"), crop_size)
    unpaired_ruie = BenchmarkUnpairedEvalDataset(os.path.join(nonref_root, "test-RUIE-unpaired"), crop_size)

    unpaired_uieb_loader = DataLoader(
        unpaired_uieb,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    unpaired_euvp_loader = DataLoader(
        unpaired_euvp,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    unpaired_ruie_loader = DataLoader(
        unpaired_ruie,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return (
        paired_uieb_loader, paired_euvp_loader, paired_lsui_loader,
        unpaired_uieb_loader, unpaired_euvp_loader, unpaired_ruie_loader,
    )





def print_paired_block(name, psnr, ssim, lpips, no_ref, n_img):
    print(f"{name} (N={n_img})")
    print(
        f"  PSNR: {psnr:.4f} | "
        f"SSIM: {ssim:.4f} | "
        f"LPIPS: {lpips:.4f} | "
        f"UCIQE: {no_ref.get('UCIQE', float('nan')):.4f} | "
        f"UIQM: {no_ref.get('UIQM', float('nan')):.4f}"
    )


def print_unpaired_block(name, uciqe, uiqm, n_img):
    print(f"{name} (N={n_img})")
    print(f"  UCIQE: {uciqe:.4f} | UIQM: {uiqm:.4f}")





def main(args):
    cfg = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")




    use_mamba = not args.no_mamba
    use_moe = not args.no_moe
    use_dffn_freq = not args.no_dffn_freq
    CURRENT_MOE_K = args.moe_k




    exp_suffix = f"_TopK{CURRENT_MOE_K}"
    if not use_mamba:
        exp_suffix += "_NoMamba"
    if not use_moe:
        exp_suffix += "_NoMoE"
    if not use_dffn_freq:
        exp_suffix += "_NoDFFNFreq"

    ckpt_filename = os.path.basename(args.checkpoint).replace('.pth', '')
    base_name = args.method_name if args.method_name else ckpt_filename

    run_label = f"{base_name}{exp_suffix}"

    print(
        f"\n[*] 实验配置 - "
        f"Mamba: {use_mamba}, "
        f"MoE: {use_moe}, "
        f"DFFN(Freq): {use_dffn_freq}, "
        f"Top-K: {CURRENT_MOE_K}"
    )
    print(f"[*] Run Label for CSV Log: [{run_label}]")




    model = SpecMoEMambaRestorationNet(
        inp_channels=3,
        out_channels=3,
        dim=cfg["model"]["en_feature_num"],
        use_multiscale_residual=True,
        use_mamba=use_mamba,
        use_moe=use_moe,
        use_dffn_freq=use_dffn_freq,
        moe_topk=CURRENT_MOE_K
    ).to(device)

    assert args.checkpoint is not None, "Please provide --checkpoint"

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    epoch_info = ckpt.get("epoch", "N/A")

    params_m, gflops = compute_model_complexity(
        model=model,
        crop_size=cfg["crop_size"],
        device=device
    )

    infer_time_ms = measure_inference_time(
        model=model,
        crop_size=cfg["crop_size"],
        device=device,
        warmup=args.time_warmup,
        runs=args.time_runs
    )

    print("\n========== Model Complexity ==========")
    print(f"Parameters: {params_m:.3f} M")
    if gflops is None:
        print("GFLOPs: N/A (thop not installed)")
    else:
        print(f"GFLOPs: {gflops:.3f}")
    print(
        f"Inference Time: {infer_time_ms:.2f} ms "
        f"(batch=1, input={cfg['crop_size']}x{cfg['crop_size']}, "
        f"warmup={args.time_warmup}, runs={args.time_runs})"
    )

    psnr_model = PSNR(
        crop_border=cfg["metrics"]["crop_border"],
        only_test_y_channel=cfg["metrics"]["only_test_y_channel"],
        data_range=cfg["metrics"]["data_range"],
    ).to(device)

    ssim_model = SSIM(
        crop_border=cfg["metrics"]["crop_border"],
        only_test_y_channel=cfg["metrics"]["only_test_y_channel"],
        data_range=cfg["metrics"]["data_range"],
    ).to(device)

    lpips_model = LearnedPerceptualImagePatchSimilarity(
        net_type="alex",
        normalize=True
    ).to(device)

    (
        paired_uieb_loader,
        paired_euvp_loader,
        paired_lsui_loader,
        unpaired_uieb_loader,
        unpaired_euvp_loader,
        unpaired_ruie_loader,
    ) = build_benchmark_dataloaders(cfg)


    print("\n========== Paired Test: UIEB ==========")
    uieb_psnr, uieb_ssim, uieb_lpips, uieb_no_ref, uieb_n = eval_paired(
        model,
        paired_uieb_loader,
        psnr_model,
        ssim_model,
        lpips_model,
        device
    )
    print_paired_block("UIEB paired", uieb_psnr, uieb_ssim, uieb_lpips, uieb_no_ref, uieb_n)

    print("\n========== Paired Test: EUVP ==========")
    euvp_psnr, euvp_ssim, euvp_lpips, euvp_no_ref, euvp_n = eval_paired(
        model,
        paired_euvp_loader,
        psnr_model,
        ssim_model,
        lpips_model,
        device
    )
    print_paired_block("EUVP paired", euvp_psnr, euvp_ssim, euvp_lpips, euvp_no_ref, euvp_n)

    print("\n========== Paired Test: LSUI ==========")
    lsui_psnr, lsui_ssim, lsui_lpips, lsui_no_ref, lsui_n = eval_paired(
        model,
        paired_lsui_loader,
        psnr_model,
        ssim_model,
        lpips_model,
        device
    )
    print_paired_block("LSUI paired", lsui_psnr, lsui_ssim, lsui_lpips, lsui_no_ref, lsui_n)

    total_paired_n = uieb_n + euvp_n + lsui_n
    overall_paired = {
        "PSNR": (
            uieb_psnr * uieb_n +
            euvp_psnr * euvp_n +
            lsui_psnr * lsui_n
        ) / max(total_paired_n, 1),

        "SSIM": (
            uieb_ssim * uieb_n +
            euvp_ssim * euvp_n +
            lsui_ssim * lsui_n
        ) / max(total_paired_n, 1),

        "LPIPS": (
            uieb_lpips * uieb_n +
            euvp_lpips * euvp_n +
            lsui_lpips * lsui_n
        ) / max(total_paired_n, 1),

        "UCIQE": (
            uieb_no_ref.get("UCIQE", 0.0) * uieb_n +
            euvp_no_ref.get("UCIQE", 0.0) * euvp_n +
            lsui_no_ref.get("UCIQE", 0.0) * lsui_n
        ) / max(total_paired_n, 1),

        "UIQM": (
            uieb_no_ref.get("UIQM", 0.0) * uieb_n +
            euvp_no_ref.get("UIQM", 0.0) * euvp_n +
            lsui_no_ref.get("UIQM", 0.0) * lsui_n
        ) / max(total_paired_n, 1),
    }

    print("\n========== Paired Overall (weighted) ==========")
    print(
        f"Overall paired (N={total_paired_n})\n"
        f"  PSNR: {overall_paired['PSNR']:.4f} | "
        f"SSIM: {overall_paired['SSIM']:.4f} | "
        f"LPIPS: {overall_paired['LPIPS']:.4f} | "
        f"UCIQE: {overall_paired['UCIQE']:.4f} | "
        f"UIQM: {overall_paired['UIQM']:.4f}"
    )


    print("\n========== Unpaired Test: UIEB ==========")
    uieb_uciqe, uieb_uiqm, uieb_un_n = eval_unpaired(
        model,
        unpaired_uieb_loader,
        device
    )
    print_unpaired_block("UIEB unpaired", uieb_uciqe, uieb_uiqm, uieb_un_n)

    print("\n========== Unpaired Test: EUVP ==========")
    euvp_uciqe, euvp_uiqm, euvp_un_n = eval_unpaired(
        model,
        unpaired_euvp_loader,
        device
    )
    print_unpaired_block("EUVP unpaired", euvp_uciqe, euvp_uiqm, euvp_un_n)

    print("\n========== Unpaired Test: RUIE ==========")
    ruie_uciqe, ruie_uiqm, ruie_un_n = eval_unpaired(
        model,
        unpaired_ruie_loader,
        device
    )
    print_unpaired_block("RUIE unpaired", ruie_uciqe, ruie_uiqm, ruie_un_n)

    total_unpaired_n = uieb_un_n + euvp_un_n + ruie_un_n
    overall_unpaired_uciqe = (
        uieb_uciqe * uieb_un_n +
        euvp_uciqe * euvp_un_n +
        ruie_uciqe * ruie_un_n
    ) / max(total_unpaired_n, 1)

    overall_unpaired_uiqm = (
        uieb_uiqm * uieb_un_n +
        euvp_uiqm * euvp_un_n +
        ruie_uiqm * ruie_un_n
    ) / max(total_unpaired_n, 1)

    print("\n========== Unpaired Overall (weighted) ==========")
    print(f"Overall unpaired (N={total_unpaired_n})")
    print(f"  UCIQE: {overall_unpaired_uciqe:.4f} | UIQM: {overall_unpaired_uiqm:.4f}")




    csv_row_data = {
        "Method_Label": run_label,
        "Epoch": epoch_info,

        "Params(M)": round(params_m, 3),
        "GFLOPs": round(gflops, 3) if gflops is not None else "N/A",
        "Time(ms)": round(infer_time_ms, 2),

        "Ovr_Paired_PSNR": round(overall_paired["PSNR"], 4),
        "Ovr_Paired_SSIM": round(overall_paired["SSIM"], 4),
        "Ovr_Paired_LPIPS": round(overall_paired["LPIPS"], 4),
        "Ovr_Paired_UCIQE": round(overall_paired["UCIQE"], 4),
        "Ovr_Paired_UIQM": round(overall_paired["UIQM"], 4),

        "Ovr_Unpaired_UCIQE": round(overall_unpaired_uciqe, 4),
        "Ovr_Unpaired_UIQM": round(overall_unpaired_uiqm, 4),

        "UIEB_P_PSNR": round(uieb_psnr, 4),
        "UIEB_P_SSIM": round(uieb_ssim, 4),
        "UIEB_P_LPIPS": round(uieb_lpips, 4),
        "UIEB_P_UCIQE": round(uieb_no_ref.get("UCIQE", 0), 4),
        "UIEB_P_UIQM": round(uieb_no_ref.get("UIQM", 0), 4),

        "EUVP_P_PSNR": round(euvp_psnr, 4),
        "EUVP_P_SSIM": round(euvp_ssim, 4),
        "EUVP_P_LPIPS": round(euvp_lpips, 4),
        "EUVP_P_UCIQE": round(euvp_no_ref.get("UCIQE", 0), 4),
        "EUVP_P_UIQM": round(euvp_no_ref.get("UIQM", 0), 4),

        "LSUI_P_PSNR": round(lsui_psnr, 4),
        "LSUI_P_SSIM": round(lsui_ssim, 4),
        "LSUI_P_LPIPS": round(lsui_lpips, 4),
        "LSUI_P_UCIQE": round(lsui_no_ref.get("UCIQE", 0), 4),
        "LSUI_P_UIQM": round(lsui_no_ref.get("UIQM", 0), 4),

        "UIEB_UnP_UCIQE": round(uieb_uciqe, 4),
        "UIEB_UnP_UIQM": round(uieb_uiqm, 4),

        "EUVP_UnP_UCIQE": round(euvp_uciqe, 4),
        "EUVP_UnP_UIQM": round(euvp_uiqm, 4),

        "RUIE_UnP_UCIQE": round(ruie_uciqe, 4),
        "RUIE_UnP_UIQM": round(ruie_uiqm, 4),
    }

    csv_file_path = args.output_csv
    append_to_csv(csv_file_path, csv_row_data)

    print(
        f"\n✅ [Success] Results for '{run_label}' "
        f"have been successfully appended to '{csv_file_path}'"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config_UIE_Dataset_ablation.yml",
        help="Path to the YAML config file."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint .pth"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0"
    )
    parser.add_argument(
        "--method_name",
        type=str,
        default="Ablation_moe",
        help="基础测试名 (如: 'Ablation_V3')"
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="ablation_results_log.csv",
        help="保存实验结果的 CSV 文件路径"
    )




    parser.add_argument(
        "--time_warmup",
        type=int,
        default=50,
        help="Warm-up runs for inference time measurement"
    )
    parser.add_argument(
        "--time_runs",
        type=int,
        default=200,
        help="Number of runs for average inference time measurement"
    )




    parser.add_argument(
        "--moe_k",
        type=int,
        choices=(1, 2, 3, 4),
        default=2,
        help="Top-K 选择数量"
    )
    parser.add_argument(
        "--no_mamba",
        action="store_true",
        help="加入此参数表示【关闭】 Mamba 模块"
    )
    parser.add_argument(
        "--no_moe",
        action="store_true",
        help="加入此参数表示【关闭】 MoE 模块"
    )
    parser.add_argument(
        "--no_dffn_freq",
        action="store_true",
        help="加入此参数表示【关闭】 DFFN Freq 模块"
    )

    args = parser.parse_args()
    main(args)
