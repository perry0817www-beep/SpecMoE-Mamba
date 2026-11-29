import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from tensorboardX import SummaryWriter
from tqdm import tqdm
import torch.nn.functional as F
from torchvision.utils import save_image
import yaml
import argparse


from models.specmoe_mamba import SpecMoEMambaRestorationNet

from datasets.uw_benchmark_dataset import (
    UWBenchmarkTrainDataset,
    build_ref_test_datasets,
)
from losses.perceptual_loss import MultiVGGPerceptualLoss
from utils.image_quality_metrics import PSNR, SSIM

def make_directory(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

def train(epoch, train_dataloader, optimizer, model, loss_fn, writer, scheduler, num_batches, device):
    tbar = tqdm(train_dataloader)
    total_loss = 0.
    total = 0
    model.train()

    for batch_index, batch in enumerate(tbar):
        gt = batch['label'].to(device)
        in_img = batch['in_img'].to(device)

        optimizer.zero_grad()

        out1, out2, out3 = model(in_img)


        if not torch.isfinite(out1).all():
            print("Non-finite out1!", out1.min().item(), out1.max().item())
            break


        out1 = out1.clamp(0, 1)
        out2 = out2.clamp(0, 1)
        out3 = out3.clamp(0, 1)
        loss = loss_fn(out1, out2, out3, gt)

        loss.backward()
        optimizer.step()
        scheduler.step()

        total += 1
        total_loss += loss.item()
        avg_loss = total_loss / total

        if batch_index % 10 == 0:
            iters = batch_index + epoch * num_batches
            writer.add_scalar("Train/Loss", avg_loss, iters)

        tbar.set_description("[Epoch {}] [Avg loss : {:.4f}]".format(epoch + 1, avg_loss))
        tbar.update()

def validate(epoch, model, val_dataloader, psnr_model, ssim_model, results_dir, device):
    model.eval()

    with torch.no_grad():
        total_psnr = 0.
        total_ssim = 0.
        count = 0.
        epoch_result_dir = os.path.join(results_dir, f"epoch_{epoch + 1}")
        make_directory(epoch_result_dir)

        for batch_index, batch in enumerate(val_dataloader):
            gt = batch['label'].to(device)
            in_img = batch['in_img'].to(device)

            restored, out_2, out_3 = model(in_img)

            psnr = psnr_model(restored, gt)
            ssim = ssim_model(restored, gt)

            total_psnr += psnr.mean().item()
            total_ssim += ssim.mean().item()
            count += 1

            restored_img = restored.detach().cpu()

            for i in range(len(batch['filename'])):
                save_image(restored_img[i], os.path.join(epoch_result_dir, batch['filename'][i]))

        avg_psnr = total_psnr / count
        avg_ssim = total_ssim / count

        return avg_psnr, avg_ssim

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main(args):

    config = load_config(args.config)


    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')




    use_moe = not args.disable_moe
    use_spectral = not args.disable_spectral

    exp_suffix = f"_{args.spatial_mode}"
    if not use_moe:
        exp_suffix += "_wo_moe"
    if not use_spectral:
        exp_suffix += "_wo_spectral"

    final_exp_name = config['exp_name'] + exp_suffix
    print(f"[*] 当前实验名称: {final_exp_name}")
    print(f"[*] 实验配置 - Mode: {args.spatial_mode}, MoE: {use_moe}, Spectral: {use_spectral}")


    samples_dir = os.path.join("samples", final_exp_name)
    results_dir = os.path.join("results", final_exp_name)
    make_directory(samples_dir)
    make_directory(results_dir)




    model = SpecMoEMambaRestorationNet(
        inp_channels=3,
        out_channels=3,
        dim=config['model']['en_feature_num'],
        use_multiscale_residual=True,
        spatial_mode=args.spatial_mode,
        use_moe=use_moe,
        use_spectral_stream=use_spectral,
        moe_topk=args.moe_k,
    ).to(device)

    dataset_root = os.path.abspath(config['dataset_root'])
    train_dataset = UWBenchmarkTrainDataset(root=dataset_root, crop_size=config['crop_size'])

    ref_root = os.path.join(dataset_root, 'testset(ref)')
    ref_datasets = build_ref_test_datasets(ref_root=ref_root, crop_size=config['crop_size'], ori=config.get('val_ori', False))
    val_dataset = ConcatDataset(ref_datasets)

    train_dataloader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=config['num_workers'], drop_last=True)
    val_dataloader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=config['num_workers'], drop_last=False)

    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'], betas=(0.9, 0.999))

    num_batches = len(train_dataloader)
    milestone1 = 50 * num_batches
    milestone2 = 80 * num_batches

    scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50 * num_batches, eta_min=1e-6)
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30 * num_batches, eta_min=1e-6)
    scheduler3 = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=20 * num_batches)

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[scheduler1, scheduler2, scheduler3],
        milestones=[milestone1, milestone2]
    )

    loss_fn = MultiVGGPerceptualLoss(
        lam=config['loss']['lam'],
        lam_p=config['loss']['lam_p'],
        lam_lpips=config['loss']['lam_lpips']
    ).to(device)

    psnr_model = PSNR(crop_border=config['metrics']['crop_border'], only_test_y_channel=config['metrics']['only_test_y_channel'], data_range=config['metrics']['data_range']).to(device)
    ssim_model = SSIM(crop_border=config['metrics']['crop_border'], only_test_y_channel=config['metrics']['only_test_y_channel'], data_range=config['metrics']['data_range']).to(device)

    writer = SummaryWriter(os.path.join("samples", "logs", final_exp_name))

    start_epoch = 0
    best_psnr = 0.
    best_ssim = 0.

    if config['resume']:
        ckpt = torch.load(config['resume'])
        start_epoch = ckpt["epoch"]
        best_psnr = ckpt["psnr"]
        best_ssim = ckpt["ssim"]
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        print(f"Loaded checkpoint from epoch {start_epoch}")

    for epoch in range(start_epoch, config['epochs']):
        train(epoch, train_dataloader, optimizer, model, loss_fn, writer, scheduler, num_batches, device)
        psnr, ssim = validate(epoch, model, val_dataloader, psnr_model, ssim_model, results_dir, device)

        writer.add_scalar("Validation/PSNR", psnr, epoch + 1)
        writer.add_scalar("Validation/SSIM", ssim, epoch + 1)
        writer.add_scalar("Train/lr", optimizer.param_groups[0]["lr"], epoch + 1)

        best_psnr = max(psnr, best_psnr)
        best_ssim = max(ssim, best_ssim)

        print(f"[Epoch {epoch + 1}] [Avg PSNR: {psnr:.4f}] [Avg SSIM: {ssim:.4f}]")

        if (epoch + 1) % 10 == 0 or (epoch + 1) == config['epochs']:
            save_path = os.path.join(samples_dir, f"epoch_{epoch + 1}.pth")
            torch.save({
                "epoch": epoch + 1,
                "psnr": psnr,
                "ssim": ssim,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict()
            }, save_path)

    print(f"Best PSNR: {best_psnr:.4f} and SSIM: {best_ssim:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config file')


    parser.add_argument('--spatial_mode', type=str, default='mamba',
                        choices=['mamba', 'transformer', 'cnn','deformable'],
                        help='选择空间建模模式 (mamba为默认, transformer为对比组, cnn为基础组)')

    parser.add_argument('--moe_k', type=int, choices=(1, 2, 3, 4), default=2,
                        help='Number of directional responses retained per location')
    parser.add_argument('--disable_moe', action='store_true', help='关闭 MoE 门控')
    parser.add_argument('--disable_spectral', action='store_true', help='关闭 SBM-FFN 频谱流')

    args = parser.parse_args()
    main(args)
