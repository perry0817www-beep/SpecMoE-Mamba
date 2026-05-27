import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pyiqa


from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity



try:
    from uciqe import batch_uciqe
    from uiqm import batch_uiqm
except ImportError:

    def batch_uciqe(x): return torch.tensor([0.0])
    def batch_uiqm(x): return torch.tensor([0.0])
    print("Warning: metrics.uciqe/uiqm not found. Please copy the 'metrics' folder to align perfectly.")


_niqe = pyiqa.create_metric('niqe', device='cpu')
_brisque = pyiqa.create_metric('brisque', device='cpu')




class PSNR(nn.Module):
    def __init__(self, crop_border=0, only_test_y_channel=False, data_range=1.0):
        super(PSNR, self).__init__()

        self.crop_border = crop_border
        self.data_range = data_range

    def forward(self, img1, img2):

        img1 = img1.clamp(0.0, 1.0)
        img2 = img2.clamp(0.0, 1.0)

        if self.crop_border > 0:
            b = self.crop_border
            img1 = img1[:, :, b:-b, b:-b]
            img2 = img2[:, :, b:-b, b:-b]


        return peak_signal_noise_ratio(img1, img2, data_range=self.data_range)




class SSIM(nn.Module):
    def __init__(self, crop_border=0, only_test_y_channel=False, data_range=1.0):
        super(SSIM, self).__init__()
        self.crop_border = crop_border
        self.data_range = data_range

    def forward(self, img1, img2):
        img1 = img1.clamp(0.0, 1.0)
        img2 = img2.clamp(0.0, 1.0)

        if self.crop_border > 0:
            b = self.crop_border
            img1 = img1[:, :, b:-b, b:-b]
            img2 = img2[:, :, b:-b, b:-b]

        return structural_similarity_index_measure(img1, img2, data_range=self.data_range)




def compute_no_ref_metrics_batch(img_batch: torch.Tensor) -> dict:
    img_batch = img_batch.clamp(0, 1)



    uciqe_val = batch_uciqe(img_batch)
    uiqm_val = batch_uiqm(img_batch)


    niqe_val = _niqe(img_batch.cpu()).mean().item()
    brisque_val = _brisque(img_batch.cpu()).mean().item()

    return {
        "UCIQE": float(uciqe_val),
        "UIQM": float(uiqm_val),
        "NIQE": float(niqe_val),
        "BRISQUE": float(brisque_val)
    }


def _to_numpy_uint8_rgb(img_t: torch.Tensor) -> np.ndarray:
    img = img_t.detach().float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    img = (img * 255.0 + 0.5).astype(np.uint8)
    return img
