import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pyiqa
from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure
_niqe = pyiqa.create_metric('niqe', device='cpu')


def _assert_rgb_uint8(rgb: np.ndarray):
    assert isinstance(rgb, np.ndarray), "Input must be numpy array"
    assert rgb.ndim == 3 and rgb.shape[2] == 3, "Input must be HWC with 3 channels"
    assert rgb.dtype == np.uint8, f"dtype must be uint8, got {rgb.dtype}"

class PSNR(nn.Module):
    def __init__(self, crop_border=4, only_test_y_channel=False, data_range=1.0):
        super(PSNR, self).__init__()
        self.crop_border = crop_border
        self.only_test_y_channel = only_test_y_channel
        self.data_range = data_range

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:


        if self.crop_border > 0:
            b = self.crop_border
            x = x[:, :, b:-b, b:-b]

        x = x.float()


        if self.data_range != 1.0:
            x = x / float(self.data_range)

        return x.clamp(0.0, 1.0)

    def forward(self, img1, img2):
        img1 = self._prepare(img1)
        img2 = self._prepare(img2)

        return peak_signal_noise_ratio(img1, img2, data_range=1.0)


class SSIM(nn.Module):
    def __init__(self, crop_border=4, only_test_y_channel=False, data_range=1.0):
        super(SSIM, self).__init__()
        self.crop_border = crop_border
        self.only_test_y_channel = only_test_y_channel
        self.data_range = data_range

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if self.crop_border > 0:
            b = self.crop_border
            x = x[:, :, b:-b, b:-b]

        x = x.float()


        if self.data_range != 1.0:
            x = x / float(self.data_range)

        return x.clamp(0.0, 1.0)

    def forward(self, img1, img2):
        img1 = self._prepare(img1)
        img2 = self._prepare(img2)

        return structural_similarity_index_measure(img1, img2, data_range=1.0)



class PSNR(nn.Module):
    def __init__(self, crop_border=4, only_test_y_channel=False, data_range=1.0):
        super(PSNR, self).__init__()
        self.crop_border = crop_border
        self.only_test_y_channel = only_test_y_channel
        self.data_range = data_range

    def forward(self, img1, img2):
        if self.only_test_y_channel:
            img1 = img1[:, 0:1, :, :]
            img2 = img2[:, 0:1, :, :]

        if self.crop_border > 0:
            img1 = img1[:, :, self.crop_border:-self.crop_border, self.crop_border:-self.crop_border]
            img2 = img2[:, :, self.crop_border:-self.crop_border, self.crop_border:-self.crop_border]

        mse = F.mse_loss(img1, img2)
        psnr = 10. * torch.log10(self.data_range * self.data_range / mse)
        return psnr

"""
class SSIM(nn.Module):
    def __init__(self, crop_border=4, only_test_y_channel=False, data_range=255.0):
        super(SSIM, self).__init__()
        self.crop_border = crop_border
        self.only_test_y_channel = only_test_y_channel
        self.data_range = data_range

    def forward(self, img1, img2):
        if self.only_test_y_channel:
            img1 = img1[:, 0:1, :, :]
            img2 = img2[:, 0:1, :, :]

        if self.crop_border > 0:
            img1 = img1[:, :, self.crop_border:-self.crop_border, self.crop_border:-self.crop_border]
            img2 = img2[:, :, self.crop_border:-self.crop_border, self.crop_border:-self.crop_border]

        C1 = (0.01 * self.data_range) ** 2
        C2 = (0.03 * self.data_range) ** 2

        img1 = img1.float()
        img2 = img2.float()

        kernel = torch.ones(1, 1, 11, 11).to(img1.device) / 121
        kernel = kernel.expand(img1.size(1), 1, 11, 11)

        mu1 = F.conv2d(img1, kernel, padding=5, groups=img1.size(1))
        mu2 = F.conv2d(img2, kernel, padding=5, groups=img2.size(1))

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, kernel, padding=5, groups=img1.size(1)) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, kernel, padding=5, groups=img1.size(1)) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, kernel, padding=5, groups=img1.size(1)) - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
        return ssim_map.mean()
"""





def _to_numpy_uint8_rgb(img_t: torch.Tensor) -> np.ndarray:
    img = img_t.detach().float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    img = (img * 255.0 + 0.5).astype(np.uint8)
    return img


def _entropy_gray_uint8(gray: np.ndarray) -> float:
    hist = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    p = hist / (hist.sum() + 1e-12)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def uciqe_rgb_uint8(rgb: np.ndarray) -> float:

    if rgb.shape[-1] == 3:
        bgr = rgb[..., ::-1]
    else:
        raise ValueError("Input must be RGB image")

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)


    delta = np.std(H.astype(np.float32)) / 180.0


    mu = np.mean(S.astype(np.float32)) / 255.0


    V = V.astype(np.float32) / 255.0
    v = V.flatten()
    v.sort()

    n = len(v)
    k = max(1, int(0.01 * n))
    bottom = np.mean(v[:k])
    top = np.mean(v[-k:])
    con_l = top - bottom


    c1, c2, c3 = 0.4680, 0.2745, 0.2576
    return float(c1 * delta + c2 * con_l + c3 * mu)

import numpy as np
import cv2

def _eme(channel: np.ndarray, block_size: int = 5) -> float:

    ch = channel.astype(np.float64)
    m, n = ch.shape
    patchsz = int(block_size)


    new_m = m if (m % patchsz == 0) else (m - (m % patchsz) + patchsz)
    new_n = n if (n % patchsz == 0) else (n - (n % patchsz) + patchsz)
    if new_m != m or new_n != n:

        ch = cv2.resize(ch, (new_n, new_m), interpolation=cv2.INTER_LINEAR)
        m, n = ch.shape

    k1 = m // patchsz
    k2 = n // patchsz
    if k1 == 0 or k2 == 0:
        return 0.0

    EME = 0.0
    for i in range(0, m, patchsz):
        for j in range(0, n, patchsz):
            patch = ch[i:i+patchsz, j:j+patchsz]
            mx = float(np.max(patch))
            mn = float(np.min(patch))

            if mx != 0.0 and mn != 0.0:
                EME += np.log(mx / mn)

    EME = (2.0 / (k1 * k2)) * abs(EME)
    return float(EME)


def _amee(channel: np.ndarray, block_size: int = 5) -> float:
    ch = channel.astype(np.float64)
    m, n = ch.shape
    patchsz = int(block_size)

    new_m = m if (m % patchsz == 0) else (m - (m % patchsz) + patchsz)
    new_n = n if (n % patchsz == 0) else (n - (n % patchsz) + patchsz)
    if new_m != m or new_n != n:
        ch = cv2.resize(ch, (new_n, new_m), interpolation=cv2.INTER_LINEAR)
        m, n = ch.shape

    k1 = m // patchsz
    k2 = n // patchsz
    if k1 == 0 or k2 == 0:
        return 0.0

    AMEE = 0.0
    for i in range(0, m, patchsz):
        for j in range(0, n, patchsz):
            patch = ch[i:i+patchsz, j:j+patchsz]
            Max = float(np.max(patch))
            Min = float(np.min(patch))


            if ((Max != 0.0 or Min != 0.0) and (Max != Min)):
                r = (Max - Min) / (Max + Min)
                AMEE += np.log(r) * r

    AMEE = (1.0 / (k1 * k2)) * abs(AMEE)
    return float(AMEE)



def uiqm_rgb_uint8_matlab(rgb: np.ndarray) -> float:
    _assert_rgb_uint8(rgb)
    """
    UIQM EXACTLY aligned with the provided MATLAB implementation:
      UIQM = c1*UICM + c2*UISM + c3*UIConM
      c1=0.0282, c2=0.2953, c3=3.5753
    """
    img = rgb.astype(np.float64)
    R, G, B = img[..., 0], img[..., 1], img[..., 2]


    RG = R - G
    YB = 0.5 * (R + G) - B

    def _trimmed_mean_std_matlab(x: np.ndarray, alphaL: float = 0.1, alphaR: float = 0.1):
        xf = x.reshape(-1).astype(np.float64)
        xf.sort()
        K = xf.size

        lo = int(np.int32(alphaL * K + 1)) - 1
        hi = int(np.int32(K * (1 - alphaR)))
        if hi <= lo:
            mean = float(xf.mean()) if K > 0 else 0.0
            std  = float(xf.std(ddof=0)) if K > 0 else 0.0
            return mean, std
        xt = xf[lo:hi]
        N = K * (1 - alphaL - alphaR)
        mean = float(np.sum(xt) / N)
        std  = float(np.sqrt(np.sum((xt - mean) ** 2) / N))
        return mean, std

    meanRG, deltaRG = _trimmed_mean_std_matlab(RG, 0.1, 0.1)
    meanYB, deltaYB = _trimmed_mean_std_matlab(YB, 0.1, 0.1)

    uicm = (-0.0268) * np.sqrt(meanRG**2 + meanYB**2) +\
            (0.1586) * np.sqrt(deltaRG**2 + deltaYB**2)


    hx = np.array([[ 1,  2,  1],
                   [ 0,  0,  0],
                   [-1, -2, -1]], dtype=np.float64)
    hy = np.array([[-1,  0,  1],
                   [-2,  0,  2],
                   [-1,  0,  1]], dtype=np.float64)

    def _sobel_abs_sum(I: np.ndarray) -> np.ndarray:
        gx = cv2.filter2D(I, ddepth=-1, kernel=hx, borderType=cv2.BORDER_REPLICATE)
        gy = cv2.filter2D(I, ddepth=-1, kernel=hy, borderType=cv2.BORDER_REPLICATE)
        return np.abs(gx + gy)

    SobelR = _sobel_abs_sum(R)
    SobelG = _sobel_abs_sum(G)
    SobelB = _sobel_abs_sum(B)

    patchsz = 5
    EMER = _eme(SobelR, block_size=patchsz)
    EMEG = _eme(SobelG, block_size=patchsz)
    EMEB = _eme(SobelB, block_size=patchsz)

    lambdaR, lambdaG, lambdaB = 0.299, 0.587, 0.114
    uism = lambdaR * EMER + lambdaG * EMEG + lambdaB * EMEB


    AMEER = _amee(R, block_size=patchsz)
    AMEEG = _amee(G, block_size=patchsz)
    AMEEB = _amee(B, block_size=patchsz)
    uiconm = AMEER + AMEEG + AMEEB


    c1, c2, c3 = 0.0282, 0.2953, 3.5753
    uiqm = c1 * uicm + c2 * uism + c3 * uiconm
    return float(uiqm)

def uiqm_rgb_uint8(rgb: np.ndarray) -> float:
    import cv2


    rgb_f = rgb.astype(np.float32)
    R, G, B = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    RG = R - G
    YB = 0.5 * (R + G) - B


    def _trimmed_stats(x, trim=0.1):
        xf = x.reshape(-1)
        xf = np.sort(xf)
        n = len(xf)
        lo = int(trim * n)
        hi = int((1 - trim) * n)
        if hi <= lo:
            return float(np.mean(xf)), float(np.std(xf))
        xt = xf[lo:hi]
        return float(np.mean(xt)), float(np.std(xt))

    mu_rg, sigma_rg = _trimmed_stats(RG)
    mu_yb, sigma_yb = _trimmed_stats(YB)
    uicm = np.sqrt(mu_rg * mu_rg + mu_yb * mu_yb) + 0.3 * np.sqrt(sigma_rg * sigma_rg + sigma_yb * sigma_yb)


    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(sobelx * sobelx + sobely * sobely)
    uism = _eme(mag, block_size=8)


    uiconm = _eme(gray, block_size=8)


    a, b, c = 0.0282, 0.2953, 3.5753
    return float(a * uicm + b * uism + c * uiconm)

import numpy as np
import cv2




def _entropy_from_hist(p: np.ndarray, eps: float = 1e-12) -> float:
    p = p.astype(np.float64)
    p = p / (p.sum() + eps)
    return float(-(p * np.log2(p + eps)).sum())

def _cross_entropy_from_hist(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:

    p = p.astype(np.float64); q = q.astype(np.float64)
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)
    return float(-(p * np.log2(q + eps)).sum())

def _hist_uint8(x: np.ndarray, bins: int = 256) -> np.ndarray:

    h = cv2.calcHist([x], [0], None, [bins], [0, 256]).reshape(-1)
    return h





def _ceiq_pseudo_reference_rgb_uint8(rgb: np.ndarray) -> np.ndarray:

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[..., 0]
    y_eq = cv2.equalizeHist(y)
    ycrcb_eq = ycrcb.copy()
    ycrcb_eq[..., 0] = y_eq
    bgr_eq = cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)
    rgb_eq = cv2.cvtColor(bgr_eq, cv2.COLOR_BGR2RGB)
    return rgb_eq





def _ssim_gray_uint8(x: np.ndarray, y: np.ndarray, data_range: float = 255.0) -> float:
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    kernel = np.ones((11, 11), np.float32) / 121.0
    mu1 = cv2.filter2D(x, -1, kernel, borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.filter2D(y, -1, kernel, borderType=cv2.BORDER_REFLECT)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(x * x, -1, kernel, borderType=cv2.BORDER_REFLECT) - mu1_sq
    sigma2_sq = cv2.filter2D(y * y, -1, kernel, borderType=cv2.BORDER_REFLECT) - mu2_sq
    sigma12  = cv2.filter2D(x * y, -1, kernel, borderType=cv2.BORDER_REFLECT) - mu1_mu2

    num = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = num / (den + 1e-12)
    return float(ssim_map.mean())




def ceiq_rgb_uint8(
    rgb: np.ndarray,
    bins: int = 256,
    score_mode: str = "features_only",
    svr_predict_fn=None,
):
    assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3

    pr = _ceiq_pseudo_reference_rgb_uint8(rgb)


    y1 = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[..., 0]
    y2 = cv2.cvtColor(pr,  cv2.COLOR_RGB2YCrCb)[..., 0]


    h1 = _hist_uint8(y1, bins=bins)
    h2 = _hist_uint8(y2, bins=bins)


    f_ssim = _ssim_gray_uint8(y1, y2, data_range=255.0)
    f_ent1 = _entropy_from_hist(h1)
    f_ent2 = _entropy_from_hist(h2)
    f_ce12 = _cross_entropy_from_hist(h1, h2)
    f_ce21 = _cross_entropy_from_hist(h2, h1)

    feat_vec = np.array([f_ssim, f_ent1, f_ent2, f_ce12, f_ce21], dtype=np.float32)
    feat = {
        "CEIQ_SSIM": float(f_ssim),
        "CEIQ_Ent_in": float(f_ent1),
        "CEIQ_Ent_pr": float(f_ent2),
        "CEIQ_CE_in_pr": float(f_ce12),
        "CEIQ_CE_pr_in": float(f_ce21),
        "CEIQ_feat5": feat_vec,
    }

    if score_mode == "features_only":
        return None, feat

    if score_mode == "svr":
        if svr_predict_fn is None:
            raise ValueError("score_mode='svr' requires svr_predict_fn(feat_vec)->float")
        score = float(svr_predict_fn(feat_vec))
        return score, feat

    raise ValueError(f"Unknown score_mode={score_mode}")



@torch.no_grad()
def niqe_rgb_uint8_origin(rgb_uint8: np.ndarray, device: str = 'cpu') -> float:
    rgb_uint8 = np.ascontiguousarray(rgb_uint8)
    x = torch.from_numpy(rgb_uint8).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255.0

    global _niqe
    if next(_niqe.parameters()).device != x.device:
        _niqe = _niqe.to(x.device)

    return float(_niqe(x).mean().item())

def niqe_rgb_uint8(rgb_uint8):

    x = torch.from_numpy(rgb_uint8).permute(2,0,1).unsqueeze(0).float() / 255.0
    return float(_niqe(x).item())

from brisque import BRISQUE
import cv2

_brisque = pyiqa.create_metric('brisque', device='cpu')

@torch.no_grad()
def brisque_rgb_uint8(rgb_uint8: np.ndarray, device: str = 'cpu') -> float:
    rgb_uint8 = np.ascontiguousarray(rgb_uint8)
    x = torch.from_numpy(rgb_uint8).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255.0

    global _brisque
    if next(_brisque.parameters()).device != x.device:
        _brisque = _brisque.to(x.device)

    return float(_brisque(x).mean().item())





def compute_no_ref_metrics_batch(img_batch: torch.Tensor, compute_ceiq: bool = True) -> dict:
    sums = {"UCIQE": 0.0, "UIQM": 0.0, "NIQE": 0.0, "BRISQUE": 0.0}
    if compute_ceiq:
        sums["CEIQ"] = 0.0

    B = img_batch.shape[0]
    for i in range(B):
        rgb = _to_numpy_uint8_rgb(img_batch[i])

        sums["UCIQE"] += uciqe_rgb_uint8(rgb)
        sums["UIQM"] += uiqm_rgb_uint8(rgb)
        sums["NIQE"] += niqe_rgb_uint8(rgb)
        sums["BRISQUE"] += brisque_rgb_uint8(rgb)



    return {k: v / max(B, 1) for k, v in sums.items()}
