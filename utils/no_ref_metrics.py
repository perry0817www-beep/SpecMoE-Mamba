import warnings
from typing import Dict

import numpy as np
import torch
import cv2
from skimage import color
from skimage.measure import shannon_entropy


try:
    import piq
    _HAS_PIQ = True
except ImportError:
    piq = None
    _HAS_PIQ = False
    warnings.warn(
        "[no_ref_metrics] 'piq' 未安装，NIQE / BRISQUE / PI 将返回 0.0。"
        " 如需这些指标，请先 `pip install piq`。"
    )




def _to_numpy_rgb01(t: torch.Tensor) -> np.ndarray:
    if t.dim() == 4:
        t = t[0]
    x = t.detach().cpu().float().clamp(0.0, 1.0)
    x = x.permute(1, 2, 0).numpy()
    return x




def _uciqe_single(img01: np.ndarray) -> float:

    lab = color.rgb2lab(img01)
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]


    chroma = np.sqrt(a ** 2 + b ** 2)


    sigma_c = np.std(chroma)


    L_vec = L.flatten()
    L_sorted = np.sort(L_vec)
    n = L_sorted.size
    low = L_sorted[int(0.01 * n)]
    high = L_sorted[int(0.99 * n)]
    con_l = high - low


    sigma_s = np.std(chroma)


    c1, c2, c3 = 0.4680, 0.2745, 0.2576
    uciqe = c1 * sigma_c + c2 * con_l + c3 * sigma_s
    return float(uciqe)




def _uicm(img01: np.ndarray) -> float:
    img = (img01 * 255.0).astype(np.float32)
    R = img[:, :, 2]
    G = img[:, :, 1]
    B = img[:, :, 0]

    RG = R - G
    YB = 0.5 * (R + G) - B

    mu_rg, mu_yb = np.mean(RG), np.mean(YB)
    sig_rg, sig_yb = np.std(RG), np.std(YB)

    r = np.sqrt(mu_rg ** 2 + mu_yb ** 2)
    s = np.sqrt(sig_rg ** 2 + sig_yb ** 2)

    alpha = 0.0268
    beta = 0.1586
    uicm = (-alpha * r) + (beta * s)
    return float(uicm)


def _uisn_single_channel(channel: np.ndarray) -> float:

    gx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3)
    g = np.sqrt(gx ** 2 + gy ** 2)


    g_norm = (g - g.min()) / (g.max() - g.min() + 1e-6)
    return float(np.mean(g_norm))


def _uism(img01: np.ndarray) -> float:
    img = (img01 * 255.0).astype(np.float32)
    R = img[:, :, 2]
    G = img[:, :, 1]
    B = img[:, :, 0]

    r_sharp = _uisn_single_channel(R)
    g_sharp = _uisn_single_channel(G)
    b_sharp = _uisn_single_channel(B)


    alpha_r, alpha_g, alpha_b = 0.299, 0.587, 0.114
    uism = alpha_r * r_sharp + alpha_g * g_sharp + alpha_b * b_sharp
    return float(uism)


def _uiconm(img01: np.ndarray) -> float:
    gray = cv2.cvtColor((img01 * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = gray.astype(np.float32) / 255.0
    return float(gray.std())


def _uiqm_single(img01: np.ndarray) -> float:
    uicm = _uicm(img01)
    uism = _uism(img01)
    uiconm = _uiconm(img01)


    c1, c2, c3 = 0.0282, 0.2953, 3.5753
    uiqm = c1 * uicm + c2 * uism + c3 * uiconm
    return float(uiqm)




def _entropy_single(img01: np.ndarray) -> float:
    gray = cv2.cvtColor((img01 * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return float(shannon_entropy(gray))


def _niqe_single(t_img: torch.Tensor) -> float:
    if not _HAS_PIQ:
        return 0.0

    with torch.no_grad():
        val = piq.niqe(t_img.unsqueeze(0)).item()
    return float(val)


def _brisque_single(t_img: torch.Tensor) -> float:
    if not _HAS_PIQ:
        return 0.0
    with torch.no_grad():
        val = piq.brisque(t_img.unsqueeze(0)).item()
    return float(val)


def _pi_single(niqe_val: float, ma_val: float = None) -> float:
    if ma_val is None:
        return float(niqe_val)
    return 0.5 * (10.0 - ma_val) + 0.5 * niqe_val




def _uranker_single(img01: np.ndarray) -> float:
    return 0.0


def _pcqi_single(img01: np.ndarray) -> float:
    return 0.0


def _ccf_single(img01: np.ndarray) -> float:
    return 0.0




def compute_iqa_metrics_batch(restored_batch: torch.Tensor) -> Dict[str, float]:
    restored_batch = restored_batch.clamp(0.0, 1.0)
    B = restored_batch.size(0)

    sums = dict(
        UIQM=0.0,
        UCIQE=0.0,
        URanker=0.0,
        PCQI=0.0,
        CCF=0.0,
        NIQE=0.0,
        Entropy=0.0,
        BRISQE=0.0,
        PI=0.0,
    )

    for b in range(B):
        t_img = restored_batch[b]
        img01 = _to_numpy_rgb01(t_img)

        uiqm = _uiqm_single(img01)
        uciqe = _uciqe_single(img01)
        ent = _entropy_single(img01)

        niqe_val = _niqe_single(t_img)
        brisque_val = _brisque_single(t_img)
        pi_val = _pi_single(niqe_val)

        uranker_val = _uranker_single(img01)
        pcqi_val = _pcqi_single(img01)
        ccf_val = _ccf_single(img01)

        sums["UIQM"] += uiqm
        sums["UCIQE"] += uciqe
        sums["Entropy"] += ent
        sums["NIQE"] += niqe_val
        sums["BRISQE"] += brisque_val
        sums["PI"] += pi_val
        sums["URanker"] += uranker_val
        sums["PCQI"] += pcqi_val
        sums["CCF"] += ccf_val

    for k in sums:
        sums[k] /= max(B, 1)

    return sums
