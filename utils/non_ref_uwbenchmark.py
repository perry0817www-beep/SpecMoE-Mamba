import cv2
import math
import numpy as np
import kornia.color as color
import torch
import torch.nn.functional as F


sobel_kernel_x = torch.tensor(
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
).reshape(1, 1, 3, 3)

sobel_kernel_y = torch.tensor(
    [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
).reshape(1, 1, 3, 3)


def uciqe(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    H, S, V = cv2.split(hsv)

    delta = np.std(H) / 180.0
    mu = np.mean(S) / 255.0

    n, m = V.shape
    number = max(1, math.floor(n * m / 100))
    v = V.flatten().astype(np.float32) / 255.0
    v.sort()

    bottom = np.sum(v[:number]) / number
    top = np.sum(v[-number:]) / number
    conl = top - bottom

    return 0.4680 * delta + 0.2745 * conl + 0.2576 * mu


def torch_uciqe(image: torch.Tensor):
    hsv = color.rgb_to_hsv(image.unsqueeze(0)).squeeze(0)
    H, S, V = torch.chunk(hsv, 3, dim=0)

    delta = torch.std(H) / (2 * math.pi)
    mu = torch.mean(S)

    n, m = V.shape[1], V.shape[2]
    number = max(1, math.floor(n * m / 100))

    v = V.flatten()
    v, _ = v.sort()
    bottom = torch.sum(v[:number]) / number
    top = torch.sum(v[-number:]) / number
    conl = top - bottom

    return 0.4680 * delta + 0.2745 * conl + 0.2576 * mu


def batch_uciqe(images: torch.Tensor):
    uciqe_sum = 0.0
    for img in images:
        uciqe_sum += torch_uciqe(img)
    return uciqe_sum / len(images)


def _uiconm(x, window_size):
    k1 = x.shape[2] // window_size
    k2 = x.shape[1] // window_size
    x = x[:, :k2 * window_size, :k1 * window_size]

    w = -1.0 / (k1 * k2)
    alpha = 1

    x = x.unfold(1, window_size, window_size).unfold(2, window_size, window_size)
    x = x.reshape(-1, k2, k1, window_size, window_size)

    min_ = torch.min(torch.min(torch.min(x, dim=-1).values, dim=-1).values, dim=0).values
    max_ = torch.max(torch.max(torch.max(x, dim=-1).values, dim=-1).values, dim=0).values

    top = max_ - min_
    bot = max_ + min_

    ratio = top / bot
    val = alpha * torch.pow(ratio, alpha) * torch.log(ratio)

    val = torch.where(
        torch.isnan(val) | (bot == 0.0) | (top == 0.0),
        torch.zeros_like(val),
        val
    )

    return w * val.sum()


def mu_a(x, alpha_L=0.1, alpha_R=0.1):
    x = x.sort()[0]
    K = len(x)
    T_a_L = math.ceil(alpha_L * K)
    T_a_R = math.floor(alpha_R * K)

    denom = max(1, K - T_a_L - T_a_R)
    weight = 1.0 / denom

    s = int(T_a_L + 1)
    e = int(K - T_a_R)
    val = torch.sum(x[s:e])
    return weight * val


def s_a(x, mu):
    return torch.sum(torch.pow(x - mu, 2)) / len(x)


def _uicm(x):
    R = x[0, :, :].flatten()
    G = x[1, :, :].flatten()
    B = x[2, :, :].flatten()

    RG = R - G
    YB = ((R + G) / 2.0) - B

    mu_a_RG = mu_a(RG)
    mu_a_YB = mu_a(YB)

    s_a_RG = s_a(RG, mu_a_RG)
    s_a_YB = s_a(YB, mu_a_YB)

    l = torch.sqrt(torch.pow(mu_a_RG, 2) + torch.pow(mu_a_YB, 2))
    r = torch.sqrt(s_a_RG + s_a_YB)

    return (-0.0268 * l) + (0.1586 * r)


def sobel_torch(x):
    x = x.squeeze(0)
    dx = F.conv2d(x[None, None], sobel_kernel_x.to(x.device), padding=1)
    dy = F.conv2d(x[None, None], sobel_kernel_y.to(x.device), padding=1)
    mag = torch.hypot(dx, dy)
    mag *= 255.0 / torch.max(mag).clamp(min=1e-8)
    return mag.squeeze()


def eme(x, window_size):
    k1 = x.shape[1] // window_size
    k2 = x.shape[0] // window_size
    x = x[:k2 * window_size, :k1 * window_size]

    x = x.view(k2, window_size, k1, window_size)
    x = x.permute(0, 2, 1, 3).contiguous().view(-1, window_size * window_size)

    max_vals, _ = torch.max(x, dim=1)
    min_vals, _ = torch.min(x, dim=1)

    non_zero_mask = (min_vals != 0) & (max_vals != 0)
    log_ratios = torch.zeros_like(max_vals)
    log_ratios[non_zero_mask] = torch.log(max_vals[non_zero_mask] / min_vals[non_zero_mask])

    val = log_ratios.sum()
    w = 2.0 / (k1 * k2)
    return w * val


def _uism(x):
    R = x[0, :, :]
    G = x[1, :, :]
    B = x[2, :, :]

    Rs = sobel_torch(R)
    Gs = sobel_torch(G)
    Bs = sobel_torch(B)

    R_edge_map = Rs * R
    G_edge_map = Gs * G
    B_edge_map = Bs * B

    r_eme = eme(R_edge_map, 10)
    g_eme = eme(G_edge_map, 10)
    b_eme = eme(B_edge_map, 10)

    lambda_r = 0.299
    lambda_g = 0.587
    lambda_b = 0.144

    return (lambda_r * r_eme) + (lambda_g * g_eme) + (lambda_b * b_eme)


def torch_uiqm(img: torch.Tensor):
    x = img * 255.0

    c1 = 0.0282
    c2 = 0.2953
    c3 = 3.5753

    uicm = _uicm(x)
    uism = _uism(x)
    uiconm = _uiconm(x, 10)

    return (c1 * uicm) + (c2 * uism) + (c3 * uiconm)


def batch_uiqm(images: torch.Tensor):
    uiqm_sum = 0.0
    for img in images:
        uiqm_sum += torch_uiqm(img)
    return uiqm_sum / len(images)
