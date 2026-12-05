"""Image losses and quality metrics (Phase 3)."""
import torch
import torch.nn.functional as F


def psnr(a, b):
    """Peak signal-to-noise ratio in dB; higher is better."""
    return (-10 * torch.log10(torch.mean((a - b) ** 2))).item()


def _gaussian_window(size, sigma, channels, device):
    x = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-x**2 / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()


def ssim(a, b, size=11, sigma=1.5):
    """Structural similarity of two (H,W,3) images, in [-1, 1]; 1 = identical.

    PSNR only compares pixel by pixel. SSIM compares small patches (an 11x11
    Gaussian window): their brightness (means), contrast (variances) and
    structure (covariance). It punishes blur and lost texture more than PSNR
    does. Same settings as 3DGS.
    """
    a = a.permute(2, 0, 1)[None]
    b = b.permute(2, 0, 1)[None]
    win = _gaussian_window(size, sigma, a.shape[1], a.device)

    def blur(x):
        return F.conv2d(x, win, padding=size // 2, groups=x.shape[1])

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a**2
    var_b = blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return s.mean()


def gs_loss(render, target, ssim_weight=0.2):
    """The 3DGS training loss: 0.8 * L1 + 0.2 * (1 - SSIM)."""
    return (1 - ssim_weight) * (render - target).abs().mean() + ssim_weight * (1 - ssim(render, target))
