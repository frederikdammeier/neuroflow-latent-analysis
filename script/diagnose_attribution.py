"""
Diagnostics for the "gradient attribution lands on low-content image regions" failure mode in the
image -> fMRI direction (CLIP -> XFM -> NeuroVAE.generate -> ROI target).

The pixel gradient of the target factorises along the pipeline:

    d target / d x  =  J_enc(x)^T  g_clip,     g_clip = J_xfm^T  g_nv,     g_nv_i = w_i * u

with J_enc the CLIP-encoder Jacobian (pixels -> 256 tokens), J_xfm the 20-step Euler XFM Jacobian,
and w_i the weights of `NeuroVAE.pre_proj2` (a Conv1d(256 -> 1) that collapses the token axis in
`generate`, so every NeuroVAE token receives the same direction u scaled by a fixed positional
scalar w_i). This script measures each factor separately to find out which one is responsible:

  1. g_nv map        : per-token norm of d target / d (NeuroVAE embedding); expected ~ |w_i|
                       (also reports how rank-1 the token gradients are).
  2. g_clip map      : per-token norm of d target / d (CLIP tokens) -> effect of the XFM.
  3. encoder gain    : target-independent pixel sensitivity of the CLIP encoder, estimated with
                       Hutchinson probes (E_v[(J_enc^T v)^2] = per-pixel Frobenius norm of J_enc).
  4. null pullbacks  : J_enc^T applied to *uninformative* token gradients (token-permuted g_clip,
                       random g_clip with the same per-token norms, uniform g_clip). If these
                       reproduce the real pixel map, the map is set by the encoder, not the target.
  5. content maps    : local contrast (std), over/under-exposure and token norms of the CLIP output.
  6. summary stats   : Spearman correlations on the 16x16 token grid, and the share of attribution
                       mass falling on the 25% lowest-contrast patches (0.25 = uniform).
  7. optional        : occlusion map (--occlusion) as a gradient-free reference.

Usage (from script/, same config format as full_inference_differentiable.py; needs
encode_images, clip_to_neurovae and decode_fmri enabled):

    python diagnose_attribution.py --config_path ../configs/smooth_grad.yaml [--occlusion]

Outputs go to the run directory created by `setup_run`: `diagnostics_<image>.png`,
`diagnostics_<image>.pt` (all maps) and `summary.json`.
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F

from inference_utils import get_image_paths, CLIPImageDataset, Config, setup_run
from full_inference_differentiable import (
    ClipEncodeStage, XfmForwardStage, NeuroVaeDecodeStage,
    MaskedMeanStage, MaskedPositiveMeanStage, MaskedNegativeMeanStage, MaskedRelativeMeanStage,
)

GRID = 16  # ViT-bigG-14 at 224 px with 14 px patches -> 16 x 16 tokens


def build_target(name: str, mask: torch.Tensor):
    targets = {
        "masked_mean": MaskedMeanStage,
        "masked_positive_mean": MaskedPositiveMeanStage,
        "masked_negative_mean": MaskedNegativeMeanStage,
        "masked_relative_mean": MaskedRelativeMeanStage,
    }
    if name not in targets:
        raise ValueError(f"Unknown target: {name}")
    return targets[name](mask)


# ----------------------------------------------------------------------------- helpers


def pool_pixels(a: torch.Tensor) -> torch.Tensor:
    """[H, W] -> [16, 16] by area averaging."""
    return F.adaptive_avg_pool2d(a[None, None].float(), GRID)[0, 0]


def pixel_mag(g: torch.Tensor) -> torch.Tensor:
    """[1, C, H, W] gradient -> [H, W] magnitude (sum of |.| over channels)."""
    return g.abs().sum(1)[0]


def tok_map(t: torch.Tensor) -> torch.Tensor:
    """[256] -> [16, 16]."""
    return t.reshape(GRID, GRID)


def tok_norm_map(t: torch.Tensor) -> torch.Tensor:
    """[1, 256, D] -> [16, 16] L2 norm per token."""
    return tok_map(t[0].norm(dim=-1))


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    def rank(v):
        return v.flatten().argsort().argsort().float()
    ra, rb = rank(a), rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = ra.norm() * rb.norm()
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def low_content_mass(attr_map: torch.Tensor, content_std_map: torch.Tensor, q: float = 0.25):
    """Share of (non-negative) map mass on the q-fraction lowest-contrast patches."""
    m = attr_map.flatten().clamp(min=0)
    thresh = torch.quantile(content_std_map.flatten(), q)
    low = content_std_map.flatten() <= thresh
    return float(m[low].sum() / m.sum().clamp(min=1e-12))


def content_maps(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Image-side proxies for semantic content, pooled to the token grid. x: [1, 3, H, W] in [0, 1]."""
    lum = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[None]  # [1, 1, H, W]
    k = max(3, (lum.shape[-1] // GRID) | 1)
    mean = F.avg_pool2d(lum, k, stride=1, padding=k // 2)
    var = (F.avg_pool2d(lum ** 2, k, stride=1, padding=k // 2) - mean ** 2).clamp(min=0)
    gx = lum[..., :, 1:] - lum[..., :, :-1]
    gy = lum[..., 1:, :] - lum[..., :-1, :]
    edge = F.pad(gx.abs(), (0, 1, 0, 0)) + F.pad(gy.abs(), (0, 0, 0, 1))
    extreme = ((lum - 0.5).abs() > 0.4).float()
    return {
        "content_std": pool_pixels(var[0, 0].sqrt()),
        "content_edge": pool_pixels(edge[0, 0]),
        "exposure_extreme": pool_pixels(extreme[0, 0]),
    }


def hutchinson_pixel_gain(out: torch.Tensor, x: torch.Tensor, n_probes: int) -> torch.Tensor:
    """
    Target-independent pixel sensitivity of `out` (e.g. all CLIP tokens) w.r.t. `x`:
    sqrt(E_v[(J^T v)^2]) per pixel with Rademacher probes v, i.e. the per-pixel Frobenius norm of J.
    """
    acc = torch.zeros_like(x)
    for _ in range(n_probes):
        v = torch.randint_like(out, 2) * 2 - 1
        g, = torch.autograd.grad(out, x, grad_outputs=v, retain_graph=True)
        acc += g ** 2
    return (acc / n_probes).sqrt()


# ----------------------------------------------------------------------------- main routine


class Diagnoser:
    def __init__(self, config: Config, n_probes: int):
        self.device = config.device
        self.n_probes = n_probes
        self.clip = ClipEncodeStage(config.clip.model_name, config.clip.pretrained_path)
        self.xfm = XfmForwardStage(config.xfm.checkpoint_path)
        self.dec = NeuroVaeDecodeStage(config.neurovae.checkpoint_path, config.neurovae.config_path)
        mask = torch.load(config.xai.roi_mask_dir)
        self.target = build_target(config.xai.target, mask)
        for stage in (self.clip, self.xfm, self.dec, self.target):
            stage.load(self.device)
        # NeuroVAE.generate: pre_proj2 = Conv1d(256 -> 1): positional scalar weight per token
        self.w = self.dec.model.pre_proj2.weight.detach()[0, :, 0].float()  # [256]

    def forward_target(self, x):
        return self.target.forward(self.dec.forward(self.xfm.forward(self.clip.forward(x))))

    def analyse(self, x: torch.Tensor, occlusion: bool = False) -> dict[str, torch.Tensor]:
        x = x.clone().requires_grad_(True)
        clip_tok = self.clip.forward(x)
        nv_tok = self.xfm.forward(clip_tok)
        target = self.target.forward(self.dec.forward(nv_tok))
        clip_tok.retain_grad()
        nv_tok.retain_grad()

        g_x, g_clip, g_nv = torch.autograd.grad(
            target.sum(), [x, clip_tok, nv_tok], retain_graph=True
        )
        maps: dict[str, torch.Tensor] = {}
        maps["target_value"] = target.detach().flatten().cpu()
        maps["grad_pixel"] = pixel_mag(g_x).cpu()
        maps["grad_x_input"] = pixel_mag(g_x * (x.detach() - 0.5)).cpu()  # gray baseline, cf. notebook

        # 1./2. token-level gradients at the two interfaces
        maps["g_nv"] = tok_norm_map(g_nv).cpu()
        maps["g_clip"] = tok_norm_map(g_clip).cpu()
        maps["dec_weight_abs"] = tok_map(self.w.abs()).cpu()
        # rank-1 check: cosine of each token gradient with the mean direction (|cos| ~ 1 if g_nv_i = w_i * u)
        u = g_nv[0].mean(0, keepdim=True)
        cos = F.cosine_similarity(g_nv[0], u.expand_as(g_nv[0]), dim=-1).abs()
        maps["g_nv_cos_to_mean_dir"] = tok_map(cos).cpu()
        maps["clip_token_norm"] = tok_norm_map(clip_tok.detach()).cpu()
        maps["nv_token_norm"] = tok_norm_map(nv_tok.detach()).cpu()

        # 3. encoder gain (target independent)
        gain = hutchinson_pixel_gain(clip_tok, x, self.n_probes)
        maps["enc_gain_pixel"] = pixel_mag(gain).cpu()

        # 4. null pullbacks through the encoder (same norms/permuted/uniform token gradients)
        def pullback(gc):
            g, = torch.autograd.grad(clip_tok, x, grad_outputs=gc, retain_graph=True)
            return pixel_mag(g).cpu()

        perm = torch.randperm(g_clip.shape[1], device=g_clip.device)
        maps["pullback_real"] = pullback(g_clip)
        maps["pullback_permuted"] = pullback(g_clip[:, perm])
        rnd = torch.randn_like(g_clip)
        rnd = rnd / rnd.norm(dim=-1, keepdim=True) * g_clip.norm(dim=-1, keepdim=True)
        maps["pullback_random_same_norm"] = pullback(rnd)
        uni = torch.randn_like(g_clip[:, :1]).expand_as(g_clip)
        uni = uni / uni.norm(dim=-1, keepdim=True) * g_clip.norm(dim=-1).mean()
        maps["pullback_uniform_norm"] = pullback(uni)

        # 5. content proxies
        maps.update({k: v.cpu() for k, v in content_maps(x.detach()).items()})

        # 7. gradient-free reference
        if occlusion:
            maps["occlusion"] = self._occlusion(x.detach())
        del clip_tok, nv_tok, target
        return maps

    @torch.no_grad()
    def _occlusion(self, x: torch.Tensor) -> torch.Tensor:
        from captum.attr import Occlusion
        gray = torch.full_like(x, 0.5)
        h = x.shape[-1]
        occ = Occlusion(lambda inp: self.forward_target(inp))
        attr = occ.attribute(
            x, sliding_window_shapes=(3, h // 5, h // 5), strides=(3, h // 17, h // 17),
            baselines=gray, perturbations_per_eval=2,
        )
        return attr.sum(1)[0].cpu()  # signed [H, W]

    @staticmethod
    def summarise(maps: dict[str, torch.Tensor]) -> dict[str, float]:
        std = maps["content_std"]
        grad = pool_pixels(maps["grad_pixel"])
        pooled = {
            "grad_pixel": grad,
            "enc_gain": pool_pixels(maps["enc_gain_pixel"]),
            "pullback_real": pool_pixels(maps["pullback_real"]),
            "pullback_permuted": pool_pixels(maps["pullback_permuted"]),
            "pullback_random_same_norm": pool_pixels(maps["pullback_random_same_norm"]),
            "pullback_uniform_norm": pool_pixels(maps["pullback_uniform_norm"]),
            "g_clip": maps["g_clip"], "g_nv": maps["g_nv"], "dec_weight_abs": maps["dec_weight_abs"],
            "clip_token_norm": maps["clip_token_norm"],
        }
        if "occlusion" in maps:
            pooled["occlusion_abs"] = pool_pixels(maps["occlusion"].abs())
        s: dict[str, float] = {}
        for name, m in pooled.items():
            s[f"low_content_mass/{name}"] = low_content_mass(m, std)
            s[f"spearman(content_std,{name})"] = spearman(std, m)
        for ref in ("enc_gain", "pullback_permuted", "pullback_random_same_norm", "g_clip",
                    "clip_token_norm", "exposure_extreme"):
            m = pooled.get(ref, maps.get(ref))
            s[f"spearman(grad_pixel,{ref})"] = spearman(grad, m)
        s["spearman(g_nv,dec_weight_abs)"] = spearman(maps["g_nv"], maps["dec_weight_abs"])
        s["spearman(g_clip,g_nv)"] = spearman(maps["g_clip"], maps["g_nv"])
        s["g_nv_mean_abs_cos_to_mean_dir"] = float(maps["g_nv_cos_to_mean_dir"].mean())
        s["spearman(exposure_extreme,grad_pixel)"] = spearman(maps["exposure_extreme"], grad)
        return s


def plot(maps: dict[str, torch.Tensor], x: torch.Tensor, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("image", x[0].permute(1, 2, 0).clamp(0, 1)),
        ("|grad| pixel", maps["grad_pixel"]),
        ("content std (16x16)", maps["content_std"]),
        ("exposure extremes", maps["exposure_extreme"]),
        ("CLIP token norm", maps["clip_token_norm"]),
        ("NeuroVAE token norm", maps["nv_token_norm"]),
        ("|dec pre_proj2 weight|", maps["dec_weight_abs"]),
        ("||g_nv|| per token", maps["g_nv"]),
        ("||g_clip|| per token", maps["g_clip"]),
        ("encoder gain (Hutchinson)", maps["enc_gain_pixel"]),
        ("J_enc^T g_clip (real)", maps["pullback_real"]),
        ("J_enc^T g_clip permuted", maps["pullback_permuted"]),
        ("J_enc^T random, same norms", maps["pullback_random_same_norm"]),
        ("J_enc^T uniform norms", maps["pullback_uniform_norm"]),
    ]
    if "occlusion" in maps:
        panels.append(("occlusion (signed)", maps["occlusion"]))
    cols = 5
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, m) in zip(axes.flat, panels):
        m = m.numpy() if torch.is_tensor(m) else m
        if title == "image":
            ax.imshow(m)
        elif "occlusion" in title:
            v = abs(m).max()
            ax.imshow(m, cmap="bwr", vmin=-v, vmax=v)
        else:
            ax.imshow(m, cmap="magma")
        ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(config: Config, run_path: str, n_probes: int, occlusion: bool):
    if not (config.encode_images and config.clip_to_neurovae and config.decode_fmri):
        raise ValueError("Config must enable encode_images, clip_to_neurovae and decode_fmri.")

    paths = get_image_paths(config.image_path)
    dataset = CLIPImageDataset(paths)
    diag = Diagnoser(config, n_probes)

    os.makedirs(run_path, exist_ok=True)
    summary = {}
    for i, p in enumerate(paths):
        name = os.path.splitext(os.path.basename(p))[0]
        x = dataset[i].unsqueeze(0).to(config.device)
        maps = diag.analyse(x, occlusion=occlusion)
        summary[name] = Diagnoser.summarise(maps)
        torch.save(maps, os.path.join(run_path, f"diagnostics_{name}.pt"))
        plot(maps, x.cpu(), os.path.join(run_path, f"diagnostics_{name}.png"))
        print(f"[{name}] target={maps['target_value'].item():.4f}")
        for k, v in summary[name].items():
            print(f"  {k}: {v:.3f}")
        torch.cuda.empty_cache()

    keys = next(iter(summary.values())).keys()
    summary["__mean__"] = {k: float(sum(s[k] for n, s in summary.items() if n != "__mean__")
                                     / len(paths)) for k in keys}
    with open(os.path.join(run_path, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("mean over images:")
    for k, v in summary["__mean__"].items():
        print(f"  {k}: {v:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnose gradient attribution failure modes")
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--n_probes", type=int, default=16, help="Hutchinson probes (encoder gain)")
    parser.add_argument("--occlusion", action="store_true", help="also compute an occlusion map")
    args = parser.parse_args()

    config, run_path = setup_run(args.config_path)
    main(config, run_path, args.n_probes, args.occlusion)
