"""ACT + Temporal Context Regularization (training only).

Follows github.com/swsvv/temporal-context-wm @ 7774ef3 (contextemb.py, context_projectors.py):
masked center of a +-k window, 20% random masking, 2-layer transformer, stop-gradient target,
L2-normalized loss, hinge between consecutive context predictions.
Differences from that code: see so101/wp12-act-improvement.md ("ACT로 옮길 때 바뀌는 것").
"""

import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.act.modeling_act import ACTPolicy

from .configuration_act_tc import ACTTCConfig


class FrameProjector(nn.Module):
    """One vector per frame from the layer4 maps of all cameras. Keeps the spatial layout (no pooling)."""

    def __init__(self, in_channels: int, map_hw: tuple[int, int], num_cameras: int, embed_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        h, w = (math.ceil(s / 2) for s in map_hw)
        self.out = nn.Linear(num_cameras * 64 * h * w, embed_dim)

    def forward(self, maps: list[Tensor]) -> Tensor:
        return self.out(torch.cat([self.conv(m).flatten(1) for m in maps], dim=-1))


class ContextTransformer(nn.Module):
    def __init__(self, embed_dim: int, window: int, mask_ratio: float, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.center = window // 2
        self.mask_token = nn.Parameter(torch.randn(embed_dim))
        pos = torch.arange(window).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe = torch.zeros(window, embed_dim)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.in_norm = nn.LayerNorm(embed_dim)
        layer = nn.TransformerEncoderLayer(embed_dim, nhead, 4 * embed_dim, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.head = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        """x: (N, window, D) -> prediction of the center (N, D). The center itself is never visible."""
        mask = torch.rand(x.shape[:2], device=x.device) < self.mask_ratio
        mask[:, self.center] = True
        x = torch.where(mask.unsqueeze(-1), self.mask_token, self.in_norm(x))
        return self.head(self.transformer(x + self.pe)[:, self.center])


class ACTTCPolicy(ACTPolicy):
    config_class = ACTTCConfig
    name = "act_tc"

    def __init__(self, config: ACTTCConfig, **kwargs):
        super().__init__(config, **kwargs)
        self.camera_keys = list(config.image_features)
        shapes = {tuple(f.shape) for f in config.image_features.values()}
        if len(shapes) != 1:
            raise ValueError(f"All cameras must have the same shape, got {shapes}")
        _, h, w = shapes.pop()
        map_hw = (math.ceil(h / 32), math.ceil(w / 32))
        self.tc_projector = FrameProjector(
            self.model.encoder_img_feat_input_proj.in_channels,
            map_hw,
            len(self.camera_keys),
            config.tc_embed_dim,
        )
        self.tc_context = ContextTransformer(config.tc_embed_dim, 2 * config.tc_k + 1, config.tc_mask_ratio)

    def get_optim_params(self):
        aux = [p for n, p in self.named_parameters() if n.startswith("tc_")]
        aux_ids = {id(p) for p in aux}
        groups = super().get_optim_params()
        groups[0]["params"] = [p for p in groups[0]["params"] if id(p) not in aux_ids]
        return [*groups, {"params": aux, "lr": self.config.tc_lr}]

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        clips = {k: batch[k] for k in self.camera_keys}
        if next(iter(clips.values())).ndim == 4:  # single frames: plain ACT loss
            return super().forward(batch)
        batch = dict(batch)
        for k in self.camera_keys:
            batch[k] = clips[k][:, self.config.tc_k]  # delta 0, exactly what ACT sees
        loss, info = super().forward(batch)
        if not self.training:
            return loss, info
        aux, aux_info = self.auxiliary_loss(clips, batch[f"{self.camera_keys[0]}_is_pad"])
        return loss + aux, info | aux_info

    def encode_clips(self, clips: dict[str, Tensor]) -> Tensor:
        b, t = next(iter(clips.values())).shape[:2]
        maps = [self.model.backbone(clips[k].flatten(0, 1))["feature_map"] for k in self.camera_keys]
        return self.tc_projector(maps).view(b, t, -1)

    def auxiliary_terms(self, clips: dict[str, Tensor], is_pad: Tensor) -> dict[str, Tensor]:
        cfg = self.config
        # Prefer clips without padding: near the episode ends the dataset repeats the edge frame.
        pick = is_pad.sum(1).argsort(stable=True)[: cfg.tc_clips]
        valid = ~is_pad[pick]
        z = self.encode_clips({k: v[pick] for k, v in clips.items()})  # (B, T, D)
        terms = {}

        # VICReg variance/covariance over all real frames (collapse prevention).
        zv = z[valid]
        zc = zv - zv.mean(0)
        n, d = zc.shape
        terms["var"] = F.relu(1 - torch.sqrt(zc.var(0) + 1e-4)).mean()
        cov = zc.T @ zc / max(n - 1, 1)
        terms["cov"] = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / d

        # Temporal context.
        win = 2 * cfg.tc_k + 1
        windows = z.unfold(1, win, 1).transpose(2, 3)  # (B, centers, win, D)
        ok = valid.unfold(1, win, 1).all(-1)  # (B, centers)
        c = F.normalize(self.tc_context(windows.flatten(0, 1)).view(*ok.shape, d), dim=-1)
        # Remove the batch mean first: otherwise the part shared by all frames (static background)
        # dominates the cosine and copying a neighbour already gives a near-zero loss.
        zd = z.detach() - zv.detach().mean(0)
        k = cfg.tc_k
        target = F.normalize(zd[:, k : k + cfg.tc_centers], dim=-1)
        cos = 2 - 2 * (c * target).sum(-1)
        terms["tc"] = (cos * ok).sum() / ok.sum().clamp_min(1)
        pair_ok = ok[:, 1:] & ok[:, :-1]
        hinge = F.relu((c[:, 1:] - c[:, :-1]).pow(2).sum(-1) - cfg.tc_hinge_margin)
        terms["hinge"] = (hinge * pair_ok).sum() / pair_ok.sum().clamp_min(1)
        terms["valid_windows"] = ok.float().mean()
        with torch.no_grad():
            terms["z_std"] = zc.std(0).mean()
            # Baseline for "tc": copy the mean of the two neighbours. The target is easy if this is near tc.
            nb = F.normalize(zd[:, k - 1 : k - 1 + cfg.tc_centers] + zd[:, k + 1 : k + 1 + cfg.tc_centers], dim=-1)
            terms["copy"] = ((2 - 2 * (nb * target).sum(-1)) * ok).sum() / ok.sum().clamp_min(1)
        return terms

    def auxiliary_loss(self, clips: dict[str, Tensor], is_pad: Tensor) -> tuple[Tensor, dict]:
        cfg = self.config
        t = self.auxiliary_terms(clips, is_pad)
        loss = cfg.lambda_var * t["var"] + cfg.lambda_cov * t["cov"]
        if cfg.lambda_tc > 0:
            loss = loss + cfg.lambda_tc * (t["tc"] + cfg.tc_hinge_coeff * t["hinge"])
        # aux_total is the weighted sum that is added to the ACT loss; the other aux_* are unweighted.
        return loss, {"aux_total": loss.item()} | {f"aux_{k}": v.item() for k, v in t.items()}
