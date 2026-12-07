"""AnomalyDINO-style DINOv2 patch memory bank with foreground masking and rotation augmentation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from core.utils import IMAGENET_MEAN, IMAGENET_STD, fit_calibration, get_device

DINO_DEPTHS = {"small": 12, "base": 12, "large": 24, "huge": 32, "giant": 40}


def _gaussian_smooth_map(amap: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """Apply spatial Gaussian smoothing to an anomaly map."""
    ksize = int(2 * round(3.0 * sigma) + 1)
    return cv2.GaussianBlur(amap.astype(np.float32), (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def greedy_coreset_subsample(embeddings: torch.Tensor, ratio: float, seed: int = 42) -> torch.Tensor:
    """Select a representative coreset using greedy k-center farthest-point sampling."""
    n = embeddings.shape[0]
    if ratio >= 1.0 or n <= 1:
        return embeddings
    target_n = max(1, min(n, int(math.ceil(n * ratio))))
    if target_n == n:
        return embeddings

    device = embeddings.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    start_idx = int(torch.randint(0, n, (1,), generator=gen).item())

    # Project with a random Johnson-Lindenstrauss matrix when D is high for speed.
    feat = embeddings.float()
    if feat.shape[1] > 128:
        proj = torch.randn(feat.shape[1], 128, generator=gen, dtype=torch.float32).to(device) / math.sqrt(128.0)
        proj_feat = feat @ proj
    else:
        proj_feat = feat

    selected: list[int] = [start_idx]
    min_dists = torch.cdist(proj_feat, proj_feat[start_idx : start_idx + 1]).squeeze(1)

    for _ in range(1, target_n):
        next_idx = int(torch.argmax(min_dists).item())
        selected.append(next_idx)
        dists = torch.cdist(proj_feat, proj_feat[next_idx : next_idx + 1]).squeeze(1)
        min_dists = torch.minimum(min_dists, dists)

    return embeddings[selected]


class DINOv2FeatureExtractor(torch.nn.Module):
    """Frozen DINOv2 patch feature extractor using timm (with torch.hub fallback)."""

    def __init__(self, encoder_name: str = "vit_small_patch14_dinov2", device: torch.device | None = None):
        super().__init__()
        self.encoder_name = encoder_name
        self.device = device or get_device()
        self.use_torch_hub = False
        self.patch_size = 14
        self.num_prefix_tokens = 1

        try:
            self.backbone = timm.create_model(
                encoder_name,
                pretrained=True,
                num_classes=0,
                dynamic_img_size=True,
            ).eval()
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            if hasattr(self.backbone, "patch_embed") and hasattr(self.backbone.patch_embed, "patch_size"):
                ps = self.backbone.patch_embed.patch_size
                self.patch_size = int(ps[0] if isinstance(ps, (tuple, list)) else ps)
            self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 1))
        except Exception:
            hub_name_map = {
                "vit_small_patch14_dinov2": "dinov2_vits14",
                "vit_base_patch14_dinov2": "dinov2_vitb14",
                "vit_large_patch14_dinov2": "dinov2_vitl14",
                "vit_small_patch14_reg4_dinov2": "dinov2_vits14_reg",
                "vit_base_patch14_reg4_dinov2": "dinov2_vitb14_reg",
            }
            hub_name = hub_name_map.get(encoder_name, "dinov2_vits14")
            self.backbone = torch.hub.load("facebookresearch/dinov2", hub_name).eval()
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.use_torch_hub = True
            self.patch_size = 14
            self.num_prefix_tokens = 5 if "reg" in hub_name else 1

        self.to(self.device)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Return spatial patch tokens of shape (B, N, D) and patch grid (gh, gw)."""
        _, _, h, w = x.shape
        gh, gw = h // self.patch_size, w // self.patch_size
        x = x.to(self.device)
        if self.use_torch_hub:
            out = self.backbone.forward_features(x)
            tokens = out["x_norm_patchtokens"]
            return tokens, (gh, gw)

        tokens = self.backbone.forward_features(x)
        if tokens.ndim == 3:
            patch_tokens = tokens[:, self.num_prefix_tokens :, :]
        else:
            patch_tokens = tokens.flatten(2).transpose(1, 2)
        return patch_tokens, (gh, gw)


class AnomalyDINOBank:
    """Proposed research enhancement: DINOv2 patch memory bank with masking & rotation augmentation."""

    model_name = "AnomalyDINO"

    def __init__(
        self,
        encoder_name: str = "vit_small_patch14_dinov2",
        image_size: int = 256,
        num_neighbors: int = 1,
        masking: bool = True,
        rotation_augmentation: bool = True,
        coreset_ratio: float = 1.0,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        self.encoder_name = encoder_name
        # Snap input size to a multiple of DINOv2's patch_size (14) so patch grid aligns cleanly.
        self.patch_size = 14
        self.image_size = max(14, (int(image_size) // self.patch_size) * self.patch_size)
        self.num_neighbors = max(1, int(num_neighbors))
        self.masking = bool(masking)
        self.rotation_augmentation = bool(rotation_augmentation)
        self.coreset_ratio = float(coreset_ratio)
        self.seed = int(seed)
        self.device = device or get_device()

        self._extractor: DINOv2FeatureExtractor | None = None
        self.memory_bank: torch.Tensor = torch.empty(0)
        self.calibration: dict[str, Any] | None = None

    @property
    def extractor(self) -> DINOv2FeatureExtractor:
        if self._extractor is None:
            self._extractor = DINOv2FeatureExtractor(self.encoder_name, device=self.device)
        return self._extractor

    def _preprocess(self, image_rgb: np.ndarray) -> torch.Tensor:
        resized = cv2.resize(
            image_rgb,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_CUBIC,
        )
        norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).contiguous()

    @staticmethod
    def _compute_foreground_mask(
        patch_features: np.ndarray,
        grid_size: tuple[int, int],
        threshold: float = 10.0,
        border: float = 0.2,
    ) -> np.ndarray:
        """Compute PCA-based foreground mask with fallback for full-frame textures."""
        n, _ = patch_features.shape
        if n < 4:
            return np.ones(n, dtype=bool)
        pca = PCA(n_components=1, svd_solver="randomized", random_state=42)
        first_pc = pca.fit_transform(patch_features.astype(np.float32)).ravel()
        mask = first_pc > threshold

        gh, gw = grid_size
        mask_2d = mask.reshape(gh, gw)
        y0, y1 = int(gh * border), max(int(gh * (1.0 - border)), int(gh * border) + 1)
        x0, x1 = int(gw * border), max(int(gw * (1.0 - border)), int(gw * border) + 1)
        center = mask_2d[y0:y1, x0:x1]
        if center.size > 0 and center.sum() <= center.size * 0.35:
            mask_2d = ((-first_pc) > threshold).reshape(gh, gw)

        kernel = np.ones((3, 3), dtype=np.uint8)
        mask_2d = cv2.dilate(mask_2d.astype(np.uint8), kernel).astype(bool)
        mask_2d = cv2.morphologyEx(mask_2d.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        flat = mask_2d.flatten()
        # Uniform texture categories (carpet, wood, tile) have no clear background; keep all patches.
        if flat.sum() < max(4, int(0.08 * n)):
            return np.ones(n, dtype=bool)
        return flat

    def _extract_image_patches(self, image_rgb: np.ndarray) -> tuple[torch.Tensor, np.ndarray, tuple[int, int]]:
        tensor = self._preprocess(image_rgb)
        tokens, grid_size = self.extractor(tensor)
        raw_feats = tokens[0]  # (N, D)
        if self.masking:
            fg_mask = self._compute_foreground_mask(raw_feats.detach().cpu().numpy(), grid_size)
        else:
            fg_mask = np.ones(raw_feats.shape[0], dtype=bool)
        norm_feats = F.normalize(raw_feats, p=2, dim=1)
        return norm_feats.detach().cpu(), fg_mask, grid_size

    def _score_against_bank(
        self,
        query_feats: torch.Tensor,
        fg_mask: np.ndarray,
        grid_size: tuple[int, int],
        bank: torch.Tensor,
        out_hw: tuple[int, int],
    ) -> tuple[float, np.ndarray]:
        if bank.numel() == 0:
            raise RuntimeError("AnomalyDINOBank memory bank is empty. Call fit() first.")

        device = self.device
        bank_dev = bank.to(device)
        q_idx = np.flatnonzero(fg_mask)
        if q_idx.size == 0:
            q_idx = np.arange(query_feats.shape[0])

        q = query_feats[q_idx].to(device)
        # Chunked cosine distance computation keeps peak memory small on large banks.
        chunk_size = 4096
        k = min(self.num_neighbors, bank_dev.shape[0])
        min_dists_parts: list[torch.Tensor] = []
        for start in range(0, q.shape[0], chunk_size):
            q_chunk = q[start : start + chunk_size]
            sim = q_chunk @ bank_dev.T
            dist = (1.0 - sim).clamp_(min=0.0, max=2.0)
            topk, _ = torch.topk(dist, k=k, dim=1, largest=False)
            min_dists_parts.append(topk.mean(dim=1) if k > 1 else topk.squeeze(1))
        min_dists = torch.cat(min_dists_parts, dim=0)

        full_dists = torch.zeros(grid_size[0] * grid_size[1], device=device, dtype=min_dists.dtype)
        full_dists[torch.from_numpy(q_idx).to(device)] = min_dists
        grid_map = full_dists.view(1, 1, grid_size[0], grid_size[1])
        upsampled = F.interpolate(grid_map, size=out_hw, mode="bilinear", align_corners=False)
        amap = _gaussian_smooth_map(upsampled.squeeze().detach().cpu().numpy(), sigma=4.0)
        score = float(np.max(amap))
        return score, amap

    def fit(
        self,
        images: list[np.ndarray],
        holdout_images: list[np.ndarray] | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        calibrate: bool = True,
    ) -> "AnomalyDINOBank":
        """Enroll normal images (with optional 90-degree rotations) into the DINOv2 memory bank."""
        if not images:
            raise ValueError("At least 1 normal image is required to fit AnomalyDINO.")

        per_image_banks: list[torch.Tensor] = []
        per_image_base: list[tuple[torch.Tensor, np.ndarray, tuple[int, int]]] = []

        total = len(images)
        for idx, img in enumerate(images):
            if progress_cb:
                progress_cb((idx + 0.2) / (total + 1), f"Extracting DINOv2 features ({idx + 1}/{total})")

            base_feats, base_mask, grid_size = self._extract_image_patches(img)
            per_image_base.append((base_feats, base_mask, grid_size))
            img_patches = [base_feats[base_mask]]

            if self.rotation_augmentation:
                for rot_k in (1, 2, 3):
                    rot_img = np.ascontiguousarray(np.rot90(img, k=rot_k))
                    r_feats, r_mask, _ = self._extract_image_patches(rot_img)
                    img_patches.append(r_feats[r_mask])

            per_image_banks.append(torch.cat(img_patches, dim=0))

        full_bank = torch.cat(per_image_banks, dim=0)
        if self.coreset_ratio < 1.0:
            if progress_cb:
                progress_cb(0.85, "Running coreset subsampling on DINOv2 bank...")
            self.memory_bank = greedy_coreset_subsample(
                full_bank.to(self.device), self.coreset_ratio, seed=self.seed
            ).cpu()
        else:
            self.memory_bank = full_bank.cpu()

        if not calibrate:
            self.calibration = None
            if progress_cb:
                progress_cb(1.0, "AnomalyDINO memory bank ready.")
            return self

        # Calibrate normal score distribution for unified threshold normalization.
        if progress_cb:
            progress_cb(0.92, "Calibrating normal score distribution...")
        cal_scores: list[float] = []
        if holdout_images:
            for img in holdout_images:
                score, _ = self.predict_raw(img)
                cal_scores.append(score)
        elif len(per_image_base) >= 2:
            # Cap LOO calibration probes to 8 samples for fast fitting at large k.
            probe_indices = np.linspace(0, len(per_image_base) - 1, min(len(per_image_base), 8), dtype=int)
            for idx in probe_indices:
                q_feats, q_mask, grid_size = per_image_base[int(idx)]
                loo_bank = torch.cat([b for j, b in enumerate(per_image_banks) if j != int(idx)], dim=0)
                if loo_bank.shape[0] > 12000:
                    loo_bank = greedy_coreset_subsample(loo_bank.to(self.device), 12000 / loo_bank.shape[0], seed=self.seed).cpu()
                score, _ = self._score_against_bank(
                    q_feats, q_mask, grid_size, loo_bank, (self.image_size, self.image_size)
                )
                cal_scores.append(score)
        else:
            # Single-shot fallback: score patches against bank using 2nd-nearest neighbor (excluding self).
            q_feats, q_mask, grid_size = per_image_base[0]
            q_idx = np.flatnonzero(q_mask)
            q = q_feats[q_idx].to(self.device)
            bank_dev = self.memory_bank.to(self.device)
            sim = q @ bank_dev.T
            dist = (1.0 - sim).clamp_(min=0.0, max=2.0)
            k = min(2, bank_dev.shape[0])
            vals, _ = torch.topk(dist, k=k, dim=1, largest=False)
            patch_scores = vals[:, -1] if k > 1 else vals[:, 0]
            cal_scores = patch_scores.detach().cpu().numpy().tolist()

        self.calibration = fit_calibration(cal_scores)
        if progress_cb:
            progress_cb(1.0, "AnomalyDINO memory bank ready.")
        return self

    def predict_raw(self, image_rgb: np.ndarray) -> tuple[float, np.ndarray]:
        """Return uncalibrated image score (max of anomaly map) and 2D anomaly map."""
        h, w = image_rgb.shape[:2]
        feats, fg_mask, grid_size = self._extract_image_patches(image_rgb)
        return self._score_against_bank(feats, fg_mask, grid_size, self.memory_bank, (h, w))

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.model_name,
            "config": {
                "encoder_name": self.encoder_name,
                "image_size": self.image_size,
                "num_neighbors": self.num_neighbors,
                "masking": self.masking,
                "rotation_augmentation": self.rotation_augmentation,
                "coreset_ratio": self.coreset_ratio,
                "seed": self.seed,
            },
            "memory_bank": self.memory_bank.half().cpu(),
            "calibration": self.calibration,
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def from_payload(cls, payload: dict[str, Any], device: torch.device | None = None) -> "AnomalyDINOBank":
        cfg = payload["config"]
        model = cls(
            encoder_name=cfg["encoder_name"],
            image_size=cfg["image_size"],
            num_neighbors=cfg["num_neighbors"],
            masking=cfg["masking"],
            rotation_augmentation=cfg["rotation_augmentation"],
            coreset_ratio=cfg["coreset_ratio"],
            seed=cfg.get("seed", 42),
            device=device,
        )
        model.memory_bank = payload["memory_bank"].float().cpu()
        model.calibration = payload.get("calibration")
        return model
