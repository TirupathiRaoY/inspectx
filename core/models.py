"""Few-shot memory-bank models (PatchCore, PaDiM, AnomalyDINO) and unified persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

from core.dino_bank import AnomalyDINOBank, _gaussian_smooth_map, greedy_coreset_subsample
from core.utils import fit_calibration, get_device, preprocess_image_tensor


class WideResNetFeatureExtractor(torch.nn.Module):
    """Frozen WideResNet-50-2 multi-layer intermediate feature extractor."""

    def __init__(
        self,
        layers: tuple[str, ...] = ("layer2", "layer3"),
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.layers = tuple(layers)
        self.device = device or get_device()
        backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.DEFAULT).eval()
        for p in backbone.parameters():
            p.requires_grad_(False)
        self.backbone = backbone
        self._outputs: dict[str, torch.Tensor] = {}

        for name in self.layers:
            module = getattr(self.backbone, name)
            module.register_forward_hook(self._make_hook(name))

        self.to(self.device)

    def _make_hook(self, layer_name: str):
        def _hook(_module, _inp, out):
            self._outputs[layer_name] = out

        return _hook

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self._outputs.clear()
        _ = self.backbone(x.to(self.device))
        return {name: self._outputs[name] for name in self.layers}


class PatchCoreBank:
    """PatchCore memory bank with WideResNet50 (layer2+layer3), local pooling, and 10% coreset."""

    model_name = "PatchCore"

    def __init__(
        self,
        image_size: int = 256,
        coreset_ratio: float = 0.1,
        num_neighbors: int = 9,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        self.image_size = int(image_size)
        self.coreset_ratio = float(coreset_ratio)
        self.num_neighbors = max(1, int(num_neighbors))
        self.seed = int(seed)
        self.device = device or get_device()

        self._extractor: WideResNetFeatureExtractor | None = None
        self.pooler = torch.nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.memory_bank: torch.Tensor = torch.empty(0)
        self.calibration: dict[str, Any] | None = None

    @property
    def extractor(self) -> WideResNetFeatureExtractor:
        if self._extractor is None:
            self._extractor = WideResNetFeatureExtractor(("layer2", "layer3"), device=self.device)
        return self._extractor

    @torch.inference_mode()
    def _extract_patch_embeddings(self, image_rgb: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
        tensor = preprocess_image_tensor(image_rgb, self.image_size)
        feats = self.extractor(tensor)
        f2 = self.pooler(feats["layer2"])
        f3 = self.pooler(feats["layer3"])
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        concat = torch.cat([f2, f3_up], dim=1)  # (1, C, gh, gw)
        gh, gw = concat.shape[-2:]
        patches = concat.permute(0, 2, 3, 1).reshape(-1, concat.shape[1])
        return patches.detach().cpu(), (gh, gw)

    def _score_against_bank(
        self,
        patches: torch.Tensor,
        grid_size: tuple[int, int],
        bank: torch.Tensor,
        out_hw: tuple[int, int],
    ) -> tuple[float, np.ndarray]:
        if bank.numel() == 0:
            raise RuntimeError("PatchCoreBank memory bank is empty. Call fit() first.")

        q = patches.to(self.device)
        bank_dev = bank.to(self.device)
        k = min(self.num_neighbors, bank_dev.shape[0])

        chunk_size = 2048
        dists_parts: list[torch.Tensor] = []
        for start in range(0, q.shape[0], chunk_size):
            q_chunk = q[start : start + chunk_size]
            d = torch.cdist(q_chunk, bank_dev, p=2.0)
            topk, _ = torch.topk(d, k=k, dim=1, largest=False)
            if k > 1:
                # Re-weight nearest neighbor distance by softmax over top-k distances (PatchCore paper).
                weights = torch.softmax(topk, dim=1)
                # Standard PatchCore uses s* = (1 - softmax_max) * d_min; mean top-k is smooth & stable for small k.
                s_min = topk[:, 0]
                s_weight = 1.0 - torch.max(weights, dim=1).values
                dists_parts.append(s_min * (1.0 + s_weight))
            else:
                dists_parts.append(topk[:, 0])

        patch_dists = torch.cat(dists_parts, dim=0)
        grid_map = patch_dists.view(1, 1, grid_size[0], grid_size[1])
        upsampled = F.interpolate(grid_map, size=out_hw, mode="bilinear", align_corners=False)
        amap = _gaussian_smooth_map(upsampled.squeeze().detach().cpu().numpy(), sigma=4.0)
        return float(np.max(amap)), amap

    def fit(
        self,
        images: list[np.ndarray],
        holdout_images: list[np.ndarray] | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        calibrate: bool = True,
    ) -> "PatchCoreBank":
        if not images:
            raise ValueError("At least 1 normal image is required to fit PatchCore.")

        per_image_patches: list[tuple[torch.Tensor, tuple[int, int]]] = []
        total = len(images)
        for idx, img in enumerate(images):
            if progress_cb:
                progress_cb((idx + 0.2) / (total + 1), f"Extracting PatchCore features ({idx + 1}/{total})")
            per_image_patches.append(self._extract_patch_embeddings(img))

        full_bank = torch.cat([p for p, _ in per_image_patches], dim=0)
        if progress_cb:
            progress_cb(0.84, "Running greedy 10% coreset subsampling...")
        self.memory_bank = greedy_coreset_subsample(
            full_bank.to(self.device), self.coreset_ratio, seed=self.seed
        ).cpu()

        if not calibrate:
            self.calibration = None
            if progress_cb:
                progress_cb(1.0, "PatchCore memory bank ready.")
            return self

        if progress_cb:
            progress_cb(0.92, "Calibrating normal score distribution...")
        cal_scores: list[float] = []
        if holdout_images:
            for img in holdout_images:
                score, _ = self.predict_raw(img)
                cal_scores.append(score)
        elif len(per_image_patches) >= 2:
            probe_indices = np.linspace(0, len(per_image_patches) - 1, min(len(per_image_patches), 8), dtype=int)
            for idx in probe_indices:
                q_patches, grid_size = per_image_patches[int(idx)]
                loo_bank = torch.cat([p for j, (p, _) in enumerate(per_image_patches) if j != int(idx)], dim=0)
                if loo_bank.shape[0] > 10000:
                    loo_bank = greedy_coreset_subsample(
                        loo_bank.to(self.device), 10000 / loo_bank.shape[0], seed=self.seed
                    ).cpu()
                score, _ = self._score_against_bank(
                    q_patches, grid_size, loo_bank, (self.image_size, self.image_size)
                )
                cal_scores.append(score)
        else:
            q_patches, _ = per_image_patches[0]
            q = q_patches.to(self.device)
            d = torch.cdist(q, self.memory_bank.to(self.device), p=2.0)
            k = min(2, self.memory_bank.shape[0])
            vals, _ = torch.topk(d, k=k, dim=1, largest=False)
            cal_scores = (vals[:, -1] if k > 1 else vals[:, 0]).detach().cpu().numpy().tolist()

        self.calibration = fit_calibration(cal_scores)
        if progress_cb:
            progress_cb(1.0, "PatchCore memory bank ready.")
        return self

    def predict_raw(self, image_rgb: np.ndarray) -> tuple[float, np.ndarray]:
        h, w = image_rgb.shape[:2]
        patches, grid_size = self._extract_patch_embeddings(image_rgb)
        return self._score_against_bank(patches, grid_size, self.memory_bank, (h, w))

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.model_name,
            "config": {
                "image_size": self.image_size,
                "coreset_ratio": self.coreset_ratio,
                "num_neighbors": self.num_neighbors,
                "seed": self.seed,
            },
            "memory_bank": self.memory_bank.half().cpu(),
            "calibration": self.calibration,
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def from_payload(cls, payload: dict[str, Any], device: torch.device | None = None) -> "PatchCoreBank":
        cfg = payload["config"]
        model = cls(
            image_size=cfg["image_size"],
            coreset_ratio=cfg["coreset_ratio"],
            num_neighbors=cfg["num_neighbors"],
            seed=cfg.get("seed", 42),
            device=device,
        )
        model.memory_bank = payload["memory_bank"].float().cpu()
        model.calibration = payload.get("calibration")
        return model


class PaDiMBank:
    """PaDiM with WideResNet50 (layer1+layer2+layer3) and per-position Mahalanobis distance."""

    model_name = "PaDiM"

    def __init__(
        self,
        image_size: int = 256,
        n_features: int = 256,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        self.image_size = int(image_size)
        self.n_features = int(n_features)
        self.seed = int(seed)
        self.device = device or get_device()

        self._extractor: WideResNetFeatureExtractor | None = None
        gen = torch.Generator().manual_seed(self.seed)
        # WideResNet50 layer1(256)+layer2(512)+layer3(1024) = 1792 channels.
        self.idx = torch.randperm(1792, generator=gen)[: min(self.n_features, 1792)]
        self.mean: torch.Tensor = torch.empty(0)      # (P, D)
        self.cov_inv: torch.Tensor = torch.empty(0)   # (P, D, D)
        self.grid_size: tuple[int, int] = (32, 32)
        self.calibration: dict[str, Any] | None = None

    @property
    def extractor(self) -> WideResNetFeatureExtractor:
        if self._extractor is None:
            self._extractor = WideResNetFeatureExtractor(
                ("layer1", "layer2", "layer3"), device=self.device
            )
        return self._extractor

    @torch.inference_mode()
    def _extract_grid_features(self, image_rgb: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
        tensor = preprocess_image_tensor(image_rgb, self.image_size)
        feats = self.extractor(tensor)
        # Align to layer2 grid (H/8 x W/8 = 32x32 at 256px) so per-position covariance fits safely in RAM.
        target_hw = feats["layer2"].shape[-2:]
        f1 = F.interpolate(feats["layer1"], size=target_hw, mode="bilinear", align_corners=False)
        f2 = feats["layer2"]
        f3 = F.interpolate(feats["layer3"], size=target_hw, mode="bilinear", align_corners=False)
        concat = torch.cat([f1, f2, f3], dim=1)
        selected = concat[:, self.idx.to(concat.device), :, :]
        gh, gw = selected.shape[-2:]
        flat = selected.squeeze(0).permute(1, 2, 0).reshape(gh * gw, -1)  # (P, D)
        return flat.detach().cpu(), (gh, gw)

    def _fit_gaussians(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute regularized per-position mean (P, D) and inverse covariance (P, D, D)."""
        # embeddings shape: (N, P, D)
        n, p, d = embeddings.shape
        mean = embeddings.mean(dim=0)  # (P, D)
        reg = 0.01 * torch.eye(d, dtype=torch.float32).unsqueeze(0)
        if n <= 1:
            # With k=1, empirical covariance is zero; fall back to isotropic shrinkage covariance.
            cov = reg.expand(p, d, d).contiguous()
        else:
            centered = embeddings - mean.unsqueeze(0)  # (N, P, D)
            # (P, D, N) @ (P, N, D) -> (P, D, D)
            c_perm = centered.permute(1, 2, 0)
            cov = torch.bmm(c_perm, c_perm.transpose(1, 2)) / float(n - 1)
            cov = cov + reg
        cov_inv = torch.linalg.inv(cov)
        return mean, cov_inv

    def _mahalanobis_map(
        self,
        feat: torch.Tensor,
        mean: torch.Tensor,
        cov_inv: torch.Tensor,
        grid_size: tuple[int, int],
        out_hw: tuple[int, int],
    ) -> tuple[float, np.ndarray]:
        delta = (feat - mean).unsqueeze(1)  # (P, 1, D)
        dist_sq = torch.bmm(torch.bmm(delta, cov_inv), delta.transpose(1, 2)).squeeze()
        dists = torch.sqrt(torch.clamp(dist_sq, min=0.0))
        grid_map = dists.view(1, 1, grid_size[0], grid_size[1])
        upsampled = F.interpolate(grid_map, size=out_hw, mode="bilinear", align_corners=False)
        amap = _gaussian_smooth_map(upsampled.squeeze().detach().cpu().numpy(), sigma=4.0)
        return float(np.max(amap)), amap

    def fit(
        self,
        images: list[np.ndarray],
        holdout_images: list[np.ndarray] | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        calibrate: bool = True,
    ) -> "PaDiMBank":
        if not images:
            raise ValueError("At least 1 normal image is required to fit PaDiM.")

        per_img: list[torch.Tensor] = []
        total = len(images)
        for idx, img in enumerate(images):
            if progress_cb:
                progress_cb((idx + 0.2) / (total + 1), f"Extracting PaDiM features ({idx + 1}/{total})")
            flat, grid_size = self._extract_grid_features(img)
            self.grid_size = grid_size
            per_img.append(flat)

        embeddings = torch.stack(per_img, dim=0).float()  # (N, P, D)
        if progress_cb:
            progress_cb(0.84, "Fitting per-position multivariate Gaussians...")
        self.mean, self.cov_inv = self._fit_gaussians(embeddings)

        if not calibrate:
            self.calibration = None
            if progress_cb:
                progress_cb(1.0, "PaDiM Gaussian bank ready.")
            return self

        if progress_cb:
            progress_cb(0.92, "Calibrating normal score distribution...")
        cal_scores: list[float] = []
        if holdout_images:
            for img in holdout_images:
                score, _ = self.predict_raw(img)
                cal_scores.append(score)
        elif len(per_img) >= 3:
            # Cap LOO matrix inversions to at most 5 probes so fitting 20-50 shots stays fast.
            probe_indices = np.linspace(0, len(per_img) - 1, min(len(per_img), 5), dtype=int)
            for idx in probe_indices:
                idx_i = int(idx)
                loo_emb = torch.cat([embeddings[:idx_i], embeddings[idx_i + 1 :]], dim=0)
                m_loo, inv_loo = self._fit_gaussians(loo_emb)
                score, _ = self._mahalanobis_map(
                    embeddings[idx_i], m_loo, inv_loo, self.grid_size, (self.image_size, self.image_size)
                )
                cal_scores.append(score)
        else:
            # For k=1..2, score training embeddings directly or use patch distribution.
            score, amap = self._mahalanobis_map(
                embeddings[0], self.mean, self.cov_inv, self.grid_size, (self.image_size, self.image_size)
            )
            cal_scores = amap.ravel()[::16].tolist() if len(per_img) == 1 else [
                self._mahalanobis_map(
                    embeddings[i], self.mean, self.cov_inv, self.grid_size, (self.image_size, self.image_size)
                )[0]
                for i in range(len(per_img))
            ]

        self.calibration = fit_calibration(cal_scores)
        if progress_cb:
            progress_cb(1.0, "PaDiM Gaussian bank ready.")
        return self

    def predict_raw(self, image_rgb: np.ndarray) -> tuple[float, np.ndarray]:
        if self.mean.numel() == 0 or self.cov_inv.numel() == 0:
            raise RuntimeError("PaDiMBank is not fitted yet. Call fit() first.")
        h, w = image_rgb.shape[:2]
        feat, grid_size = self._extract_grid_features(image_rgb)
        return self._mahalanobis_map(feat, self.mean, self.cov_inv, grid_size, (h, w))

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.model_name,
            "config": {
                "image_size": self.image_size,
                "n_features": self.n_features,
                "seed": self.seed,
                "grid_size": list(self.grid_size),
            },
            "idx": self.idx.cpu(),
            "mean": self.mean.half().cpu(),
            "cov_inv": self.cov_inv.half().cpu(),
            "calibration": self.calibration,
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def from_payload(cls, payload: dict[str, Any], device: torch.device | None = None) -> "PaDiMBank":
        cfg = payload["config"]
        model = cls(
            image_size=cfg["image_size"],
            n_features=cfg["n_features"],
            seed=cfg.get("seed", 42),
            device=device,
        )
        model.idx = payload["idx"].long().cpu()
        model.mean = payload["mean"].float().cpu()
        model.cov_inv = payload["cov_inv"].float().cpu()
        model.grid_size = tuple(cfg.get("grid_size", [32, 32]))
        model.calibration = payload.get("calibration")
        return model


def build_fewshot_model(
    model_name: str,
    config: dict[str, Any],
    seed: int = 42,
    device: torch.device | None = None,
    masking: bool | None = None,
    rotation_augmentation: bool | None = None,
):
    """Factory returning a unified few-shot memory-bank detector."""
    fs_cfg = config.get("fewshot", {})
    image_size = int(config.get("image_size", 256))
    key = model_name.strip().lower()
    if key == "patchcore":
        return PatchCoreBank(
            image_size=image_size,
            coreset_ratio=float(fs_cfg.get("coreset_ratio", 0.1)),
            num_neighbors=int(fs_cfg.get("patchcore_neighbors", 9)),
            seed=seed,
            device=device,
        )
    if key == "padim":
        return PaDiMBank(
            image_size=image_size,
            n_features=int(fs_cfg.get("padim_n_features", 256)),
            seed=seed,
            device=device,
        )
    if key == "anomalydino":
        return AnomalyDINOBank(
            encoder_name=str(fs_cfg.get("dino_encoder", "vit_small_patch14_dinov2")),
            image_size=image_size,
            num_neighbors=int(fs_cfg.get("dino_neighbors", 1)),
            masking=bool(fs_cfg.get("dino_masking", True) if masking is None else masking),
            rotation_augmentation=bool(
                fs_cfg.get("dino_rotation_augmentation", True)
                if rotation_augmentation is None
                else rotation_augmentation
            ),
            coreset_ratio=float(fs_cfg.get("dino_coreset_ratio", 1.0)),
            seed=seed,
            device=device,
        )
    raise ValueError(f"Unknown few-shot model '{model_name}'. Expected PatchCore, PaDiM, or AnomalyDINO.")


def load_saved_fewshot_model(path: str | Path, device: torch.device | None = None):
    """Load a serialized PatchCoreBank, PaDiMBank, or AnomalyDINOBank bundle."""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model file not found: {model_path}")
    payload = torch.load(model_path, map_location="cpu", weights_only=False)
    name = str(payload.get("model_name", "")).lower()
    if name == "patchcore":
        model = PatchCoreBank.from_payload(payload, device=device)
    elif name == "padim":
        model = PaDiMBank.from_payload(payload, device=device)
    elif name == "anomalydino":
        model = AnomalyDINOBank.from_payload(payload, device=device)
    else:
        raise ValueError(f"Unsupported saved model type '{payload.get('model_name')}' in {model_path}")
    return model, payload.get("metadata", {})
