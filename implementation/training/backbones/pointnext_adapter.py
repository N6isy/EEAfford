"""PointNeXt adapter for Multi-EE training.

The adapter uses the external OpenPoints implementation for the PointNeXt
encoder and decoder, but intentionally does not use its segmentation head.
It exposes the same interface as other local backbones:

    features = backbone(points)  # [B, N, D]
"""

from __future__ import annotations

import copy
import sys
import types
from pathlib import Path
from typing import Any

import torch
from torch import nn


DEFAULT_POINTNEXT_ROOT = "./external/PointNeXt"
DEFAULT_POINTNEXT_CFG = "cfgs/shapenetpart/pointnext-s.yaml"


class AttrDict(dict):
    """dict subclass with attribute access for OpenPoints configs."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _to_attr_dict(value: Any) -> Any:
    if isinstance(value, dict):
        return AttrDict({key: _to_attr_dict(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_to_attr_dict(item) for item in value]
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PointNeXt config loading requires PyYAML.") from exc
    with path.open("r", encoding="utf-8-sig") as file:
        payload = yaml.safe_load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"PointNeXt config must be a YAML mapping: {path}")
    return payload


def _import_openpoints(pointnext_root: Path):
    root = pointnext_root.resolve()
    if not (root / "openpoints").is_dir():
        raise FileNotFoundError(f"openpoints directory not found under {root}")
    root_text = root.as_posix()
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    try:
        import openpoints  # noqa: F401
        # Avoid executing openpoints.models.__init__, which imports many models
        # unrelated to this adapter. The PointNeXt module itself still comes
        # from the external OpenPoints package.
        for package_name, relative in (
            ("openpoints.models", "openpoints/models"),
            ("openpoints.models.backbone", "openpoints/models/backbone"),
        ):
            if package_name not in sys.modules:
                module = types.ModuleType(package_name)
                module.__path__ = [(root / relative).as_posix()]
                module.__file__ = (root / relative / "__init__.py").as_posix()
                sys.modules[package_name] = module
        from openpoints.models.backbone.pointnext import PointNextDecoder, PointNextEncoder
    except Exception as exc:
        raise RuntimeError(
            "Failed to import OpenPoints PointNeXt modules. "
            "Confirm the external repo and its Python/CUDA dependencies are installed. "
            f"pointnext_root={root}; original_error={type(exc).__name__}: {exc}"
        ) from exc
    return PointNextEncoder, PointNextDecoder


class PointNeXtBackbone(nn.Module):
    """OpenPoints PointNeXt encoder/decoder returning per-point features."""

    def __init__(
        self,
        *,
        pointnext_root: str | Path = DEFAULT_POINTNEXT_ROOT,
        pointnext_cfg: str | Path = DEFAULT_POINTNEXT_CFG,
        input_channels: int = 3,
        width: int | None = None,
        use_decoder: bool = True,
        decoder_stages: int = 4,
        decoder_layers: int = 2,
    ) -> None:
        super().__init__()
        self.pointnext_root = Path(pointnext_root).resolve()
        cfg_path = Path(pointnext_cfg)
        if not cfg_path.is_absolute():
            cfg_path = self.pointnext_root / cfg_path
        self.pointnext_cfg = cfg_path.resolve()
        self.input_channels = int(input_channels)
        self.use_decoder = bool(use_decoder)
        if self.input_channels < 3:
            raise ValueError("PointNeXt requires at least xyz channels.")
        if not self.pointnext_cfg.exists():
            raise FileNotFoundError(f"PointNeXt config not found: {self.pointnext_cfg}")

        PointNextEncoder, PointNextDecoder = _import_openpoints(self.pointnext_root)
        raw_cfg = _load_yaml(self.pointnext_cfg)
        model_cfg = raw_cfg.get("model", raw_cfg)
        if not isinstance(model_cfg, dict):
            raise ValueError(f"Bad PointNeXt model config in {self.pointnext_cfg}")
        encoder_args = copy.deepcopy(model_cfg.get("encoder_args", {}))
        if not encoder_args:
            raise ValueError(f"PointNeXt config is missing model.encoder_args: {self.pointnext_cfg}")
        encoder_args["in_channels"] = self.input_channels
        if width is not None:
            encoder_args["width"] = int(width)
        encoder_args.pop("NAME", None)
        self.encoder = PointNextEncoder(**_to_attr_dict(encoder_args))

        if self.use_decoder:
            decoder_args = copy.deepcopy(model_cfg.get("decoder_args", {}))
            decoder_args["NAME"] = "PointNextDecoder"
            decoder_args["encoder_channel_list"] = self.encoder.channel_list
            decoder_args["decoder_stages"] = int(decoder_stages)
            decoder_args["decoder_layers"] = int(decoder_layers)
            decoder_args.pop("cls_map", None)
            decoder_args.pop("num_classes", None)
            decoder_args.pop("cls2partembed", None)
            decoder_args.pop("NAME", None)
            self.decoder = PointNextDecoder(**_to_attr_dict(decoder_args))
            self.out_channels = int(self.decoder.out_channels)
        else:
            raise ValueError("PointNeXtBackbone currently requires use_decoder=True to preserve [B,N,D].")

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        if points.ndim != 3:
            raise ValueError(f"points must have shape [B,N,C], got {tuple(points.shape)}.")
        if points.shape[-1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, got {points.shape[-1]}."
            )
        xyz = points[:, :, :3].contiguous()
        features = points.transpose(1, 2).contiguous()
        point_sets, feature_sets = self.encoder.forward_seg_feat(xyz, features)
        decoded = self.decoder(point_sets, feature_sets)
        if decoded.ndim != 3:
            raise ValueError(f"PointNeXt decoder returned bad feature shape {tuple(decoded.shape)}.")
        decoded = decoded.transpose(1, 2).contiguous()
        if decoded.shape[1] != points.shape[1]:
            raise ValueError(
                "PointNeXt decoder did not restore the original point count: "
                f"input N={points.shape[1]}, output N={decoded.shape[1]}."
            )
        return decoded
