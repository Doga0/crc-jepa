from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torchvision.models as tv_models


_VIT_WEIGHT_ENUMS = {
    "vit_b_16": "ViT_B_16_Weights",
    "vit_b_32": "ViT_B_32_Weights",
    "vit_l_16": "ViT_L_16_Weights",
    "vit_l_32": "ViT_L_32_Weights",
    "vit_h_14": "ViT_H_14_Weights",
}

_VIT_PATCH_SIZES = {
    "vit_b_16": 16,
    "vit_b_32": 32,
    "vit_l_16": 16,
    "vit_l_32": 32,
    "vit_h_14": 14,
}


def _get_builder(model_name: str):
    if not hasattr(tv_models, model_name):
        available = ", ".join(sorted(_VIT_WEIGHT_ENUMS.keys()))
        raise ValueError(
            f"Unknown torchvision ViT model_name='{model_name}'. "
            f"Available values: {available}"
        )

    return getattr(tv_models, model_name)


def _resolve_weights(model_name: str, pretrained: bool, weights: Optional[str] = "DEFAULT"):
    if not pretrained:
        return None

    enum_name = _VIT_WEIGHT_ENUMS.get(model_name)
    weights_enum = getattr(tv_models, enum_name, None) if enum_name is not None else None

    if weights_enum is None:
        raise ValueError(
            f"Torchvision weights enum for model_name='{model_name}' was not found. "
            "Update torchvision or set pretrained=False."
        )

    if weights is None or str(weights).lower() in {"", "none", "false"}:
        return None

    if str(weights).upper() == "DEFAULT":
        return weights_enum.DEFAULT

    if not hasattr(weights_enum, str(weights)):
        valid = [name for name in dir(weights_enum) if name.isupper()]
        raise ValueError(
            f"Unknown weights='{weights}' for {enum_name}. "
            f"Use 'DEFAULT' or one of: {valid}"
        )

    return getattr(weights_enum, str(weights))


def _build_torchvision_vit(
    model_name: str,
    image_size: int,
    num_classes: int = 1000,
):
    builder = _get_builder(model_name)

    try:
        return builder(
            weights=None,
            image_size=image_size,
            num_classes=num_classes,
        )
    except TypeError:
        # Older torchvision versions may not expose image_size in the public builder.
        # In that case, fall back to the default torchvision image size, usually 224.
        if image_size != 224:
            raise TypeError(
                "This torchvision version does not support the image_size argument "
                "for ViT builders. Use image_size/crop_size=224 or update torchvision."
            )
        return builder(weights=None, num_classes=num_classes)


def _load_supervised_weights(
    model: nn.Module,
    model_name: str,
    image_size: int,
    weights_obj: Any,
) -> None:
    state_dict = weights_obj.get_state_dict(progress=True, check_hash=True)

    # Remove classifier weights because this module is used as a backbone.
    # If image_size differs from ImageNet pretraining size, interpolate pos embeddings.
    if image_size != 224:
        try:
            from torchvision.models.vision_transformer import interpolate_embeddings
        except Exception as exc:  # pragma: no cover - depends on torchvision version
            raise RuntimeError(
                "Pretrained ViT with image_size != 224 requires "
                "torchvision.models.vision_transformer.interpolate_embeddings. "
                "Either use crop_size=224, set pretrained=False, or update torchvision."
            ) from exc

        patch_size = _VIT_PATCH_SIZES[model_name]
        state_dict = interpolate_embeddings(
            image_size=image_size,
            patch_size=patch_size,
            model_state=state_dict,
            interpolation_mode="bicubic",
            reset_heads=True,
        )
    else:
        state_dict = {
            k: v for k, v in state_dict.items()
            if not k.startswith("heads.")
        }

    model.load_state_dict(state_dict, strict=False)


class ViTBackbone(nn.Module):
    """
    Supervised torchvision Vision Transformer backbone.

    This class removes the ImageNet classifier head and returns one feature vector
    per image. It is intended to be used with an external linear classification
    head in fine-tuning code.

    Supported model names usually include:
        - vit_b_16
        - vit_b_32
        - vit_l_16
        - vit_l_32
        - vit_h_14, if your torchvision version provides it

    Args:
        model_name: torchvision ViT builder name.
        pretrained: if True, load supervised ImageNet weights.
        weights: torchvision weights enum member name. Use "DEFAULT" by default.
        image_size: input image size expected by the ViT.
    """

    def __init__(
        self,
        model_name: str = "vit_b_16",
        pretrained: bool = True,
        weights: Optional[str] = "DEFAULT",
        image_size: int = 224,
    ) -> None:
        super().__init__()

        self.model_name = model_name
        self.image_size = int(image_size)
        self.pretrained = bool(pretrained)
        self.weights_name = weights

        weights_obj = _resolve_weights(
            model_name=model_name,
            pretrained=pretrained,
            weights=weights,
        )

        self.model = _build_torchvision_vit(
            model_name=model_name,
            image_size=self.image_size,
            num_classes=1000,
        )

        self.feature_dim = int(getattr(self.model, "hidden_dim"))
        self.embed_dim = self.feature_dim

        if weights_obj is not None:
            _load_supervised_weights(
                model=self.model,
                model_name=model_name,
                image_size=self.image_size,
                weights_obj=weights_obj,
            )

        # Convert torchvision ViT classifier into a pure feature extractor.
        self.model.heads = nn.Identity()

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)


def build_vit_backbone(cfg: Dict[str, Any]) -> ViTBackbone:
    """
    Build a supervised ViT backbone from the project config.

    Preferred config:
        meta:
          method: vit
          model_name: vit_b_16
        vit:
          pretrained: true
          weights: DEFAULT
          image_size: 224

    If vit.image_size is omitted, data.crop_size is used.
    """

    vit_cfg = cfg.get("vit", {})
    data_cfg = cfg.get("data", {})
    ft_cfg = cfg.get("finetune", {})
    meta_cfg = cfg.get("meta", {})

    model_name = vit_cfg.get(
        "model_name",
        meta_cfg.get("model_name", "vit_b_16"),
    )

    image_size = int(vit_cfg.get("image_size", data_cfg.get("crop_size", 224)))

    pretrained = bool(
        vit_cfg.get(
            "pretrained",
            ft_cfg.get("pretrained", True),
        )
    )

    weights = vit_cfg.get("weights", "DEFAULT")

    return ViTBackbone(
        model_name=model_name,
        pretrained=pretrained,
        weights=weights,
        image_size=image_size,
    )
