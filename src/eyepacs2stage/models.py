from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

TIMM_MODELS = {
    'convnextv2_base': 'convnextv2_base.fcmae_ft_in22k_in1k_384',
    'deit3_base_384': 'deit3_base_patch16_384.fb_in22k_ft_in1k',
    'swinv2_base_384': 'swinv2_base_window12to24_192to384.ms_in22k_ft_in1k',
    'maxvit_tiny_384': 'maxvit_tiny_tf_384.in1k',
}
VIL_REPO = 'NX-AI/vision-lstm:381ba95'


def _adapt_positional(value: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Official ViL2 position embedding uses NHWC [1,H,W,C].
    if value.ndim == 4 and target.ndim == 4 and value.shape[0] == target.shape[0] and value.shape[3] == target.shape[3]:
        x = value.permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=target.shape[1:3], mode='bicubic', align_corners=False)
        return x.permute(0, 2, 3, 1).to(dtype=target.dtype)
    raise RuntimeError(f'Unsupported positional adaptation: {tuple(value.shape)} -> {tuple(target.shape)}')


def _build_visionlstm2_tiny(pretrained: bool) -> nn.Module:
    kwargs = dict(
        dim=192, depth=12, patch_size=16, input_shape=(3, 384, 384), output_shape=(1,),
        drop_path_rate=0.05, legacy_norm=True, pooling='bilateral_flatten', conv_kind='2d',
        conv_kernel_size=3, norm_bias=True, proj_bias=True,
    )
    target = torch.hub.load(VIL_REPO, 'VisionLSTM2', trust_repo=True, **kwargs)
    if not pretrained:
        return target
    source = torch.hub.load(VIL_REPO, 'vil2-tiny', pretrained=True, trust_repo=True)
    src, dst, load, bad = source.state_dict(), target.state_dict(), {}, []
    for key, target_tensor in dst.items():
        if key.startswith('head.') or '.head.' in key:
            continue
        if key not in src:
            bad.append((key, 'missing_source'))
            continue
        source_tensor = src[key]
        if source_tensor.shape == target_tensor.shape:
            load[key] = source_tensor
        elif key == 'pos_embed.embed':
            load[key] = _adapt_positional(source_tensor, target_tensor)
        else:
            bad.append((key, tuple(source_tensor.shape), tuple(target_tensor.shape)))
    if bad:
        raise RuntimeError(f'Unapproved VisionLSTM2 checkpoint mismatches: {bad[:20]}')
    missing, unexpected = target.load_state_dict(load, strict=False)
    disallowed = [k for k in missing if not (k.startswith('head.') or '.head.' in k)]
    if disallowed or unexpected:
        raise RuntimeError(f'VisionLSTM2 load mismatch: missing={disallowed}, unexpected={unexpected}')
    return target


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    name = name.lower().strip()
    if name == 'densenet121':
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
        return model
    if name == 'resnet50':
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    if name == 'efficientnet_b3':
        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b3(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
        return model
    if name in TIMM_MODELS:
        import timm
        return timm.create_model(TIMM_MODELS[name], pretrained=pretrained, num_classes=1)
    if name == 'visionlstm2_tiny_384':
        return _build_visionlstm2_tiny(pretrained)
    raise ValueError(f'Unsupported baseline model: {name}')
