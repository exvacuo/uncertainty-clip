"""Spatial dropout for OpenCLIP's ModifiedResNet and selective MC inference."""

from contextlib import contextmanager

from open_clip.modified_resnet import Bottleneck, ModifiedResNet
from torch import nn


def configure_visual_dropout(model, probability):
    """Follow the post-ReLU placement pattern in Uncertainty Baselines RN50."""
    if not 0 <= probability < 1:
        raise ValueError("Dropout probability must be in [0, 1).")
    visual = model.visual
    if not isinstance(visual, ModifiedResNet):
        raise ValueError("Spatial MC dropout requires OpenCLIP ModifiedResNet.")
    targets = [("visual", visual)]
    for stage in range(1, 5):
        for index, block in enumerate(getattr(visual, f"layer{stage}")):
            if not isinstance(block, Bottleneck):
                raise ValueError("Unsupported residual block.")
            targets.append((f"visual.layer{stage}.{index}", block))
    sites = []
    for prefix, module in targets:
        for name in ("act1", "act2", "act3"):
            if not isinstance(getattr(module, name), nn.ReLU):
                raise ValueError("Expected unmodified ReLU sites; model may already have dropout.")
            sites.append((f"{prefix}.{name}.1", module, name))
    for _, module, name in sites:
        setattr(module, name, nn.Sequential(getattr(module, name), nn.Dropout2d(probability)))
    return [path for path, _, _ in sites]


@contextmanager
def mc_dropout(model):
    """Enable configured visual dropout while keeping all BatchNorm frozen."""
    modules = list(model.modules())
    modes = [module.training for module in modules]
    dropout = [module for module in model.visual.modules() if isinstance(module, (nn.Dropout, nn.Dropout2d))]
    if not dropout:
        raise ValueError("Configure the trained visual dropout before MC inference.")
    try:
        model.eval()
        for module in dropout:
            module.train()
        yield
    finally:
        for module, mode in zip(modules, modes):
            module.training = mode


def configure_feature_dropout(model, probability):
    """Experimental elementwise dropout after visual pooling, before CLIP normalization."""
    if not 0 <= probability < 1:
        raise ValueError('Dropout probability must be in [0, 1).')
    if not isinstance(model.visual, ModifiedResNet):
        raise ValueError('Feature MC dropout requires OpenCLIP ModifiedResNet.')
    if hasattr(model.visual, 'mc_feature_dropout'):
        raise ValueError('Visual feature dropout is already configured.')
    model.visual.add_module('mc_feature_dropout', nn.Dropout(probability))
    model.visual.register_forward_hook(lambda visual, inputs, output: visual.mc_feature_dropout(output))
    return ['visual.mc_feature_dropout']
