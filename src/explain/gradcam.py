# src/explain/gradcam.py
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def generate(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model.forward_logits(x)
        score = logits[:, class_idx].sum()
        score.backward()

        # Global-average-pool gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [B, K, 1, 1]
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [B, 1, H, W]
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)

        cam_np = cam[0, 0].cpu().numpy()
        denom = cam_np.max() - cam_np.min()
        if denom > 1e-8:
            cam_np = (cam_np - cam_np.min()) / denom
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()