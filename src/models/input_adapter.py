"""Explicit input adapters for SegFormer-B0 channel adaptation.

D8 resolves the 5-band (g,r,i,z,y) dataset vs 3-channel pretrained MiT-B0
stem incompatibility with a documented 5->3 learned linear projection adapter.

This is an engineering adaptation to preserve all documented bands. It does not
claim that the selected projection is physically optimal, and it does not claim
FITS-header-verified band identities beyond the documented positional order.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


class FiveToThreeConvAdapter(nn.Module):
    """Project 5 input bands to 3 channels with a learnable 1x1 convolution.

    Initialization is deterministic given the seed and uses Kaiming uniform for
    the conv weight. The adapter is trained end-to-end; the pretrained MiT-B0
    stem remains unchanged.
    """

    def __init__(self, in_channels: int = 5, out_channels: int = 3) -> None:
        super().__init__()
        if in_channels != 5 or out_channels != 3:
            raise ValueError(
                f"FiveToThreeConvAdapter expects 5->3; got {in_channels}->{out_channels}."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
        nn.init.kaiming_uniform_(self.proj.weight, a=math.sqrt(5))
        if self.proj.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.proj.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.proj.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W], got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}."
            )
        y = self.proj(x)
        if y.shape[1] != self.out_channels:
            raise RuntimeError("Adapter produced unexpected channel count.")
        return y

    def get_spec(self) -> dict[str, Any]:
        return {
            "type": "FiveToThreeConvAdapter",
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "kernel_size": 1,
            "bias": True,
            "init": "kaiming_uniform_weight_uniform_bias",
            "trainable": True,
            "preserves_spatial_dimensions": True,
            "rationale": (
                "Preserve all five documented positional bands (g,r,i,z,y) and "
                "learn a linear 5->3 projection before the pretrained MiT-B0 "
                "3-channel stem. Avoids arbitrary band discard under unresolved "
                "FITS-header band identity verification."
            ),
        }



LINEAR_5TO3_SPEC = {
    "type": "FiveToThreeConvAdapter",
    "in_channels": 5,
    "out_channels": 3,
    "kernel_size": 1,
    "bias": True,
    "init": "kaiming_uniform_weight_uniform_bias",
    "trainable": True,
}


def build_input_adapter(spec: dict[str, Any] | None) -> nn.Module | None:
    """Build an input adapter from an explicit config spec."""
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError("adapter_spec must be a dict or null.")
    adapter_type = str(spec.get("type", "")).strip()
    if adapter_type == "FiveToThreeConvAdapter":
        return FiveToThreeConvAdapter(
            in_channels=int(spec.get("in_channels", 5)),
            out_channels=int(spec.get("out_channels", 3)),
        )
    raise ValueError(f"Unsupported adapter_spec.type: {adapter_type!r}")
