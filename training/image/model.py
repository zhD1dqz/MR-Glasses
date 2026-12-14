"""A grayscale hand-crop classifier with multi-scale and local attention."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small


INPUT_SIZE = 192
MOBILENET_V3 = "mobilenetv3_small"
MOBILENET_V4 = "mobilenetv4_conv_small_050"


def hand_crop_bounds(box, shape):
    """Return the exact half-open source rectangle used by V5."""
    h, w = shape[:2]
    left, top, right, bottom = box
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError("Hand box must be nonempty and inside the original frame")
    dx = int((right - left) * 0.1 + 0.5)
    dy = int((bottom - top) * 0.1 + 0.5)
    return max(0, left - dx), max(0, top - dy), min(w, right + dx), min(h, bottom + dy)


def crop_hand(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop and letterbox an original uint8 grayscale or BGR frame."""
    if frame.dtype != np.uint8 or frame.ndim not in (2, 3):
        raise ValueError("Expected a uint8 grayscale or BGR frame")
    if frame.ndim == 3 and frame.shape[2] != 3:
        raise ValueError("Expected three BGR channels")
    left, top, right, bottom = hand_crop_bounds(box, frame.shape)
    region = frame[top:bottom, left:right]
    if region.ndim == 3:
        region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    h, w = region.shape
    scale = INPUT_SIZE / max(h, w)
    rw, rh = max(1, int(scale * w + 0.5)), max(1, int(scale * h + 0.5))
    resized = cv2.resize(region, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.uint8)
    x, y = (INPUT_SIZE - rw) // 2, (INPUT_SIZE - rh) // 2
    canvas[y:y + rh, x:x + rw] = resized
    return canvas


def prepare_hand(frame: np.ndarray, box: tuple[int, int, int, int]) -> Tensor:
    """Return a normalized [1, 1, 192, 192] tensor for one annotated hand."""
    return torch.from_numpy(crop_hand(frame, box)).float().div_(255)[None, None]


class StripAttention(nn.Module):
    """Two horizontal regions exchange information internally at stride 16."""
    def __init__(self, channels: int = 48, heads: int = 2):
        super().__init__()
        self.heads = heads
        self.head_dim = channels // heads
        self.norm = nn.BatchNorm2d(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.position = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.project = nn.Conv2d(channels, channels, 1, bias=False)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.01))

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        tokens = (height // 2) * width
        # Lay out the spatial dimensions contiguously so each region is one strip.
        qkv = self.qkv(self.norm(x)).reshape(batch, 3, self.heads, self.head_dim, 2, tokens)
        q, k, v = qkv.permute(1, 0, 4, 2, 5, 3).unbind(0)
        weights = ((q * (self.head_dim ** -0.5)) @ k.transpose(-2, -1)).softmax(dim=-1)
        # [batch, strips, heads, tokens, head_dim] -> [batch, channels, height, width]
        mixed = (weights @ v).permute(0, 2, 4, 1, 3).reshape(batch, channels, height, width)
        return x + self.scale * self.project(mixed + self.position(x))


def grayscale_stem(rgb_conv):
    mono_conv = nn.Conv2d(1, rgb_conv.out_channels, rgb_conv.kernel_size,
                          stride=rgb_conv.stride, padding=rgb_conv.padding, bias=False)
    # Matches the RGB convolution applied to three copies of the same channel.
    with torch.no_grad():
        mono_conv.weight.copy_(rgb_conv.weight.sum(dim=1, keepdim=True))
    return mono_conv


def mobilenet_v4_stages(checkpoint):
    dependencies = Path(__file__).resolve().parent / "dependencies"
    if dependencies.is_dir():
        sys.path.append(str(dependencies))
    from timm import create_model

    model = create_model(MOBILENET_V4, pretrained=False)
    if checkpoint is not None:
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(checkpoint)))
    feature_by_stride = {item["reduction"]: item for item in model.feature_info}
    stages, channels = [], []
    start = 0
    for stride in (4, 8, 16, 32):
        feature = feature_by_stride[stride]
        end = int(feature["module"].split(".")[-1]) + 1
        blocks = list(model.blocks.children())[start:end]
        if start == 0:
            blocks = [grayscale_stem(model.conv_stem), model.bn1, *blocks]
        stages.append(nn.Sequential(*blocks))
        channels.append(feature["num_chs"])
        start = end
    return stages, channels


class PinchClassifier(nn.Module):
    """Input: grayscale float [B, 1, 192, 192] in [0, 1]; output: [B, 2] logits."""
    def __init__(self, backbone_checkpoint: Path | None = None, *, backbone: str = MOBILENET_V3):
        super().__init__()
        if backbone == MOBILENET_V3:
            base = mobilenet_v3_small(weights=None)
            if backbone_checkpoint is not None:
                base.load_state_dict(torch.load(backbone_checkpoint, map_location="cpu", weights_only=True))
            features = base.features
            features[0][0] = grayscale_stem(features[0][0])
            stages = (features[:2], features[2:4], features[4:9], features[9:])
            channels = (16, 24, 48, 576)
            self.gray_mean, self.gray_std = .45, .225
        elif backbone == MOBILENET_V4:
            stages, channels = mobilenet_v4_stages(backbone_checkpoint)
            self.gray_mean, self.gray_std = .5, .5
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        self.stage4, self.stage8, self.stage16, self.stage32 = stages
        self.context = StripAttention(channels[2])
        self.lateral4 = nn.Conv2d(channels[0], 48, 1)
        self.lateral8 = nn.Conv2d(channels[1], 48, 1)
        self.lateral16 = nn.Conv2d(channels[2], 48, 1)
        self.detail = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1, groups=48, bias=False),
            nn.BatchNorm2d(48), nn.Hardswish(),
            nn.Conv2d(48, 48, 1, bias=False), nn.BatchNorm2d(48), nn.Hardswish(),
        )
        self.importance = nn.Conv2d(48, 1, 1)
        self.global_embedding = nn.Sequential(nn.Linear(channels[3], 128), nn.Hardswish())
        self.classifier = nn.Sequential(nn.Linear(176, 96), nn.Hardswish(),
                                        nn.Dropout(0.2), nn.Linear(96, 2))

    def forward(self, hand: Tensor) -> Tensor:
        fine = self.stage4((hand - self.gray_mean) / self.gray_std)
        middle = self.stage8(fine)
        coarse = self.context(self.stage16(middle))
        global_vector = self.global_embedding(self.stage32(coarse).mean(dim=(2, 3)))
        pyramid8 = self.lateral8(middle) + F.interpolate(
            self.lateral16(coarse), size=middle.shape[-2:], mode="nearest")
        pyramid4 = self.lateral4(fine) + F.interpolate(
            pyramid8, size=fine.shape[-2:], mode="nearest")
        detail = self.detail(pyramid4)
        importance = self.importance(detail).flatten(2).softmax(dim=-1)
        local_vector = (detail.flatten(2) * importance).sum(dim=-1)
        return self.classifier(torch.cat((local_vector, global_vector), dim=1))
