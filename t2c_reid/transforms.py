"""Image transforms for SigLIP 2-backed person ReID.

The transforms preserve the complete tall person crop at a fixed, patch-aligned
2:1 resolution and reuse the checkpoint processor's normalization statistics.
The image encoder dispatches the resulting BCHW tensor to the loaded
Transformers SigLIP format.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# (height, width): 28 x 14 patch14 tokens, or 392 patches total.
DEFAULT_IMAGE_SIZE = (392, 196)


@dataclass(frozen=True)
class ImageTransformConfig:
    image_size: tuple[int, int]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    training: bool = False
    flip_prob: float = 0.0
    color_jitter: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    crop_padding: int = 0
    erase_prob: float = 0.0
    erase_scale: tuple[float, float] = (0.02, 0.2)
    erase_ratio: tuple[float, float] = (0.3, 3.3)
    grayscale_prob: float = 0.0
    erase_y_range: tuple[float, float] = (0.0, 1.0)
    clothes_color_jitter: tuple[float, float, float, float] | None = None
    clothes_grayscale_prob: float = 0.0
    clothes_color_y_range: tuple[float, float] = (0.22, 0.90)

    def __post_init__(self) -> None:
        validated_size = _validated_image_size(self.image_size)
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("image normalization mean and std must contain three values")
        if any(not math.isfinite(value) for value in (*self.mean, *self.std)):
            raise ValueError("image normalization mean and std must be finite")
        if any(value <= 0.0 for value in self.std):
            raise ValueError("image normalization std values must be positive")
        for value, name in (
            (self.flip_prob, "flip_prob"),
            (self.erase_prob, "erase_prob"),
            (self.grayscale_prob, "grayscale_prob"),
            (self.clothes_grayscale_prob, "clothes_grayscale_prob"),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        validated_color_jitter = _validated_color_jitter(self.color_jitter, "color_jitter")
        object.__setattr__(self, "color_jitter", validated_color_jitter)
        if self.clothes_color_jitter is not None:
            validated_clothes_jitter = _validated_color_jitter(
                self.clothes_color_jitter, "clothes_color_jitter"
            )
            object.__setattr__(self, "clothes_color_jitter", validated_clothes_jitter)
        if len(self.erase_scale) != 2 or any(not math.isfinite(value) for value in self.erase_scale):
            raise ValueError("erase_scale must contain two finite values")
        if not 0.0 < self.erase_scale[0] <= self.erase_scale[1] <= 1.0:
            raise ValueError("erase_scale must satisfy 0 < min <= max <= 1")
        if len(self.erase_ratio) != 2 or any(not math.isfinite(value) for value in self.erase_ratio):
            raise ValueError("erase_ratio must contain two finite values")
        if not 0.0 < self.erase_ratio[0] <= self.erase_ratio[1]:
            raise ValueError("erase_ratio must satisfy 0 < min <= max")
        validated_erase_y_range = _validated_y_range(
            self.erase_y_range, validated_size[0], "erase_y_range"
        )
        object.__setattr__(self, "erase_y_range", validated_erase_y_range)
        validated_clothes_color_y_range = _validated_y_range(
            self.clothes_color_y_range, validated_size[0], "clothes_color_y_range"
        )
        object.__setattr__(self, "clothes_color_y_range", validated_clothes_color_y_range)
        if self.crop_padding < 0:
            raise ValueError("crop_padding must be non-negative")


TRAIN_FLIP_PROB = 0.5
TRAIN_COLOR_JITTER = (0.2, 0.2, 0.2, 0.05)
TRAIN_CROP_PADDING = 10
TRAIN_ERASE_PROB = 0.5
TRAIN_ERASE_SCALE = (0.02, 0.2)
TRAIN_ERASE_RATIO = (0.3, 3.3)
TRAIN_GRAYSCALE_PROB = 0.0
TRAIN_ERASE_Y_RANGE = (0.0, 1.0)
TRAIN_CLOTHES_COLOR_JITTER: tuple[float, float, float, float] | None = None
TRAIN_CLOTHES_GRAYSCALE_PROB = 0.0
TRAIN_CLOTHES_COLOR_Y_RANGE = (0.22, 0.90)


def _processor_normalization(image_processor: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    mean = getattr(image_processor, "image_mean", None)
    std = getattr(image_processor, "image_std", None)
    if mean is None or std is None:
        raise ValueError(
            "image_processor must expose image_mean and image_std so ReID "
            "transforms can normalize like the SigLIP 2 pretraining pipeline"
        )
    normalized_mean = tuple(float(value) for value in mean)
    normalized_std = tuple(float(value) for value in std)
    if len(normalized_mean) != 3 or len(normalized_std) != 3:
        raise ValueError("image_processor image_mean and image_std must contain three values")
    return normalized_mean, normalized_std


def _validated_image_size(image_size: tuple[int, int]) -> tuple[int, int]:
    if len(image_size) != 2:
        raise ValueError("image_size must be a (height, width) pair")
    result = (int(image_size[0]), int(image_size[1]))
    if result[0] < 1 or result[1] < 1:
        raise ValueError("image dimensions must be positive")
    return result


def _validated_color_jitter(
    color_jitter: Sequence[float],
    name: str,
) -> tuple[float, float, float, float]:
    if (
        isinstance(color_jitter, (str, bytes))
        or not isinstance(color_jitter, Sequence)
        or len(color_jitter) != 4
    ):
        raise ValueError(f"{name} must contain four values")
    parsed: list[float] = []
    for value in color_jitter:
        if isinstance(value, bool):
            raise ValueError(f"{name} must contain four finite numbers")
        try:
            parsed.append(float(value))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain four finite numbers") from exc
    if any(not math.isfinite(value) or value < 0.0 for value in parsed[:3]):
        raise ValueError(
            f"{name} brightness, contrast, and saturation must be finite and non-negative"
        )
    if not math.isfinite(parsed[3]) or not 0.0 <= parsed[3] <= 0.5:
        raise ValueError(f"{name} hue must be in [0, 0.5]")
    return (parsed[0], parsed[1], parsed[2], parsed[3])


def _y_range_bounds(
    height: int, y_range: tuple[float, float], name: str
) -> tuple[int, int]:
    y_start = max(0, min(height, round(y_range[0] * height)))
    y_end = max(0, min(height, round(y_range[1] * height)))
    if y_end - y_start < 1:
        raise ValueError(
            f"{name} maps to an empty vertical region for image height "
            f"{height}: [{y_start}, {y_end})"
        )
    return y_start, y_end


def _erase_y_bounds(height: int, erase_y_range: tuple[float, float]) -> tuple[int, int]:
    return _y_range_bounds(height, erase_y_range, "erase_y_range")


def _validated_y_range(
    y_range: Sequence[float],
    height: int,
    name: str,
) -> tuple[float, float]:
    if (
        isinstance(y_range, (str, bytes))
        or not isinstance(y_range, Sequence)
        or len(y_range) != 2
    ):
        raise ValueError(f"{name} must contain two finite values")
    y0, y1 = y_range[0], y_range[1]
    if isinstance(y0, bool) or isinstance(y1, bool):
        raise ValueError(f"{name} must contain two finite values")
    try:
        y0_f = float(y0)
        y1_f = float(y1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain two finite values") from exc
    if not (math.isfinite(y0_f) and math.isfinite(y1_f)):
        raise ValueError(f"{name} must contain two finite values")
    if not 0.0 <= y0_f < y1_f <= 1.0:
        raise ValueError(f"{name} must satisfy 0 <= y0 < y1 <= 1")
    _y_range_bounds(height, (y0_f, y1_f), name)
    return (y0_f, y1_f)


def _validated_erase_y_range(
    erase_y_range: Sequence[float],
    height: int,
) -> tuple[float, float]:
    return _validated_y_range(erase_y_range, height, "erase_y_range")


class _RegionColorAugment:
    """Apply ColorJitter and/or RandomGrayscale strictly to rows [y0, y1] of a PIL image."""

    def __init__(
        self,
        *,
        color_jitter: tuple[float, float, float, float] | None,
        grayscale_prob: float,
        y_range: tuple[float, float],
    ) -> None:
        has_jitter = color_jitter is not None and any(value > 0.0 for value in color_jitter)
        self.color_jitter_params = color_jitter if has_jitter else None
        self.color_jitter = (
            transforms.ColorJitter(
                brightness=color_jitter[0],
                contrast=color_jitter[1],
                saturation=color_jitter[2],
                hue=color_jitter[3],
            )
            if has_jitter and color_jitter is not None
            else None
        )
        self.grayscale_prob = float(grayscale_prob)
        self.grayscale = (
            transforms.RandomGrayscale(p=self.grayscale_prob)
            if self.grayscale_prob > 0.0
            else None
        )
        self.y_range = (float(y_range[0]), float(y_range[1]))

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.color_jitter is None and self.grayscale is None:
            return img
        width, height = img.size
        y_start, y_end = _y_range_bounds(height, self.y_range, "clothes_color_y_range")
        band = img.crop((0, y_start, width, y_end))
        if self.color_jitter is not None:
            band = self.color_jitter(band)
        if self.grayscale is not None:
            band = self.grayscale(band)
        out = img.copy()
        out.paste(band, (0, y_start))
        return out


class _RegionRandomErasing:
    """Random erasing restricted to a vertical [y0, y1] fraction of the image."""

    def __init__(
        self,
        *,
        p: float,
        scale: tuple[float, float],
        ratio: tuple[float, float],
        y_range: tuple[float, float],
        value: float = 0.0,
    ) -> None:
        self.p = float(p)
        self.scale = (float(scale[0]), float(scale[1]))
        self.ratio = (float(ratio[0]), float(ratio[1]))
        self.y_range = (float(y_range[0]), float(y_range[1]))
        self.value = float(value)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() >= self.p:
            return img
        if img.ndim < 2:
            raise ValueError(
                f"expected image tensor with at least 2 dimensions, got {img.ndim}"
            )
        height, width = int(img.shape[-2]), int(img.shape[-1])
        y_start, y_end = _erase_y_bounds(height, self.y_range)
        region_height = y_end - y_start
        region_area = float(region_height * width)
        log_min = math.log(self.ratio[0])
        log_max = math.log(self.ratio[1])
        for _ in range(10):
            target_area = (
                region_area
                * torch.empty(1).uniform_(self.scale[0], self.scale[1]).item()
            )
            aspect_ratio = math.exp(
                torch.empty(1).uniform_(log_min, log_max).item()
            )
            erase_h = int(round(math.sqrt(target_area * aspect_ratio)))
            erase_w = int(round(math.sqrt(target_area / aspect_ratio)))
            if 1 <= erase_h <= region_height and 1 <= erase_w <= width:
                top = y_start + int(
                    torch.randint(0, region_height - erase_h + 1, (1,)).item()
                )
                left = int(torch.randint(0, width - erase_w + 1, (1,)).item())
                erased = img.clone()
                erased[..., top : top + erase_h, left : left + erase_w] = self.value
                return erased
        return img


class Siglip2ImageTransform:
    def __init__(
        self,
        image_processor: Any,
        image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    ):
        self.image_processor = image_processor
        self.image_size = _validated_image_size(image_size)
        mean, std = _processor_normalization(image_processor)
        self.native_config = ImageTransformConfig(self.image_size, mean, std)
        self._pipeline = transforms.Compose(
            [
                transforms.Resize(self.image_size, interpolation=InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return self._pipeline(image)


class Siglip2TrainImageTransform:
    def __init__(
        self,
        image_processor: Any,
        *,
        image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
        flip_prob: float = TRAIN_FLIP_PROB,
        color_jitter: tuple[float, float, float, float] = TRAIN_COLOR_JITTER,
        crop_padding: int = TRAIN_CROP_PADDING,
        erase_prob: float = TRAIN_ERASE_PROB,
        erase_scale: tuple[float, float] = TRAIN_ERASE_SCALE,
        erase_ratio: tuple[float, float] = TRAIN_ERASE_RATIO,
        grayscale_prob: float = TRAIN_GRAYSCALE_PROB,
        erase_y_range: tuple[float, float] = TRAIN_ERASE_Y_RANGE,
        clothes_color_jitter: tuple[float, float, float, float] | None = TRAIN_CLOTHES_COLOR_JITTER,
        clothes_grayscale_prob: float = TRAIN_CLOTHES_GRAYSCALE_PROB,
        clothes_color_y_range: tuple[float, float] = TRAIN_CLOTHES_COLOR_Y_RANGE,
    ):
        if crop_padding < 0:
            raise ValueError("crop_padding must be non-negative")
        self.image_processor = image_processor
        self.image_size = _validated_image_size(image_size)
        mean, std = _processor_normalization(image_processor)
        self.native_config = ImageTransformConfig(
            image_size=self.image_size,
            mean=mean,
            std=std,
            training=True,
            flip_prob=flip_prob,
            color_jitter=color_jitter,
            crop_padding=crop_padding,
            erase_prob=erase_prob,
            erase_scale=erase_scale,
            erase_ratio=erase_ratio,
            grayscale_prob=grayscale_prob,
            erase_y_range=erase_y_range,
            clothes_color_jitter=clothes_color_jitter,
            clothes_grayscale_prob=clothes_grayscale_prob,
            clothes_color_y_range=clothes_color_y_range,
        )
        steps: list[Any] = [
            transforms.RandomHorizontalFlip(p=flip_prob),
            transforms.ColorJitter(
                brightness=color_jitter[0],
                contrast=color_jitter[1],
                saturation=color_jitter[2],
                hue=color_jitter[3],
            ),
        ]
        if grayscale_prob > 0.0:
            steps.append(transforms.RandomGrayscale(p=grayscale_prob))
        steps.append(transforms.Resize(self.image_size, interpolation=InterpolationMode.BILINEAR))
        if crop_padding > 0:
            steps.append(transforms.Pad(crop_padding))
            steps.append(transforms.RandomCrop(self.image_size))
        has_clothes_jitter = (
            self.native_config.clothes_color_jitter is not None
            and any(value > 0.0 for value in self.native_config.clothes_color_jitter)
        )
        if has_clothes_jitter or self.native_config.clothes_grayscale_prob > 0.0:
            steps.append(
                _RegionColorAugment(
                    color_jitter=self.native_config.clothes_color_jitter,
                    grayscale_prob=self.native_config.clothes_grayscale_prob,
                    y_range=self.native_config.clothes_color_y_range,
                )
            )
        steps.append(transforms.ToTensor())
        steps.append(transforms.Normalize(mean, std))
        self._pipeline = transforms.Compose(steps)
        if self.native_config.erase_y_range == TRAIN_ERASE_Y_RANGE:
            self.random_erasing: Any = transforms.RandomErasing(
                p=erase_prob,
                scale=erase_scale,
                ratio=erase_ratio,
                value=0.0,
            )
        else:
            self.random_erasing = _RegionRandomErasing(
                p=erase_prob,
                scale=erase_scale,
                ratio=erase_ratio,
                y_range=self.native_config.erase_y_range,
                value=0.0,
            )

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return self.random_erasing(self._pipeline(image))
