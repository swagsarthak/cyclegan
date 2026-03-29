from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .inference import generate_single_image
from .utils import save_json


@dataclass
class TweakSettings:
    gamma: float = 0.88
    brightness: float = 0.03
    contrast: float = 1.08
    saturation: float = 1.03
    warmth: float = 0.02
    shadow_lift: float = 0.18
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    denoise_strength: int = 3
    sharpen_amount: float = 0.22
    sharpen_sigma: float = 1.0


# Edit these values directly if you want a single file where you can tune the night image.
USER_TWEAKS = TweakSettings()


def _load_rgb_image(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _save_rgb_image(image: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image_uint8 = np.clip(image * 255.0, 0.0, 255.0).round().astype(np.uint8)
    Image.fromarray(image_uint8).save(path)
    return path


def _apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    gamma = max(gamma, 1e-3)
    return np.power(np.clip(image, 0.0, 1.0), gamma)


def _apply_brightness_contrast(image: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    return np.clip((image - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)


def _apply_saturation(image: np.ndarray, saturation: float) -> np.ndarray:
    hsv = cv2.cvtColor((image * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0.0, 255.0)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0


def _apply_warmth(image: np.ndarray, warmth: float) -> np.ndarray:
    warmed = image.copy()
    warmed[..., 0] = np.clip(warmed[..., 0] + warmth, 0.0, 1.0)
    warmed[..., 2] = np.clip(warmed[..., 2] - warmth, 0.0, 1.0)
    return warmed


def _apply_shadow_lift(image: np.ndarray, shadow_lift: float) -> np.ndarray:
    luminance = 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]
    lift_mask = (1.0 - luminance)[..., None]
    return np.clip(image + shadow_lift * lift_mask * (1.0 - image), 0.0, 1.0)


def _apply_clahe(image: np.ndarray, clip_limit: float, grid_size: int) -> np.ndarray:
    if clip_limit <= 0.0:
        return image
    lab = cv2.cvtColor((image * 255.0).astype(np.uint8), cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(
        clipLimit=max(clip_limit, 0.01),
        tileGridSize=(max(grid_size, 1), max(grid_size, 1)),
    )
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0


def _apply_denoise(image: np.ndarray, strength: int) -> np.ndarray:
    if strength <= 0:
        return image
    bgr = cv2.cvtColor((image * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    denoised = cv2.fastNlMeansDenoisingColored(
        bgr,
        None,
        float(strength),
        float(strength),
        7,
        21,
    )
    return cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _apply_sharpen(image: np.ndarray, amount: float, sigma: float) -> np.ndarray:
    if amount <= 0.0:
        return image
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=max(sigma, 0.1), sigmaY=max(sigma, 0.1))
    return np.clip(image * (1.0 + amount) - blurred * amount, 0.0, 1.0)


def apply_tweaks(image: np.ndarray, settings: TweakSettings) -> np.ndarray:
    tweaked = _apply_gamma(image, settings.gamma)
    tweaked = _apply_shadow_lift(tweaked, settings.shadow_lift)
    tweaked = _apply_brightness_contrast(tweaked, settings.brightness, settings.contrast)
    tweaked = _apply_saturation(tweaked, settings.saturation)
    tweaked = _apply_warmth(tweaked, settings.warmth)
    tweaked = _apply_clahe(tweaked, settings.clahe_clip_limit, settings.clahe_grid_size)
    tweaked = _apply_denoise(tweaked, settings.denoise_strength)
    tweaked = _apply_sharpen(tweaked, settings.sharpen_amount, settings.sharpen_sigma)
    return tweaked


def _comparison_strip(original: np.ndarray, tweaked: np.ndarray) -> np.ndarray:
    return np.concatenate([original, tweaked], axis=1)


def _default_output_paths(input_image: Path, output_image: str | None, comparison_image: str | None) -> tuple[Path, Path]:
    stem = input_image.stem
    suffix = input_image.suffix or ".png"
    resolved_output = Path(output_image) if output_image else input_image.with_name(f"{stem}_tweaked{suffix}")
    resolved_comparison = (
        Path(comparison_image)
        if comparison_image
        else input_image.with_name(f"{stem}_tweaked_compare{suffix}")
    )
    return resolved_output, resolved_comparison


def _resolve_settings(args: argparse.Namespace) -> TweakSettings:
    settings = TweakSettings(**asdict(USER_TWEAKS))
    for field_name in asdict(settings):
        value = getattr(args, field_name)
        if value is not None:
            setattr(settings, field_name, value)
    return settings


def run_tweak_lab(
    input_image: str | Path,
    output_image: str | Path | None = None,
    comparison_image: str | Path | None = None,
    settings: TweakSettings | None = None,
    checkpoint: str | Path | None = None,
    reference_day_image: str | Path | None = None,
    model_output_dir: str | Path = "output/generated/single_pair_latest",
    model_output_name: str | None = None,
) -> dict[str, Any]:
    input_image = Path(input_image)
    output_image_path, comparison_image_path = _default_output_paths(
        input_image,
        str(output_image) if output_image else None,
        str(comparison_image) if comparison_image else None,
    )
    settings = settings or USER_TWEAKS

    original = _load_rgb_image(input_image)
    tweaked = apply_tweaks(original, settings)

    saved_output = _save_rgb_image(tweaked, output_image_path)
    saved_comparison = _save_rgb_image(_comparison_strip(original, tweaked), comparison_image_path)

    summary: dict[str, Any] = {
        "input_image": str(input_image),
        "tweaked_image": str(saved_output),
        "comparison_image": str(saved_comparison),
        "settings": asdict(settings),
    }

    if checkpoint:
        stem = model_output_name or saved_output.stem
        summary["model_test"] = generate_single_image(
            checkpoint_path=checkpoint,
            input_image_path=saved_output,
            output_dir=model_output_dir,
            reference_image_path=reference_day_image,
            save_side_by_side=True,
            output_name=stem,
        )

    save_json(summary, saved_output.with_suffix(".json"))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Tweak a night image before sending it through CycleGAN.")
    parser.add_argument("--input-image", default="images/night.jpg", help="Night image to tweak")
    parser.add_argument("--output-image", default=None, help="Where to save the tweaked image")
    parser.add_argument("--comparison-image", default=None, help="Where to save the before/after strip")
    parser.add_argument("--checkpoint", default=None, help="Optional CycleGAN checkpoint for immediate testing")
    parser.add_argument("--day-image", default=None, help="Optional day reference image for MSE after tweaking")
    parser.add_argument(
        "--model-output-dir",
        default="output/generated/single_pair_latest",
        help="Where to save CycleGAN outputs if --checkpoint is provided",
    )
    parser.add_argument(
        "--model-output-name",
        default=None,
        help="Optional output file stem for the CycleGAN generation",
    )
    parser.add_argument("--gamma", type=float, default=None, help="Gamma correction. Lower than 1 brightens.")
    parser.add_argument("--brightness", type=float, default=None, help="Brightness offset in normalized space")
    parser.add_argument("--contrast", type=float, default=None, help="Contrast multiplier")
    parser.add_argument("--saturation", type=float, default=None, help="Saturation multiplier")
    parser.add_argument("--warmth", type=float, default=None, help="Positive values warm the image")
    parser.add_argument("--shadow-lift", dest="shadow_lift", type=float, default=None, help="Lift darker regions")
    parser.add_argument(
        "--clahe-clip-limit",
        dest="clahe_clip_limit",
        type=float,
        default=None,
        help="CLAHE clip limit. Set 0 to disable.",
    )
    parser.add_argument(
        "--clahe-grid-size",
        dest="clahe_grid_size",
        type=int,
        default=None,
        help="CLAHE tile grid size",
    )
    parser.add_argument(
        "--denoise-strength",
        dest="denoise_strength",
        type=int,
        default=None,
        help="OpenCV colored denoise strength. Set 0 to disable.",
    )
    parser.add_argument(
        "--sharpen-amount",
        dest="sharpen_amount",
        type=float,
        default=None,
        help="Unsharp mask amount. Set 0 to disable.",
    )
    parser.add_argument(
        "--sharpen-sigma",
        dest="sharpen_sigma",
        type=float,
        default=None,
        help="Blur sigma used by the unsharp mask",
    )
    args = parser.parse_args()

    summary = run_tweak_lab(
        input_image=args.input_image,
        output_image=args.output_image,
        comparison_image=args.comparison_image,
        settings=_resolve_settings(args),
        checkpoint=args.checkpoint,
        reference_day_image=args.day_image,
        model_output_dir=args.model_output_dir,
        model_output_name=args.model_output_name,
    )
    print(summary)


if __name__ == "__main__":
    main()
