from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np
from skimage import img_as_ubyte

import torch


LOGGER = logging.getLogger(__name__)
VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for paired-image evaluation."""

    input_dir: str
    ground_truth_dir: str
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def validated(self) -> "EvaluationConfig":
        """Return a validated config with normalized absolute paths."""
        input_dir = str(Path(self.input_dir).expanduser().resolve())
        ground_truth_dir = str(Path(self.ground_truth_dir).expanduser().resolve())
        device = self.device.strip().lower()

        if not Path(input_dir).is_dir():
            raise NotADirectoryError(f"Input directory not found: {input_dir}")

        if not Path(ground_truth_dir).is_dir():
            raise NotADirectoryError(
                f"Ground-truth directory not found: {ground_truth_dir}"
            )

        if device not in {"cuda", "cpu"}:
            raise ValueError("`device` must be either 'cuda' or 'cpu'.")

        if device == "cuda" and not torch.cuda.is_available():
            LOGGER.warning(
                "CUDA was requested but is not available. Falling back to CPU."
            )
            device = "cpu"

        return EvaluationConfig(
            input_dir=input_dir,
            ground_truth_dir=ground_truth_dir,
            device=device,
        )


def load_image(image_path, resize=None):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Image not found: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if resize and (image.shape[0] != resize[1] or image.shape[1] != resize[0]):
        image = cv2.resize(image, resize, interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32)
    image /= 255.0
    return image


# Derived from https://github.com/caiyuanhao1998/Retinexformer/blob/master/basicsr/metrics/psnr_ssim.py
def calculate_psnr(img1, img2):
    mse_ = np.mean((img1 - img2) ** 2)
    if mse_ == 0:
        return 100
    return 10 * math.log10(1 / mse_)


# Derived from https://github.com/caiyuanhao1998/Retinexformer/blob/master/basicsr/metrics/psnr_ssim.py
def calculate_ssim(img1, img2):
    if not img1.shape == img2.shape:
        raise ValueError(f"Input images must have the same dimensions")
    
    ssims = []
    for i in range(3):
        ssims.append(ssim(img1[:, :, i], img2[:, :, i]))
    return np.array(ssims).mean()


# Derived from https://github.com/caiyuanhao1998/Retinexformer/blob/master/basicsr/metrics/psnr_ssim.py
def ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def configure_logging() -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def list_image_files(directory: Path) -> Dict[str, Path]:
    """Return a mapping from filename to file path for supported image files."""
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_SUFFIXES:
            files[path.name] = path
    return files


def convert_to_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert an HWC float image in [0, 1] to a BCHW torch tensor."""
    return torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).to(device)


def build_lpips_metric(device: torch.device):
    """Create the LPIPS metric once and reuse it across all images."""
    import pyiqa
    return pyiqa.create_metric("lpips", device=device)


def validate_pairing(
    input_files: Dict[str, Path],
    gt_files: Dict[str, Path],
) -> List[str]:
    """Validate paired filenames and return the sorted list of matched filenames."""
    input_names = set(input_files.keys())
    gt_names = set(gt_files.keys())

    missing_in_input = sorted(gt_names - input_names)
    extra_in_input = sorted(input_names - gt_names)

    if missing_in_input or extra_in_input:
        message_lines = [
            "Paired evaluation requires identical filenames in both directories."
        ]
        if missing_in_input:
            preview = ", ".join(missing_in_input[:10])
            message_lines.append(
                f"Missing in input directory ({len(missing_in_input)}): {preview}"
            )
        if extra_in_input:
            preview = ", ".join(extra_in_input[:10])
            message_lines.append(
                f"Extra files in input directory ({len(extra_in_input)}): {preview}"
            )
        raise ValueError("\n".join(message_lines))

    return sorted(gt_names)


def evaluate_paired_dataset(config: EvaluationConfig) -> Dict[str, float]:
    """Evaluate PSNR, SSIM, and LPIPS on a paired dataset."""
    config = config.validated()
    device = torch.device(config.device)

    input_dir = Path(config.input_dir)
    ground_truth_dir = Path(config.ground_truth_dir)

    input_files = list_image_files(input_dir)
    gt_files = list_image_files(ground_truth_dir)

    if not input_files:
        raise ValueError(f"No supported image files found in input directory: {input_dir}")

    if not gt_files:
        raise ValueError(
            f"No supported image files found in ground-truth directory: {ground_truth_dir}"
        )

    matched_filenames = validate_pairing(input_files, gt_files)
    LOGGER.info("Found %d paired images for evaluation.", len(matched_filenames))

    lpips_metric = build_lpips_metric(device)

    psnr_values: List[float] = []
    ssim_values: List[float] = []
    lpips_values: List[float] = []

    for filename in matched_filenames:
        gt_path = gt_files[filename]
        pred_path = input_files[filename]

        gt_img = load_image(str(gt_path))
        pred_img = load_image(
            str(pred_path),
            resize=(gt_img.shape[1], gt_img.shape[0]),
        )

        gt_tensor = convert_to_tensor(gt_img, device)
        pred_tensor = convert_to_tensor(pred_img, device)

        psnr_values.append(calculate_psnr(gt_img, pred_img))
        ssim_values.append(
            calculate_ssim(img_as_ubyte(gt_img), img_as_ubyte(pred_img))
        )
        lpips_values.append(lpips_metric(gt_tensor, pred_tensor).item())

    results = {
        "num_images": float(len(matched_filenames)),
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
        "lpips": float(np.mean(lpips_values)),
    }
    return results


def print_results(results: Dict[str, float], input_dir: str) -> None:
    """Print evaluation results."""
    print(f"\nResults for {input_dir}:")
    print(f"Number of images: {int(results['num_images'])}")
    print(f"Average PSNR: {results['psnr']:.4f}")
    print(f"Average SSIM: {results['ssim']:.4f}")
    print(f"Average LPIPS: {results['lpips']:.4f}")


def parse_args() -> EvaluationConfig:
    """Parse CLI arguments into an EvaluationConfig."""
    parser = argparse.ArgumentParser(
        description="Evaluate paired low-light enhancement results using PSNR, SSIM, and LPIPS."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing predicted/enhanced images.",
    )
    parser.add_argument(
        "--ground_truth_dir",
        type=str,
        required=True,
        help="Directory containing paired ground-truth images.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=("cuda", "cpu"),
        help="Device used for LPIPS computation.",
    )

    args = parser.parse_args()
    return EvaluationConfig(
        input_dir=args.input_dir,
        ground_truth_dir=args.ground_truth_dir,
        device=args.device,
    )


def main() -> None:
    configure_logging()
    config = parse_args()
    results = evaluate_paired_dataset(config)
    print_results(results, config.input_dir)


if __name__ == "__main__":
    main()
