# Derived from https://github.com/MichalGeyer/pnp-diffusers/blob/main/pnp.py
# Derived from https://github.com/huggingface/diffusers
from __future__ import annotations

import argparse
import logging
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple, Union

import cv2
import einops
import numpy as np
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

import torch
import torch.nn as nn
import torchvision.transforms as transforms

from diffusers import DDIMScheduler, StableDiffusionPipeline
from transformers import logging as transformers_logging

from finetuned_vae.autoencoder import AutoencoderKL
from main_utils import (
    register_attention_feature_capture,
    register_attention_feature_injection,
    register_time,
    seed_everything,
)
from noise_init import adaptive_instance_normalization


transformers_logging.set_verbosity_error()

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "runwayml/stable-diffusion-v1-5"
VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class InferenceConfig:
    """Inference settings for zero-shot low-light enhancement."""

    checkpoint_path: str
    seed: int = 1
    target_avg: float = 30.0
    n_timesteps: int = 25
    img_dir_path: str = "./inputs"
    save_dir: str = "./outputs"
    scaled_save_dir: str = "./scaled"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    guidance_scale: float = 1.0
    prompt: str = ""
    negative_prompt: str = ""
    enable_xformers: bool = True

    def validated(self) -> "InferenceConfig":
        """Return a validated copy of the config."""
        checkpoint_path = str(Path(self.checkpoint_path).expanduser().resolve())
        img_dir_path = str(Path(self.img_dir_path).expanduser().resolve())
        save_dir = str(Path(self.save_dir).expanduser().resolve())
        scaled_save_dir = str(Path(self.scaled_save_dir).expanduser().resolve())

        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(
                f"Checkpoint file not found: {checkpoint_path}"
            )

        if not Path(img_dir_path).is_dir():
            raise NotADirectoryError(
                f"Input image directory not found: {img_dir_path}"
            )

        if self.n_timesteps <= 0:
            raise ValueError("`n_timesteps` must be a positive integer.")

        if self.target_avg <= 0:
            raise ValueError("`target_avg` must be greater than 0.")

        normalized_device = self.device.lower().strip()
        if normalized_device == "cuda" and not torch.cuda.is_available():
            LOGGER.warning(
                "CUDA was requested but is not available. Falling back to CPU."
            )
            normalized_device = "cpu"

        if self.guidance_scale != 1.0:
            LOGGER.warning(
                "`guidance_scale` is currently not used by this inference pipeline. "
                "The provided value (%s) will be ignored.",
                self.guidance_scale,
            )

        return InferenceConfig(
            checkpoint_path=checkpoint_path,
            seed=self.seed,
            target_avg=self.target_avg,
            n_timesteps=self.n_timesteps,
            img_dir_path=img_dir_path,
            save_dir=save_dir,
            scaled_save_dir=scaled_save_dir,
            device=normalized_device,
            guidance_scale=self.guidance_scale,
            prompt=self.prompt,
            negative_prompt=self.negative_prompt,
            enable_xformers=self.enable_xformers,
        )


class DiffusionPriorEnhancer(nn.Module):
    """Inference module for zero-shot low-light enhancement."""

    def __init__(self, config: InferenceConfig) -> None:
        super().__init__()
        self.config = config.validated()
        self.device = torch.device(self.config.device)
        self.weight_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.scale_factor = 0.18215

        self.pipeline = self._build_pipeline()
        self.vae = self.pipeline.vae
        self.tokenizer = self.pipeline.tokenizer
        self.text_encoder = self.pipeline.text_encoder
        self.unet = self.pipeline.unet

        self.scheduler = DDIMScheduler.from_pretrained(
            DEFAULT_MODEL_ID,
            subfolder="scheduler",
        )
        self.scheduler.set_timesteps(self.config.n_timesteps, device=self.device)

        self.autoencoder_hidden_states = None
        self.attention_feature_buffer: dict[tuple, torch.Tensor] = {}
        self.original_image_size: Optional[Tuple[int, int]] = None
        self.should_resize_output_back = False

        self._freeze_modules()

    def _autocast_context(self):
        """Return autocast on CUDA and no-op on CPU."""
        if self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float32)
        return nullcontext()

    def _build_pipeline(self) -> StableDiffusionPipeline:
        """Load Stable Diffusion and swap in the custom VAE."""
        custom_vae = self._load_custom_vae()

        LOGGER.info("Loading diffusion pipeline: %s", DEFAULT_MODEL_ID)
        pipeline = StableDiffusionPipeline.from_pretrained(
            DEFAULT_MODEL_ID,
            torch_dtype=self.weight_dtype,
        )
        pipeline = pipeline.to(self.device)
        pipeline.vae = custom_vae

        if self.config.enable_xformers and self.device.type == "cuda":
            try:
                pipeline.enable_xformers_memory_efficient_attention()
                LOGGER.info("Enabled xFormers memory-efficient attention.")
            except Exception as error:  # pragma: no cover - environment-dependent
                LOGGER.warning(
                    "Failed to enable xFormers memory-efficient attention: %s",
                    error,
                )

        return pipeline

    def _load_custom_vae(self) -> AutoencoderKL:
        """Load the custom VAE checkpoint for reconstruction."""
        checkpoint_path = self.config.checkpoint_path
        LOGGER.info("Loading custom VAE checkpoint: %s", checkpoint_path)

        vae = AutoencoderKL(load_checkpoint=False)
        vae.eval()

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if "state_dict" not in checkpoint:
            raise KeyError(
                f"Checkpoint does not contain a `state_dict` key: {checkpoint_path}"
            )

        raw_state_dict = checkpoint["state_dict"]
        cleaned_state_dict = {}

        for key, value in raw_state_dict.items():
            if key.startswith("my_vae."):
                cleaned_state_dict[key.replace("my_vae.", "", 1)] = value

        if not cleaned_state_dict:
            raise ValueError(
                "No VAE parameters with prefix `my_vae.` were found in the checkpoint. "
                "Please verify that the provided checkpoint is correct."
            )

        missing_keys, unexpected_keys = vae.load_state_dict(
            cleaned_state_dict,
            strict=False,
        )

        if unexpected_keys:
            LOGGER.warning("Unexpected VAE checkpoint keys: %s", unexpected_keys)
        if missing_keys:
            LOGGER.warning("Missing VAE checkpoint keys: %s", missing_keys)

        vae.to(self.device, dtype=self.weight_dtype)
        vae.requires_grad_(False)

        del checkpoint
        del raw_state_dict
        del cleaned_state_dict
        self._clear_cuda_cache()

        return vae

    def _freeze_modules(self) -> None:
        """Disable gradients for all inference modules."""
        for module in (self.vae, self.text_encoder, self.unet):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False

    def _clear_cuda_cache(self) -> None:
        """Clear cached GPU memory when using CUDA."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @staticmethod
    def _rounded_up_to_multiple(value: int, multiple: int) -> int:
        """Round a positive integer up to the nearest multiple."""
        if value <= 0:
            raise ValueError("Expected a positive integer.")
        return ((value + multiple - 1) // multiple) * multiple

    @staticmethod
    def _iter_image_paths(directory: Union[str, Path]) -> Iterator[Path]:
        """Yield supported image files in sorted order."""
        directory = Path(directory)
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in VALID_IMAGE_SUFFIXES:
                yield path

    @torch.no_grad()
    def _encode_text(self, prompt: str, negative_prompt: str) -> torch.Tensor:
        """Encode prompt and negative prompt into text embeddings."""
        prompt_tokens = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        negative_tokens = self.tokenizer(
            negative_prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        prompt_embeddings = self.text_encoder(
            prompt_tokens.input_ids.to(self.device)
        )[0]
        negative_embeddings = self.text_encoder(
            negative_tokens.input_ids.to(self.device)
        )[0]

        return torch.cat([negative_embeddings, prompt_embeddings], dim=0)

    @torch.no_grad()
    def _load_and_preprocess_image(
        self,
        image_path: Union[str, Path],
    ) -> Tuple[np.ndarray, torch.Tensor]:
        """Load an RGB image, resize to /8, and optionally brighten it."""
        image_path = Path(image_path)

        try:
            image = Image.open(image_path).convert("RGB")
        except UnidentifiedImageError as error:
            raise ValueError(f"Failed to read image file: {image_path}") from error

        original_width, original_height = image.size
        self.original_image_size = image.size

        resized_width = self._rounded_up_to_multiple(original_width, 8)
        resized_height = self._rounded_up_to_multiple(original_height, 8)

        self.should_resize_output_back = (
            resized_width != original_width or resized_height != original_height
        )

        if self.should_resize_output_back:
            image = image.resize((resized_width, resized_height), Image.LANCZOS)

        image_np = np.array(image)
        current_average = float(np.mean(image_np))

        if current_average > 0.0 and current_average < self.config.target_avg:
            scaling_factor = self.config.target_avg / current_average
            image_np = np.clip(image_np * scaling_factor, 0, 255).astype(np.uint8)

        image_tensor = transforms.ToTensor()(image_np).unsqueeze(0).to(
            self.device,
            dtype=torch.float32,
        )

        return image_np, image_tensor

    @torch.no_grad()
    def _encode_image(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Encode an image tensor into latent space."""
        with self._autocast_context():
            normalized = 2.0 * image_tensor - 1.0
            posterior = self.pipeline.vae.encode(normalized)
            self.autoencoder_hidden_states = posterior[1]
            latents = posterior[0].mean * self.scale_factor
        return latents

    @torch.no_grad()
    def _decode_latents(self, latents: torch.Tensor) -> np.ndarray:
        """Decode latents back into uint8 BGR images."""
        with self._autocast_context():
            latents = latents[0].unsqueeze(0)
            latents = latents / self.scale_factor

            decoded = self.pipeline.vae.decode(latents, self.autoencoder_hidden_states)
            decoded = (
                einops.rearrange(decoded, "b c h w -> b h w c") * 127.5 + 127.5
            )
            decoded = decoded.detach().cpu().numpy().clip(0, 255).astype(np.uint8)

        return decoded[..., ::-1]

    @torch.no_grad()
    def _random_latent(
        self,
        shape: Union[Tuple[int, ...], Sequence[int], torch.Size],
        generator: Optional[Union[list[torch.Generator], torch.Generator]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        layout: Optional[torch.layout] = None,
    ) -> torch.Tensor:
        """Generate random latent noise for one or more samples."""
        output_device = device or self.device
        dtype = dtype or torch.float32
        layout = layout or torch.strided
        shape = tuple(shape)
        batch_size = shape[0]

        if isinstance(generator, list):
            if len(generator) != batch_size:
                raise ValueError(
                    "When passing a generator list, its length must match batch size."
                )

            per_sample_shape = (1, *shape[1:])
            samples = [
                torch.randn(
                    per_sample_shape,
                    generator=sample_generator,
                    device=output_device,
                    dtype=dtype,
                    layout=layout,
                )
                for sample_generator in generator
            ]
            return torch.cat(samples, dim=0)

        return torch.randn(
            shape,
            generator=generator,
            device=output_device,
            dtype=dtype,
            layout=layout,
        )

    @torch.no_grad()
    def _invert_latents(
        self,
        latents: torch.Tensor,
        condition_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Run DDIM inversion and store the final noisy latent."""
        timesteps = list(reversed(self.scheduler.timesteps.tolist()))

        with self._autocast_context():
            for index, timestep_value in enumerate(
                tqdm(timesteps, desc="DDIM-Inversion")
            ):
                register_time(self.unet, int(timestep_value))

                timestep = torch.tensor(
                    timestep_value,
                    device=self.device,
                    dtype=self.scheduler.timesteps.dtype,
                )

                repeated_condition = condition_embeddings.repeat(
                    latents.shape[0],
                    1,
                    1,
                )

                alpha_t = self.scheduler.alphas_cumprod[timestep.long()]
                if index > 0:
                    previous_timestep_value = timesteps[index - 1]
                    alpha_prev = self.scheduler.alphas_cumprod[
                        torch.tensor(
                            previous_timestep_value,
                            device=self.device,
                            dtype=self.scheduler.timesteps.dtype,
                        ).long()
                    ]
                else:
                    alpha_prev = self.scheduler.final_alpha_cumprod

                mu_t = alpha_t.sqrt()
                mu_prev = alpha_prev.sqrt()
                sigma_t = (1.0 - alpha_t).sqrt()
                sigma_prev = (1.0 - alpha_prev).sqrt()

                noise_prediction = self.unet(
                    latents,
                    timestep,
                    encoder_hidden_states=repeated_condition,
                ).sample

                predicted_x0 = (latents - sigma_prev * noise_prediction) / mu_prev
                latents = mu_t * predicted_x0 + sigma_t * noise_prediction

        final_timestep = int(timesteps[-1])
        self.attention_feature_buffer[("noisy_latents", final_timestep)] = latents
        return latents

    @torch.no_grad()
    def _prepare_initial_sampling_latent(
        self,
        timestep: int,
        latent_shape: torch.Size,
    ) -> torch.Tensor:
        """Apply AdaIN to the stored inverted latent for sampling init."""
        latent_key = ("noisy_latents", timestep)
        if latent_key not in self.attention_feature_buffer:
            raise KeyError(
                f"Missing inverted latent in attention buffer for key: {latent_key}"
            )

        latent = self.attention_feature_buffer[latent_key]

        style_generator = torch.Generator(device=self.device.type).manual_seed(145)
        style_latent = self._random_latent(
            shape=latent_shape,
            generator=style_generator,
            device=self.device,
            dtype=torch.float32,
        )

        return adaptive_instance_normalization(latent, style_latent)

    @torch.no_grad()
    def _sample_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Run DDIM sampling with attention-based refinement."""
        text_embeddings = self._encode_text(
            self.config.prompt,
            self.config.negative_prompt,
        )
        unconditional_text_embedding = text_embeddings[0].unsqueeze(0)

        first_timestep = int(self.scheduler.timesteps[0].item())

        with self._autocast_context():
            for timestep in tqdm(self.scheduler.timesteps, desc="DDIM-Sampling"):
                timestep_value = int(timestep.item())
                register_time(self.unet, timestep_value)

                if timestep_value == first_timestep:
                    latent_input = self._prepare_initial_sampling_latent(
                        timestep=timestep_value,
                        latent_shape=torch.Size([1, 4, 64, 64]) #latents.shape,
                    )
                else:
                    latent_input = latents

                noise_prediction = self.unet(
                    latent_input,
                    timestep,
                    encoder_hidden_states=unconditional_text_embedding,
                )["sample"]

                latents = self.scheduler.step(
                    noise_prediction,
                    timestep,
                    latent_input,
                )["prev_sample"]

        return latents

    @torch.no_grad()
    def process(self, image_path: Union[str, Path]) -> np.ndarray:
        """Enhance a single image and return the resulting BGR uint8 image."""
        self.scheduler.set_timesteps(self.config.n_timesteps, device=self.device)
        self.attention_feature_buffer.clear()
        self.should_resize_output_back = False
        self.original_image_size = None

        _, image_tensor = self._load_and_preprocess_image(image_path)
        image_latents = self._encode_image(image_tensor)

        inversion_text_embeddings = self._encode_text("", "")[1].unsqueeze(0)

        register_attention_feature_capture(self, self.scheduler.timesteps)
        inverted_latents = self._invert_latents(
            image_latents,
            inversion_text_embeddings,
        )

        del image_tensor
        self._clear_cuda_cache()

        register_attention_feature_injection(self, self.scheduler.timesteps)
        sampled_latents = self._sample_latents(inverted_latents)

        output = self._decode_latents(sampled_latents)[0]

        if self.should_resize_output_back and self.original_image_size is not None:
            output = cv2.resize(output, self.original_image_size)

        self.attention_feature_buffer.clear()
        self._clear_cuda_cache()

        return output


def find_image_paths(directory: Union[str, Path]) -> list[Path]:
    """Collect supported image files from a directory."""
    return list(DiffusionPriorEnhancer._iter_image_paths(directory))


def save_output_image(
    output_dir: Union[str, Path],
    input_path: Union[str, Path],
    image: np.ndarray,
) -> Path:
    """Save an output image using the original filename."""
    output_dir = Path(output_dir)
    input_path = Path(input_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / input_path.name

    success = cv2.imwrite(str(output_path), image)
    if not success:
        raise IOError(f"Failed to save image to: {output_path}")

    return output_path


def scale_image_to_mean(image: np.ndarray, target_mean: float = 90.0) -> np.ndarray:
    """Return a brightness-scaled uint8 image whose mean approaches target_mean."""
    current_mean = float(np.mean(image))
    if current_mean <= 0.0:
        return image.copy()

    scaling_factor = target_mean / current_mean
    scaled_image = np.clip(image.astype(np.float32) * scaling_factor, 0, 255)
    return scaled_image.astype(np.uint8)


def load_input_image_for_saving(image_path: Union[str, Path]) -> np.ndarray:
    """Load an input image as uint8 BGR for OpenCV-based saving."""
    image_path = Path(image_path)

    try:
        image = Image.open(image_path).convert("RGB")
    except UnidentifiedImageError as error:
        raise ValueError(f"Failed to read image file: {image_path}") from error

    image_np = np.array(image, dtype=np.uint8)
    return image_np[..., ::-1]


def run_inference(config: InferenceConfig) -> None:
    """Run enhancement on all supported images in the input directory."""
    seed_everything(config.seed)
    model = DiffusionPriorEnhancer(config)

    image_paths = find_image_paths(config.img_dir_path)
    if not image_paths:
        LOGGER.warning("No supported images found in: %s", config.img_dir_path)
        return

    LOGGER.info("Found %d image(s) to process.", len(image_paths))

    for image_path in image_paths:
        start_time = time.time()
        LOGGER.info("Processing %s", image_path.name)

        try:
            output_image = model.process(image_path)
            output_path = save_output_image(config.save_dir, image_path, output_image)
            input_image = load_input_image_for_saving(image_path)
            scaled_output_image = scale_image_to_mean(input_image, target_mean=90.0)
            scaled_output_path = save_output_image(
                config.scaled_save_dir,
                image_path,
                scaled_output_image,
            )
        except Exception:
            LOGGER.exception("Failed to process image: %s", image_path)
            continue

        elapsed_time = time.time() - start_time
        LOGGER.info("Saved %s (%.2f s)", output_path, elapsed_time)
        LOGGER.info("Saved scaled image %s", scaled_output_path)


def parse_args() -> InferenceConfig:
    """Parse CLI arguments into an inference config."""
    parser = argparse.ArgumentParser(
        description="MR. Illuminate inference."
    )

    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=os.environ.get("CUSTOM_VAE_CHECKPOINT"),
        help=(
            "Path to the custom VAE checkpoint. "
            "Can also be set via CUSTOM_VAE_CHECKPOINT environment variable."
        ),
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--target_avg", type=float, default=30.0)
    parser.add_argument("--n_timesteps", type=int, default=25)
    parser.add_argument("--img_dir_path", type=str, default="./testset-small/input")
    parser.add_argument("--save_dir", type=str, default="./output/output")
    parser.add_argument("--scaled_save_dir", type=str, default="./output/input-scaled")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=("cuda", "cpu"),
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=1.0,
        help="Reserved for compatibility. Currently not used by this pipeline.",
    )
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--negative_prompt", type=str, default="")
    parser.add_argument(
        "--disable_xformers",
        action="store_true",
        help="Disable xFormers memory-efficient attention even if available.",
    )

    args = parser.parse_args()

    if not args.checkpoint_path:
        parser.error(
            "`--checkpoint_path` is required unless CUSTOM_VAE_CHECKPOINT is set."
        )

    return InferenceConfig(
        checkpoint_path=args.checkpoint_path,
        seed=args.seed,
        target_avg=args.target_avg,
        n_timesteps=args.n_timesteps,
        img_dir_path=args.img_dir_path,
        save_dir=args.save_dir,
        scaled_save_dir=args.scaled_save_dir,
        device=args.device,
        guidance_scale=args.guidance_scale,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        enable_xformers=not args.disable_xformers,
    )


def configure_logging() -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


if __name__ == "__main__":
    configure_logging()
    run_inference(parse_args())
