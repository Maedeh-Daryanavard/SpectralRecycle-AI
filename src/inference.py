
"""Unified inference pipeline for SpectralRecycle AI."""

import json
import time

import joblib
import numpy as np
import torch

from PIL import Image

from src.config import resolve_path
from src.rgb_unet import LightweightUNet
from src.segmentation_training import get_device
from src.multimodal_fusion import RegionSpectralFusion


class SpectralRecyclePredictor:
    """RGB, spectral and multimodal material inference."""

    CLASS_NAMES = {
        0: "background",
        1: "film",
        2: "basket",
        3: "cardboard",
        4: "video_tape",
        5: "filament",
        6: "bag"
    }

    def __init__(self, config, mode="fusion"):

        if mode not in ["rgb", "spectral", "fusion"]:
            raise ValueError(f"Invalid mode: {mode}")

        self.config = config
        self.mode = mode

        self.device = get_device(
            config["segmentation"]["device"]
        )

        self.image_size = config[
            "segmentation"
        ]["image_size"]

        self.models_dir = resolve_path(
            config["paths"]["models"]
        )

        self.results_dir = resolve_path(
            config["paths"]["results"]
        )

        self.rgb_model = None
        self.spectral_artifact = None
        self.fusion = None

        if mode in ["rgb", "fusion"]:
            self.load_rgb_model()

        if mode in ["spectral", "fusion"]:
            self.load_spectral_model()

        if mode == "fusion":
            self.load_fusion_settings()

    def load_rgb_model(self):

        checkpoint = torch.load(
            self.models_dir / "best_rgb_unet.pt",
            map_location=self.device,
            weights_only=True
        )

        if checkpoint["image_size"] != self.image_size:
            raise ValueError("Image size mismatch.")

        self.rgb_model = LightweightUNet(
            **checkpoint["model_config"]
        ).to(self.device)

        self.rgb_model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.rgb_model.eval()

    def load_spectral_model(self):

        num_bands = self.config[
            "fusion"
        ]["selected_bands"]

        self.spectral_artifact = joblib.load(
            self.models_dir
            / f"spectral_svm_{num_bands}_bands.joblib"
        )

        self.band_indices = np.asarray(
            self.spectral_artifact["band_indices"],
            dtype=np.int64
        )

    def load_fusion_settings(self):

        with (
            self.results_dir
            / "fusion_selection_metadata.json"
        ).open("r", encoding="utf-8") as file:

            selection = json.load(file)

        if selection["selection_split"] != "validation":
            raise ValueError("Invalid selection metadata.")

        if selection["selected_method"] != "rgb_hsi_fusion":
            raise ValueError("Fusion was not selected.")

        if selection["spectral_bands"] != len(
            self.band_indices
        ):
            raise ValueError("Band count mismatch.")

        self.erosion = int(
            selection["best_erosion"]
        )

        self.margin = float(
            selection["best_margin"]
        )

        self.fusion = RegionSpectralFusion(
            self.spectral_artifact,
            self.config
        )

    def synchronize(self):

        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def prepare_rgb(self, image):

        if not isinstance(image, Image.Image):

            image = Image.fromarray(
                np.asarray(image, dtype=np.uint8)
            )

        image = image.convert("RGB")

        image = image.resize(
            (self.image_size, self.image_size),
            resample=Image.Resampling.BILINEAR
        )

        rgb = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        tensor = torch.from_numpy(
            np.ascontiguousarray(
                rgb.transpose(2, 0, 1)
            )
        ).unsqueeze(0)

        return rgb, tensor.to(self.device)

    @torch.inference_mode()
    def predict_rgb(self, image):

        if self.rgb_model is None:
            raise RuntimeError("RGB model not loaded.")

        self.synchronize()
        start = time.perf_counter()

        rgb, tensor = self.prepare_rgb(image)

        logits = self.rgb_model(tensor)

        mask = (
            logits.argmax(dim=1)
            .squeeze(0)
            .cpu()
            .numpy()
        )

        self.synchronize()

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        return {
            "image": rgb,
            "mask": mask,
            "latency_ms": elapsed
        }

    def predict_spectrum(self, spectrum):

        if self.spectral_artifact is None:
            raise RuntimeError("Spectral model not loaded.")

        spectrum = np.asarray(
            spectrum,
            dtype=np.float64
        )

        if spectrum.ndim != 1:
            raise ValueError(
                "Expected a one-dimensional spectrum."
            )

        original_bands = self.spectral_artifact[
            "original_num_bands"
        ]

        if len(spectrum) == original_bands:

            spectrum = spectrum[
                self.band_indices
            ]

        elif len(spectrum) != len(self.band_indices):

            raise ValueError(
                "Invalid number of spectral bands."
            )

        if not np.isfinite(spectrum).all():
            raise ValueError("Invalid spectral values.")

        start = time.perf_counter()

        prediction = int(
            self.spectral_artifact["model"]
            .predict(spectrum.reshape(1, -1))[0]
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        return {
            "class_id": prediction,
            "class_name": self.CLASS_NAMES[prediction],
            "num_bands": len(spectrum),
            "latency_ms": elapsed
        }

    def predict_fusion(self, image, cube):

        if self.fusion is None:
            raise RuntimeError("Fusion model not loaded.")

        image_array = np.asarray(image)

        if image_array.shape[:2] != (
            self.image_size,
            self.image_size
        ):
            raise ValueError(
                "Fusion requires RGB input in the "
                "expected HSI coordinate grid."
            )

        self.synchronize()
        start = time.perf_counter()

        rgb_result = self.predict_rgb(image)

        refined_mask, records = self.fusion.refine(
            rgb_result["mask"],
            cube,
            erosion_iterations=self.erosion,
            min_margin=self.margin
        )

        self.synchronize()

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        changed_pixels = int(
            np.count_nonzero(
                refined_mask != rgb_result["mask"]
            )
        )

        return {
            "image": rgb_result["image"],
            "rgb_mask": rgb_result["mask"],
            "mask": refined_mask,
            "regions": records,
            "changed_pixels": changed_pixels,
            "latency_ms": elapsed,
            "rgb_latency_ms": rgb_result["latency_ms"],
            "erosion": self.erosion,
            "margin": self.margin
        }

    def summarize_mask(self, mask):

        class_ids, counts = np.unique(
            mask,
            return_counts=True
        )

        total_pixels = mask.size

        return [
            {
                "class_id": int(class_id),
                "class_name": self.CLASS_NAMES[int(class_id)],
                "pixels": int(count),
                "percentage": float(
                    count / total_pixels * 100
                )
            }
            for class_id, count in zip(
                class_ids,
                counts
            )
        ]
