
"""Region-level RGB-HSI fusion for material segmentation."""

import numpy as np

from scipy.ndimage import (
    label,
    binary_erosion,
    generate_binary_structure
)

from src.preprocessing import cube_to_hwc


class RegionSpectralFusion:
    """Refine RGB segmentation using spectral classification."""

    def __init__(
        self,
        spectral_artifact,
        config
    ):

        self.config = config["fusion"]

        self.model = spectral_artifact["model"]

        self.band_indices = np.asarray(
            spectral_artifact["band_indices"],
            dtype=np.int64
        )

        self.original_num_bands = int(
            spectral_artifact["original_num_bands"]
        )

        self.num_bands = len(self.band_indices)

        self.class_ids = np.asarray(
            spectral_artifact["class_ids"],
            dtype=np.int64
        )

        self.min_region_pixels = (
            self.config["min_region_pixels"]
        )

        self.min_core_pixels = (
            self.config["min_core_pixels"]
        )

        self.protected_classes = set(
            self.config.get("protected_classes", [])
        )

        connectivity = self.config["connectivity"]

        if connectivity not in [4, 8]:

            raise ValueError(
                "Connectivity must be 4 or 8."
            )

        self.structure = generate_binary_structure(
            2,
            2 if connectivity == 8 else 1
        )

        if self.num_bands != self.config["selected_bands"]:

            raise ValueError(
                "Spectral artifact band count mismatch."
            )

    def prepare_cube(self, cube):

        cube = cube_to_hwc(
            cube,
            num_bands=self.original_num_bands
        )

        return cube[:, :, self.band_indices]

    def extract_regions(self, rgb_mask):

        regions = []

        for class_id in np.unique(rgb_mask):

            class_id = int(class_id)

            if class_id == 0:
                continue

            if class_id not in self.class_ids:
                continue

            if class_id in self.protected_classes:
                continue

            components, num_components = label(
                rgb_mask == class_id,
                structure=self.structure
            )

            for component_id in range(
                1,
                num_components + 1
            ):

                region_mask = (
                    components == component_id
                )

                num_pixels = int(
                    region_mask.sum()
                )

                if num_pixels < self.min_region_pixels:
                    continue

                regions.append({
                    "rgb_class": class_id,
                    "region_mask": region_mask,
                    "num_pixels": num_pixels
                })

        return regions

    def extract_region_spectrum(
        self,
        cube,
        region_mask,
        erosion_iterations
    ):

        if erosion_iterations < 0:

            raise ValueError(
                "Erosion iterations must be non-negative."
            )

        if erosion_iterations > 0:

            core_mask = binary_erosion(
                region_mask,
                iterations=erosion_iterations
            )

        else:

            core_mask = region_mask.copy()

        if core_mask.sum() < self.min_core_pixels:

            return None, int(core_mask.sum())

        pixels = cube[core_mask].astype(
            np.float32
        )

        valid = np.isfinite(pixels).all(axis=1)

        pixels = pixels[valid]

        if len(pixels) < self.min_core_pixels:

            return None, len(pixels)

        spectrum = pixels.mean(axis=0)

        return spectrum, len(pixels)

    def predict_spectrum(self, spectrum):

        X = np.asarray(
            spectrum,
            dtype=np.float64
        ).reshape(1, -1)

        prediction = int(
            self.model.predict(X)[0]
        )

        scores = np.asarray(
            self.model.decision_function(X)
        ).reshape(-1)

        classes = np.asarray(
            self.model.classes_
        )

        if len(scores) != len(classes):

            raise ValueError(
                "Expected multiclass OVR decision scores."
            )

        predicted_position = np.where(
            classes == prediction
        )[0][0]

        predicted_score = scores[
            predicted_position
        ]

        other_scores = np.delete(
            scores,
            predicted_position
        )

        margin = float(
            predicted_score - other_scores.max()
        )

        return prediction, margin

    def refine(
        self,
        rgb_mask,
        cube,
        erosion_iterations=2,
        min_margin=0.5
    ):

        rgb_mask = np.asarray(
            rgb_mask,
            dtype=np.int64
        )

        cube = self.prepare_cube(cube)

        if cube.shape[:2] != rgb_mask.shape:

            raise ValueError(
                "RGB mask and HSI spatial dimensions differ."
            )

        refined_mask = rgb_mask.copy()

        regions = self.extract_regions(
            rgb_mask
        )

        region_records = []

        for region_id, region in enumerate(regions):

            rgb_class = region["rgb_class"]

            region_mask = region["region_mask"]

            spectrum, core_pixels = (
                self.extract_region_spectrum(
                    cube,
                    region_mask,
                    erosion_iterations
                )
            )

            record = {
                "region_id": region_id,
                "rgb_class": rgb_class,
                "region_pixels": region["num_pixels"],
                "core_pixels": core_pixels,
                "spectral_class": None,
                "decision_margin": None,
                "final_class": rgb_class,
                "changed": False
            }

            if spectrum is None:

                record["status"] = (
                    "insufficient_core_pixels"
                )

                region_records.append(record)

                continue

            spectral_class, margin = (
                self.predict_spectrum(spectrum)
            )

            record["spectral_class"] = spectral_class

            record["decision_margin"] = margin

            if spectral_class == rgb_class:

                record["status"] = "agreement"

            elif margin >= min_margin:

                refined_mask[region_mask] = (
                    spectral_class
                )

                record["final_class"] = spectral_class

                record["changed"] = True

                record["status"] = "spectral_override"

            else:

                record["status"] = "rgb_preserved"

            region_records.append(record)

        return refined_mask, region_records
