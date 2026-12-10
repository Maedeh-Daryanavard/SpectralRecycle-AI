
"""Command-line material inference without ground-truth masks."""

import argparse
import json
import time

from pathlib import Path

import numpy as np
import tifffile

from PIL import Image

from src.config import load_config
from src.inference import SpectralRecyclePredictor
from src.visualization import (
    colorize_mask,
    create_segmentation_overlay
)


def main():

    parser = argparse.ArgumentParser(
        description="SpectralRecycle AI inference"
    )

    parser.add_argument(
        "--mode",
        choices=["rgb", "spectral", "fusion"],
        default="fusion"
    )

    parser.add_argument(
        "--rgb",
        type=str
    )

    parser.add_argument(
        "--hsi",
        type=str
    )

    parser.add_argument(
        "--spectrum",
        type=str
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None
    )

    parser.add_argument(
        "--output",
        type=str,
        default="results/predictions"
    )

    args = parser.parse_args()

    if args.mode == "rgb" and not args.rgb:
        parser.error("--rgb is required.")

    if args.mode == "spectral" and not args.spectrum:
        parser.error("--spectrum is required.")

    if args.mode == "fusion" and not (
        args.rgb and args.hsi
    ):
        parser.error(
            "--rgb and --hsi are required."
        )

    config = load_config(args.config)

    output_dir = Path(args.output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    predictor = SpectralRecyclePredictor(
        config,
        mode=args.mode
    )

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - INFERENCE")
    print("=" * 60)

    print("Mode:", args.mode)
    print("Device:", predictor.device)

    if args.mode == "spectral":

        spectrum = np.load(
            args.spectrum,
            allow_pickle=False
        )

        result = predictor.predict_spectrum(
            spectrum
        )

        print(
            "Predicted material:",
            result["class_name"]
        )

        summary = result

    else:

        start = time.perf_counter()

        with Image.open(args.rgb) as file:

            image = file.convert("RGB")

        if args.mode == "fusion":

            cube = tifffile.imread(
                args.hsi
            )

            result = predictor.predict_fusion(
                image,
                cube
            )

        else:

            result = predictor.predict_rgb(
                image
            )

        input_to_prediction_ms = (
            time.perf_counter() - start
        ) * 1000

        mask = result["mask"]

        Image.fromarray(
            mask.astype(np.uint8)
        ).save(
            output_dir / "prediction_mask.png"
        )

        Image.fromarray(
            colorize_mask(mask)
        ).save(
            output_dir / "prediction_color.png"
        )

        overlay = create_segmentation_overlay(
            result["image"],
            mask
        )

        Image.fromarray(
            (overlay * 255).astype(np.uint8)
        ).save(
            output_dir / "prediction_overlay.png"
        )

        summary = {
            "mode": args.mode,

            "device": str(predictor.device),

            "processing_latency_ms": result[
                "latency_ms"
            ],

            "file_loading_and_prediction_ms": (
                input_to_prediction_ms
            ),

            "materials": predictor.summarize_mask(
                mask
            )
        }

        if args.mode == "fusion":

            Image.fromarray(
                colorize_mask(
                    result["rgb_mask"]
                )
            ).save(
                output_dir / "rgb_prediction.png"
            )

            summary.update({
                "spectral_bands": len(
                    predictor.band_indices
                ),

                "changed_pixels": result[
                    "changed_pixels"
                ],

                "erosion": result["erosion"],

                "margin": result["margin"],

                "regions": result["regions"]
            })

        print("\nDetected material distribution:")

        for material in summary["materials"]:

            print(
                f"{material['class_name']:15s}"
                f"{material['percentage']:8.2f}%"
            )

        print(
            "\nProcessing latency (ms):",
            round(result["latency_ms"], 2)
        )

        print(
            "File loading and prediction (ms):",
            round(input_to_prediction_ms, 2)
        )

    with (
        output_dir / "prediction_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nResults saved to:", output_dir.resolve())

    print("Inference completed successfully!")


if __name__ == "__main__":
    main()
