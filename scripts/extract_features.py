
"""Extract and save hyperspectral classification features."""

import argparse

from src.config import (
    load_config,
    resolve_path,
    create_output_directories
)

from src.dataset import SpectralWasteDataset
from src.spectral_features import SpectralFeatureExtractor


def main():

    parser = argparse.ArgumentParser(
        description="Extract class-level spectral features."
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Limit the number of images for testing."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file."
    )

    args = parser.parse_args()

    config = load_config(args.config)

    create_output_directories(config)

    dataset = SpectralWasteDataset(config)

    extractor = SpectralFeatureExtractor(dataset)

    max_images = (
        args.max_images
        if args.max_images is not None
        else config["spectral"]["max_images"]
    )

    if max_images is not None and max_images <= 0:
        parser.error("--max-images must be positive.")

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - FEATURE EXTRACTION")
    print("=" * 60)

    print("Spectral bands:", extractor.num_bands)
    print("Minimum pixels:", extractor.min_pixels)
    print("Mask erosion:", extractor.erosion_iterations)
    print("Maximum images:", max_images)

    features_df, errors_df = (
        extractor.build_feature_table(
            max_images=max_images
        )
    )

    print("\nFeature table shape:", features_df.shape)
    print("Extracted rows:", len(features_df))
    print("Errors:", len(errors_df))

    results_dir = resolve_path(
        config["paths"]["results"]
    )

    suffix = (
        f"_preview_{max_images}"
        if max_images is not None
        else ""
    )

    errors_path = (
        results_dir / f"extraction_errors{suffix}.csv"
    )

    errors_df.to_csv(errors_path, index=False)

    if features_df.empty:
        raise RuntimeError(
            "No spectral features were extracted. "
            f"Check {errors_path}"
        )

    print("\nClass distribution:")
    print(features_df["class_name"].value_counts())

    print("\nOriginal split distribution:")
    print(features_df["split"].value_counts())

    print("\nFeature preview:")
    print(features_df.iloc[:, :10].head())

    features_path = (
        results_dir / f"spectral_features{suffix}.csv"
    )

    features_df.to_csv(
        features_path,
        index=False
    )

    print("\nSaved features:", features_path)
    print("Saved error log:", errors_path)

    print("\nFeature extraction completed!")


if __name__ == "__main__":
    main()
