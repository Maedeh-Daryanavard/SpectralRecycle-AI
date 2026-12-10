
"""Optimize spectral band selection and benchmark reduced models."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from src.config import (
    load_config,
    resolve_path,
    create_output_directories
)

from src.band_selection import (
    SpectralBandSelector,
    SpectralBandBenchmark
)

from src.visualization import (
    plot_band_importance,
    plot_band_performance,
    plot_selected_bands
)


def main():

    parser = argparse.ArgumentParser(
        description="Optimize spectral band selection."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None
    )

    parser.add_argument(
        "--skip-permutation",
        action="store_true",
        help="Skip permutation importance analysis."
    )

    args = parser.parse_args()

    config = load_config(args.config)

    create_output_directories(config)

    results_dir = resolve_path(
        config["paths"]["results"]
    )

    models_dir = resolve_path(
        config["paths"]["models"]
    )

    assets_dir = resolve_path(
        config["paths"]["assets"]
    )

    features_path = (
        results_dir / "spectral_features_split.csv"
    )

    if not features_path.is_file():
        raise FileNotFoundError(
            "Run python -m scripts.prepare_splits first."
        )

    df = pd.read_csv(features_path)

    num_bands = config["dataset"][
        "num_spectral_bands"
    ]

    feature_columns = [
        f"band_{i}"
        for i in range(num_bands)
    ]

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]

    X_train = train_df[
        feature_columns
    ].to_numpy(dtype=np.float64)

    X_val = val_df[
        feature_columns
    ].to_numpy(dtype=np.float64)

    y_train = train_df[
        "class_id"
    ].to_numpy(dtype=int)

    y_val = val_df[
        "class_id"
    ].to_numpy(dtype=int)

    class_ids = sorted(np.unique(y_train).tolist())

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - BAND OPTIMIZATION")
    print("=" * 60)

    print("Training samples:", len(train_df))
    print("Validation samples:", len(val_df))
    print("Original spectral bands:", num_bands)

    print("\nTraining Random Forest band selector...")

    selector = SpectralBandSelector(config)

    selector.fit(X_train, y_train)

    print("\nTop 10 informative bands:")

    print(
        selector.importance_df.head(10)
        .to_string(index=False)
    )

    if (
        config["band_selection"]["permutation"]["enabled"]
        and not args.skip_permutation
    ):

        print("\nCalculating permutation importance...")

        selector.calculate_permutation_importance(
            X_val,
            y_val
        )

    importance_path = (
        results_dir / "spectral_band_importance.csv"
    )

    selector.importance_df.to_csv(
        importance_path,
        index=False
    )

    benchmark = SpectralBandBenchmark(
        config,
        selector
    )

    results = benchmark.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        class_ids
    )

    results.to_csv(
        results_dir / "band_optimization_results.csv",
        index=False
    )

    summary = benchmark.summarize(results)

    summary.to_csv(
        results_dir / "band_optimization_summary.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("BAND OPTIMIZATION SUMMARY")
    print("=" * 60)

    display_columns = [
        "num_bands",
        "reduction_percent",
        "C",
        "accuracy",
        "balanced_accuracy",
        "macro_f1"
    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    best_row = summary.loc[
        summary["macro_f1"].idxmax()
    ]

    best_k = int(best_row["num_bands"])

    selected_k = config["band_selection"][
        "selected_bands"
    ]

    selected_indices = benchmark.best_indices[
        selected_k
    ]

    print("\nHighest validation Macro F1:")

    print("Number of bands:", best_k)

    print(
        "Macro F1:",
        round(float(best_row["macro_f1"]), 4)
    )

    print("\nConfigured compact model:")

    print("Selected bands:", selected_k)

    print(
        "Feature reduction:",
        f"{100 * (1 - selected_k / num_bands):.2f}%"
    )

    print("\nSelected band indices:")

    print(selected_indices.tolist())

    # Save the best model for each band count.
    for k, model in benchmark.best_models.items():

        artifact = {
            "model": model,
            "band_indices": (
                benchmark.best_indices[k].tolist()
            ),
            "num_bands": k,
            "original_num_bands": num_bands,
            "parameters": benchmark.best_parameters[k],
            "class_ids": class_ids
        }

        joblib.dump(
            artifact,
            models_dir / f"spectral_svm_{k}_bands.joblib"
        )

    metadata = {
        "original_num_bands": num_bands,
        "highest_validation_f1_bands": best_k,
        "configured_compact_bands": selected_k,
        "selected_band_indices": selected_indices.tolist(),
        "feature_reduction_percent": (
            100 * (1 - selected_k / num_bands)
        ),
        "ranking_method": "random_forest",
        "ranking_data": "training_only",
        "test_evaluated": False
    }

    with (
        results_dir / "band_selection_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(metadata, file, indent=4)

    print("\nGenerating visualization assets...")

    plot_band_importance(
        selector.importance_df,
        assets_dir / "spectral_band_importance.png"
    )

    plot_band_performance(
        summary,
        assets_dir / "band_performance_comparison.png"
    )

    plot_selected_bands(
        selector.importance_df,
        selected_indices,
        assets_dir / "selected_spectral_bands.png"
    )

    print("\nBand optimization completed successfully!")

    print("Test set remains reserved.")


if __name__ == "__main__":
    main()
