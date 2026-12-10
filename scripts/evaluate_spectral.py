
"""Final held-out evaluation of spectral classification models."""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from src.config import (
    load_config,
    resolve_path,
    create_output_directories
)

from src.evaluation import (
    evaluate_classifier,
    get_classification_report,
    get_confusion_matrix,
    print_metrics
)

from src.visualization import (
    plot_confusion_matrix,
    plot_final_comparison
)


def benchmark_inference(
    model,
    X,
    repeats=30,
    warmup=5
):
    """Measure batch inference latency on the current CPU."""

    for _ in range(warmup):
        model.predict(X)

    durations = []

    for _ in range(repeats):

        start = time.perf_counter()

        model.predict(X)

        elapsed = time.perf_counter() - start

        durations.append(elapsed)

    durations = np.asarray(durations)

    median_seconds = float(np.median(durations))

    return {
        "batch_latency_ms": median_seconds * 1000,

        "amortized_ms_per_sample": (
            median_seconds * 1000 / len(X)
        ),

        "samples_per_second": (
            len(X) / median_seconds
        ),

        "latency_std_ms": float(
            durations.std() * 1000
        )
    }


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate final spectral models."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None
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

    df = pd.read_csv(
        results_dir / "spectral_features_split.csv"
    )

    num_bands = config["dataset"][
        "num_spectral_bands"
    ]

    selected_bands = config["band_selection"][
        "selected_bands"
    ]

    feature_columns = [
        f"band_{i}"
        for i in range(num_bands)
    ]

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]
    test_df = df[df["split"] == "test"]

    # Verify sequence independence.
    train_groups = set(train_df["sequence_id"])
    val_groups = set(val_df["sequence_id"])
    test_groups = set(test_df["sequence_id"])

    if (
        train_groups & val_groups
        or train_groups & test_groups
        or val_groups & test_groups
    ):

        raise ValueError("Sequence leakage detected.")

    X_test = test_df[
        feature_columns
    ].to_numpy(dtype=np.float64)

    y_test = test_df[
        "class_id"
    ].to_numpy(dtype=int)

    class_ids = sorted(
        train_df["class_id"].unique().tolist()
    )

    class_mapping = (
        train_df[["class_id", "class_name"]]
        .drop_duplicates()
        .set_index("class_id")["class_name"]
        .to_dict()
    )

    class_names = [
        class_mapping[cid]
        for cid in class_ids
    ]

    if not np.isfinite(X_test).all():
        raise ValueError("Invalid test features.")

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - FINAL TEST EVALUATION")
    print("=" * 60)

    print("Test samples:", len(test_df))
    print("Test sequences:", len(test_groups))
    print("Baseline bands:", num_bands)
    print("Optimized bands:", selected_bands)

    configurations = [
        ("baseline", num_bands),
        ("optimized", selected_bands)
    ]

    records = []

    prediction_table = test_df[
        [
            "sample_id",
            "sequence_id",
            "class_id",
            "class_name"
        ]
    ].copy()

    prediction_table = prediction_table.rename(
        columns={
            "class_id": "true_class_id",
            "class_name": "true_class_name"
        }
    )

    for model_name, k in configurations:

        print("\n" + "-" * 60)
        print(f"{model_name.upper()} MODEL: {k} BANDS")
        print("-" * 60)

        model_path = (
            models_dir / f"spectral_svm_{k}_bands.joblib"
        )

        artifact = joblib.load(model_path)

        model = artifact["model"]

        band_indices = np.asarray(
            artifact["band_indices"],
            dtype=int
        )

        if len(band_indices) != k:
            raise ValueError("Incorrect band count.")

        X_test_k = X_test[:, band_indices]

        predictions = model.predict(X_test_k)

        metrics = evaluate_classifier(
            y_test,
            predictions,
            class_ids
        )

        print_metrics(metrics)

        report = get_classification_report(
            y_test,
            predictions,
            class_ids,
            class_names
        )

        pd.DataFrame(report).transpose().to_csv(
            results_dir / f"{model_name}_test_report.csv"
        )

        cm = get_confusion_matrix(
            y_test,
            predictions,
            class_ids
        )

        pd.DataFrame(
            cm,
            index=class_names,
            columns=class_names
        ).to_csv(
            results_dir
            / f"{model_name}_test_confusion.csv"
        )

        plot_confusion_matrix(
            cm,
            class_names,
            assets_dir
            / f"{model_name}_test_confusion.png",
            title=f"Test Confusion Matrix - {k} Bands"
        )

        timing = benchmark_inference(
            model,
            X_test_k
        )

        model_size_kb = (
            model_path.stat().st_size / 1024
        )

        print("\nComputational performance:")

        print(
            "Batch latency (ms):",
            round(timing["batch_latency_ms"], 4)
        )

        print(
            "Amortized ms/sample:",
            round(
                timing["amortized_ms_per_sample"],
                4
            )
        )

        print(
            "Samples per second:",
            round(timing["samples_per_second"], 2)
        )

        print(
            "Model artifact size (KiB):",
            round(model_size_kb, 2)
        )

        records.append({
            "model": model_name,
            "num_bands": k,

            "feature_reduction_percent": (
                100 * (1 - k / num_bands)
            ),

            **metrics,
            **timing,

            "model_size_kb": model_size_kb
        })

        prediction_table[
            f"{model_name}_prediction"
        ] = predictions

        prediction_table[
            f"{model_name}_predicted_class"
        ] = [
            class_mapping[int(cid)]
            for cid in predictions
        ]

    comparison = pd.DataFrame(records)
    plot_final_comparison(
    comparison,
    assets_dir / "final_test_comparison.png"
)

    comparison.to_csv(
        results_dir / "final_test_comparison.csv",
        index=False
    )

    prediction_table.to_csv(
        results_dir / "final_test_predictions.csv",
        index=False
    )

    baseline = comparison.iloc[0]
    optimized = comparison.iloc[1]

    speedup = (
        baseline["batch_latency_ms"]
        / optimized["batch_latency_ms"]
    )

    size_reduction = 100 * (
        1 - optimized["model_size_kb"]
        / baseline["model_size_kb"]
    )

    summary = {
        "test_samples": len(test_df),
        "test_sequences": len(test_groups),

        "baseline_bands": num_bands,
        "optimized_bands": selected_bands,

        "feature_reduction_percent": float(
            optimized["feature_reduction_percent"]
        ),

        "macro_f1_change": float(
            optimized["macro_f1"]
            - baseline["macro_f1"]
        ),

        "inference_speedup": float(speedup),

        "model_size_reduction_percent": float(
            size_reduction
        ),

        "test_evaluated": True
    }

    with (
        results_dir / "final_test_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("FINAL TEST COMPARISON")
    print("=" * 60)

    columns = [
        "model",
        "num_bands",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "batch_latency_ms",
        "model_size_kb"
    ]

    print(
        comparison[columns]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nFeature reduction:",
        f"{summary['feature_reduction_percent']:.2f}%"
    )

    print(
        "Macro F1 change:",
        f"{summary['macro_f1_change']:+.4f}"
    )

    print(
        "Measured inference speedup:",
        f"{speedup:.2f}x"
    )

    print(
        "Model size reduction:",
        f"{size_reduction:.2f}%"
    )

    print("\nFinal test evaluation completed!")


if __name__ == "__main__":
    main()
