
"""Prepare sequence-disjoint spectral classification splits."""

import argparse
import json

import pandas as pd

from src.config import (
    load_config,
    resolve_path,
    create_output_directories
)

from src.splitting import SequenceDisjointSplitter


def main():

    parser = argparse.ArgumentParser(
        description="Prepare sequence-disjoint splits."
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

    features_path = (
        results_dir / "spectral_features.csv"
    )

    if not features_path.is_file():
        raise FileNotFoundError(
            "Run feature extraction first: "
            "python -m scripts.extract_features"
        )

    features_df = pd.read_csv(features_path)

    expected_classes = set(
        range(config["dataset"]["num_classes"])
    ) - {config["dataset"]["background_id"]}

    observed_classes = set(features_df["class_id"])

    if observed_classes != expected_classes:
        raise ValueError(
            f"Expected classes: {expected_classes}; "
            f"observed classes: {observed_classes}"
        )

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - DATA SPLITTING")
    print("=" * 60)

    print("\nFeature table:", features_df.shape)

    print(
        "Total sequences:",
        features_df["sequence_id"].nunique()
    )

    print("\nOriginal class distribution:")
    print(features_df["class_name"].value_counts())

    split_config = config["split"]

    splitter = SequenceDisjointSplitter(
        train_ratio=split_config["train_ratio"],
        val_ratio=split_config["val_ratio"],
        test_ratio=split_config["test_ratio"],
        search_seeds=split_config["search_seeds"],
        rare_class_ids=split_config["rare_class_ids"]
    )

    train_idx, val_idx, test_idx = splitter.split(
        features_df
    )

    split_df = splitter.assign_splits(
        features_df,
        train_idx,
        val_idx,
        test_idx
    )

    class_distribution, sequence_distribution = (
        splitter.summarize(split_df)
    )

    print("\nBest seed:", splitter.best_seed)

    print(
        "Split quality score:",
        round(splitter.best_score, 4)
    )

    print("\nSample distribution:")

    for name in ["train", "validation", "test"]:

        count = int((split_df["split"] == name).sum())

        ratio = 100 * count / len(split_df)

        print(f"{name:12s}: {count:4d} ({ratio:.2f}%)")

    print("\nClass distribution:")
    print(class_distribution)

    print("\nSequence distribution:")
    print(sequence_distribution)

    output_path = (
        results_dir / "spectral_features_split.csv"
    )

    split_df.to_csv(output_path, index=False)

    # Save the sequence assignments for reproducibility.
    sequence_assignments = {}

    for name in ["train", "validation", "test"]:

        sequences = (
            split_df.loc[
                split_df["split"] == name,
                "sequence_id"
            ]
            .unique()
            .tolist()
        )

        sequence_assignments[name] = sorted(
            str(s) for s in sequences
        )

    metadata = {
        "best_seed": int(splitter.best_seed),
        "best_score": float(splitter.best_score),
        "total_samples": len(split_df),
        "total_sequences": int(
            split_df["sequence_id"].nunique()
        ),
        "sample_counts": {
            name: int(count)
            for name, count in
            split_df["split"].value_counts().items()
        },
        "sequence_assignments": sequence_assignments,
        "sequence_overlap": False
    }

    metadata_path = (
        results_dir / "split_metadata.json"
    )

    with metadata_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    distribution_path = (
        results_dir / "class_distribution.csv"
    )

    class_distribution.to_csv(distribution_path)

    print("\nNo sequence overlap confirmed.")

    print("\nSaved feature table:", output_path)
    print("Saved split metadata:", metadata_path)
    print("Saved class distribution:", distribution_path)

    print("\nData splitting completed successfully!")


if __name__ == "__main__":
    main()
