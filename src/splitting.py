
"""Sequence-disjoint dataset splitting utilities."""

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


class SequenceDisjointSplitter:
    """Search for balanced, sequence-independent splits."""

    def __init__(
        self,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        search_seeds=200,
        rare_class_ids=(3, 5)
    ):

        if not np.isclose(
            train_ratio + val_ratio + test_ratio, 1.0
        ):
            raise ValueError("Split ratios must sum to 1.")

        if min(train_ratio, val_ratio, test_ratio) <= 0:
            raise ValueError("Split ratios must be positive.")

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.search_seeds = search_seeds
        self.rare_class_ids = rare_class_ids

        self.best_seed = None
        self.best_score = None

    def split(self, features_df):
        """Find a balanced sequence-disjoint split."""

        if features_df.empty:
            raise ValueError("Feature dataset is empty.")

        if features_df["sequence_id"].isna().any():
            raise ValueError("Missing sequence IDs.")

        groups = features_df["sequence_id"].to_numpy()
        y = features_df["class_id"].to_numpy()

        class_ids = np.array(sorted(np.unique(y)))

        global_distribution = np.array([
            np.mean(y == cid)
            for cid in class_ids
        ])

        rare_positions = [
            i for i, cid in enumerate(class_ids)
            if cid in self.rare_class_ids
        ]

        best_score = -np.inf
        best_split = None

        for seed in range(self.search_seeds):

            outer = GroupShuffleSplit(
                n_splits=1,
                train_size=self.train_ratio,
                random_state=seed
            )

            try:

                tr_idx, temp_idx = next(
                    outer.split(features_df, y, groups)
                )

                inner = GroupShuffleSplit(
                    n_splits=1,
                    train_size=(
                        self.val_ratio
                        / (self.val_ratio + self.test_ratio)
                    ),
                    random_state=seed + 1000
                )

                val_rel, test_rel = next(
                    inner.split(
                        features_df.iloc[temp_idx],
                        y[temp_idx],
                        groups[temp_idx]
                    )
                )

            except ValueError:
                continue

            va_idx = temp_idx[val_rel]
            te_idx = temp_idx[test_rel]

            counts = [
                np.array([
                    np.sum(y[idx] == cid)
                    for cid in class_ids
                ])
                for idx in [tr_idx, va_idx, te_idx]
            ]

            # Require all observed classes in every split.
            if any(np.any(c == 0) for c in counts):
                continue

            distributions = [
                c / c.sum()
                for c in counts
            ]

            imbalance = sum(
                np.abs(d - global_distribution).mean()
                for d in distributions
            )

            # Reward rare-class representation.
            if rare_positions:

                min_rare = min(
                    counts[k][j]
                    for k in [1, 2]
                    for j in rare_positions
                )

            else:
                min_rare = 0

            score = min_rare - 10 * imbalance

            if score > best_score:

                best_score = score

                best_split = (
                    tr_idx,
                    va_idx,
                    te_idx,
                    seed
                )

        if best_split is None:
            raise RuntimeError(
                "No valid sequence-disjoint split found. "
                "Check class coverage or increase search_seeds."
            )

        train_idx, val_idx, test_idx, seed = best_split

        self.best_seed = seed
        self.best_score = best_score

        self.validate(
            features_df,
            train_idx,
            val_idx,
            test_idx
        )

        return train_idx, val_idx, test_idx

    @staticmethod
    def validate(
        features_df,
        train_idx,
        val_idx,
        test_idx
    ):
        """Verify sequence independence and row coverage."""

        groups = features_df["sequence_id"].to_numpy()

        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])
        test_groups = set(groups[test_idx])

        if not train_groups.isdisjoint(val_groups):
            raise ValueError("Train-validation sequence overlap.")

        if not train_groups.isdisjoint(test_groups):
            raise ValueError("Train-test sequence overlap.")

        if not val_groups.isdisjoint(test_groups):
            raise ValueError("Validation-test sequence overlap.")

        combined = np.concatenate([
            train_idx,
            val_idx,
            test_idx
        ])

        if not np.array_equal(
            np.sort(combined),
            np.arange(len(features_df))
        ):
            raise ValueError("Missing or duplicated sample rows.")

    @staticmethod
    def assign_splits(
        features_df,
        train_idx,
        val_idx,
        test_idx
    ):
        """Assign split labels to a copy of the feature table."""

        result = features_df.copy()

        labels = np.full(
            len(result),
            "",
            dtype=object
        )

        labels[train_idx] = "train"
        labels[val_idx] = "validation"
        labels[test_idx] = "test"

        result["original_split"] = result["split"]
        result["split"] = labels

        return result

    @staticmethod
    def summarize(features_df):
        """Summarize class and sequence distributions."""

        class_distribution = pd.crosstab(
            features_df["class_name"],
            features_df["split"]
        )

        sequence_distribution = (
            features_df.groupby("split")["sequence_id"]
            .nunique()
        )

        return class_distribution, sequence_distribution
