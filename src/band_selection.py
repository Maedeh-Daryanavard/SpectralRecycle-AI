
"""Spectral band importance analysis and optimization."""

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocessing import make_preprocessing
from src.evaluation import evaluate_classifier


class SpectralBandSelector:
    """Rank and select informative spectral bands."""

    def __init__(self, config):

        self.config = config["band_selection"]
        self.importance_config = self.config["importance"]

        self.model = None
        self.importance_df = None
        self.ranked_indices = None

    def fit(self, X_train, y_train):
        """Estimate band importance using training data."""

        self.model = RandomForestClassifier(
            n_estimators=self.importance_config[
                "n_estimators"
            ],
            random_state=self.importance_config[
                "random_state"
            ],
            class_weight="balanced_subsample",
            n_jobs=self.importance_config["n_jobs"]
        )

        self.model.fit(X_train, y_train)

        importances = self.model.feature_importances_

        self.ranked_indices = np.argsort(
            -importances,
            kind="stable"
        )

        self.importance_df = pd.DataFrame({
            "band_index": np.arange(X_train.shape[1]),
            "rf_importance": importances
        })

        self.importance_df = (
            self.importance_df
            .sort_values(
                "rf_importance",
                ascending=False
            )
            .reset_index(drop=True)
        )

        self.importance_df["rank"] = np.arange(
            1,
            len(self.importance_df) + 1
        )

        return self

    def calculate_permutation_importance(
        self,
        X_val,
        y_val
    ):
        """Analyze band importance on validation data."""

        if self.model is None:
            raise RuntimeError("Fit the selector first.")

        settings = self.config["permutation"]

        result = permutation_importance(
            self.model,
            X_val,
            y_val,
            scoring="f1_macro",
            n_repeats=settings["n_repeats"],
            random_state=self.importance_config[
                "random_state"
            ],
            n_jobs=self.importance_config["n_jobs"]
        )

        permutation_df = pd.DataFrame({
            "band_index": np.arange(X_val.shape[1]),
            "permutation_mean": result.importances_mean,
            "permutation_std": result.importances_std
        })

        self.importance_df = (
            self.importance_df.merge(
                permutation_df,
                on="band_index",
                how="left"
            )
        )

        return self.importance_df

    def select(self, k):
        """Return the indices of the top-k spectral bands."""

        if self.ranked_indices is None:
            raise RuntimeError("Fit the selector first.")

        if not 1 <= k <= len(self.ranked_indices):
            raise ValueError(f"Invalid band count: {k}")

        # Preserve the original spectral ordering.
        return np.sort(self.ranked_indices[:k])

    def transform(self, X, k):
        """Reduce spectral features to the selected bands."""

        indices = self.select(k)

        return X[:, indices]


class SpectralBandBenchmark:
    """Evaluate SVM performance with reduced spectral inputs."""

    def __init__(self, config, selector):

        self.config = config["band_selection"]
        self.selector = selector

        self.best_models = {}
        self.best_parameters = {}
        self.best_indices = {}

    def build_svm(self, C):
        """Build a reduced-band SVM pipeline."""

        settings = self.config["svm"]

        return Pipeline(
            make_preprocessing() + [
                (
                    "svm",
                    SVC(
                        C=C,
                        kernel=settings["kernel"],
                        gamma=settings["gamma"],
                        class_weight=settings[
                            "class_weight"
                        ]
                    )
                )
            ]
        )

    def fit(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        class_ids
    ):
        """Benchmark candidate spectral band counts."""

        records = []

        total_bands = X_train.shape[1]

        for k in self.config["candidate_bands"]:

            indices = self.selector.select(k)

            X_train_k = X_train[:, indices]
            X_val_k = X_val[:, indices]

            best_score = -np.inf

            print("\n" + "-" * 50)
            print(f"Evaluating {k} spectral bands")
            print("-" * 50)

            for C in self.config["svm"]["C_values"]:

                model = self.build_svm(C)

                model.fit(X_train_k, y_train)

                predictions = model.predict(X_val_k)

                metrics = evaluate_classifier(
                    y_val,
                    predictions,
                    class_ids
                )

                reduction = (
                    1 - k / total_bands
                ) * 100

                records.append({
                    "num_bands": k,
                    "reduction_percent": reduction,
                    "C": C,
                    **metrics
                })

                print(
                    f"C={C:<6} | "
                    f"Macro F1={metrics['macro_f1']:.4f} | "
                    f"Accuracy={metrics['accuracy']:.4f}"
                )

                if metrics["macro_f1"] > best_score:

                    best_score = metrics["macro_f1"]

                    self.best_models[k] = model

                    self.best_parameters[k] = {
                        "C": C
                    }

                    self.best_indices[k] = indices

        return pd.DataFrame(records)

    @staticmethod
    def summarize(results):
        """Return the best configuration for each band count."""

        best_indices = (
            results.groupby("num_bands")["macro_f1"]
            .idxmax()
        )

        return (
            results.loc[best_indices]
            .sort_values("num_bands")
            .reset_index(drop=True)
        )
