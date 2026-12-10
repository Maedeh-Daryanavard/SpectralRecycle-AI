
"""Spectral classification models and benchmarking."""

import json

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import make_preprocessing
from src.evaluation import evaluate_classifier


class PLSDAClassifier(ClassifierMixin, BaseEstimator):
    """Partial Least Squares Discriminant Analysis."""

    def __init__(
        self,
        n_components=5,
        scale=False
    ):

        self.n_components = n_components
        self.scale = scale

    def fit(self, X, y):
        """Fit PLS regression using one-hot class labels."""

        X = np.asarray(X)
        y = np.asarray(y)

        self.classes_ = np.unique(y)

        Y = (
            y[:, None] == self.classes_[None, :]
        ).astype(np.float64)

        self.model_ = PLSRegression(
            n_components=self.n_components,
            scale=self.scale
        )

        self.model_.fit(X, Y)

        self.n_features_in_ = X.shape[1]

        return self

    def predict(self, X):
        """Convert PLS output scores to class predictions."""

        check_is_fitted(self, "model_")

        scores = np.asarray(
            self.model_.predict(X)
        )

        indices = np.argmax(scores, axis=1)

        return self.classes_[indices]


class SpectralClassifierBenchmark:
    """Train and compare spectral classification models."""

    def __init__(self, config):

        self.config = config

        self.model_config = config["classification"]

        self.seed = config["project"]["seed"]

        self.best_models = {}
        self.best_parameters = {}
        self.best_scores = {}

        self.best_model_name = None
        self.best_model = None

    def build_pls_da(self, n_components):
        """Create a PLS-DA classification pipeline."""

        return Pipeline(
            make_preprocessing() + [
                (
                    "pls_da",
                    PLSDAClassifier(
                        n_components=n_components,
                        scale=self.model_config[
                            "pls_da"
                        ]["scale"]
                    )
                )
            ]
        )

    def build_svm(self, C):
        """Create an RBF-SVM classification pipeline."""

        settings = self.model_config["svm"]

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
                        ],
                        random_state=self.seed
                    )
                )
            ]
        )

    def build_random_forest(self, max_depth):
        """Create a Random Forest classifier."""

        settings = self.model_config[
            "random_forest"
        ]

        return Pipeline([
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=settings[
                        "n_estimators"
                    ],
                    max_depth=max_depth,
                    class_weight=settings[
                        "class_weight"
                    ],
                    random_state=self.seed,
                    n_jobs=settings["n_jobs"]
                )
            )
        ])

    def get_candidates(self):
        """Generate all model configurations."""

        candidates = []

        for n_components in self.model_config[
            "pls_da"
        ]["n_components"]:

            candidates.append((
                "PLS-DA",
                {"n_components": n_components},
                self.build_pls_da(n_components)
            ))

        for C in self.model_config[
            "svm"
        ]["C_values"]:

            candidates.append((
                "SVM",
                {"C": C},
                self.build_svm(C)
            ))

        for max_depth in self.model_config[
            "random_forest"
        ]["max_depth_values"]:

            candidates.append((
                "Random Forest",
                {"max_depth": max_depth},
                self.build_random_forest(max_depth)
            ))

        return candidates

    def fit(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        class_ids
    ):
        """Train candidates and select models on validation."""

        self.best_models = {}
        self.best_parameters = {}
        self.best_scores = {}

        self.best_model_name = None
        self.best_model = None

        records = []

        selection_metric = self.model_config[
            "selection_metric"
        ]

        for name, parameters, model in self.get_candidates():

            print(
                f"\nTraining {name}: {parameters}",
                flush=True
            )

            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            metrics = evaluate_classifier(
                y_val,
                predictions,
                class_ids
            )

            score = metrics[selection_metric]

            print(
                f"Validation Macro F1: "
                f"{metrics['macro_f1']:.4f}"
            )

            records.append({
                "model": name,
                "parameters": json.dumps(parameters),
                **metrics
            })

            if score > self.best_scores.get(
                name,
                -np.inf
            ):

                self.best_models[name] = model

                self.best_parameters[name] = parameters

                self.best_scores[name] = score

        self.best_model_name = max(
            self.best_scores,
            key=self.best_scores.get
        )

        self.best_model = self.best_models[
            self.best_model_name
        ]

        results = pd.DataFrame(records)

        return results.sort_values(
            selection_metric,
            ascending=False
        ).reset_index(drop=True)

    def get_best_model_summary(self):
        """Return the best configuration of each model."""

        records = []

        for name in self.best_models:

            records.append({
                "model": name,

                "parameters": json.dumps(
                    self.best_parameters[name]
                ),

                "validation_score": float(
                    self.best_scores[name]
                )
            })

        return pd.DataFrame(records).sort_values(
            "validation_score",
            ascending=False
        ).reset_index(drop=True)
