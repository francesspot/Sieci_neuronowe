"""Model training and evaluation: shallow MLP vs Decision Tree, GaussianNB and Dummy."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.config import ProjectConfig
from src.modeling_common import (
    ACTIVE_CB_REGIONS,
    CATEGORICAL_COLS,
    HORIZON_YEARS,
    MODEL_NAMES,
    MODEL_WINDOW_END,
    MODEL_WINDOW_START,
    QUANTILE,
    RANDOM_STATE,
    ReliabilityResult,
    SplitInfo,
    build_warning_message,
    experiment_config_path,
    feature_columns,
    metrics_path,
    prepare_labeled_dataset,
    report_path,
    write_json,
)

logger = logging.getLogger("defense_tech_investment")

TARGET_COL = "target_high_funding"
HIDDEN_NEURONS = 16
MLP_SOLVERS = ("lbfgs", "adam")
MLP_ALPHAS = (0.01, 0.1, 1.0, 5.0)
STABILITY_SEEDS = range(50)

MODEL_TITLES = {
    "dummy": "Klasa większościowa",
    "decision_tree": "Drzewo decyzyjne",
    "gaussian_nb": "Naiwny Bayes",
    "mlp": f"Sieć MLP (1×{HIDDEN_NEURONS})",
}
FEATURE_GROUP_COLORS = {
    "aktywność firm": "#257de0",
    "wojsko i gospodarka": "#f47230",
    "region i technologia": "#00b894",
    "cały rynek startupów": "#f2a600",
}


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Symmetric log1p transform handling both non-negative monetary figures and signed growth/trends."""
    arr = np.asarray(x, dtype=float)
    return np.sign(arr) * np.log1p(np.abs(arr))


def _make_preprocessors(
    cat_cols: list[str],
    num_cols: list[str],
    miss_cols: list[str],
) -> tuple[ColumnTransformer, ColumnTransformer, ColumnTransformer]:
    tree_ct = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("miss", "passthrough", miss_cols),
        ],
        remainder="drop",
    )
    nb_ct = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("log1p", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
                    ]
                ),
                num_cols,
            ),
            ("miss", "passthrough", miss_cols),
        ],
        remainder="drop",
    )
    mlp_ct = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("log1p", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            ("miss", "passthrough", miss_cols),
        ],
        remainder="drop",
    )
    return tree_ct, nb_ct, mlp_ct


def _make_mlp(solver: str, alpha: float, seed: int = RANDOM_STATE) -> MLPClassifier:
    """Shallow network: exactly one hidden ReLU layer."""
    return MLPClassifier(
        hidden_layer_sizes=(HIDDEN_NEURONS,),
        activation="relu",
        solver=solver,
        alpha=alpha,
        max_iter=1500,
        random_state=seed,
    )


def _expanding_year_folds(train_df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window year-grouped CV folds strictly inside train_df."""
    years = sorted(int(y) for y in train_df["year"].unique())
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for val_idx in range(2, len(years)):
        tr_yrs = set(years[:val_idx])
        va_yr = years[val_idx]
        tr_pos = np.where(train_df["year"].isin(tr_yrs).to_numpy())[0]
        va_pos = np.where((train_df["year"] == va_yr).to_numpy())[0]
        if len(tr_pos) > 0 and len(va_pos) > 0:
            folds.append((tr_pos, va_pos))
    return folds


def _cv_score_pipeline(
    pipe: Pipeline,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    f1s: list[float] = []
    aucs: list[float] = []
    for tr_pos, va_pos in folds:
        est = clone(pipe)
        est.fit(x_train.iloc[tr_pos], y_train[tr_pos])
        preds = est.predict(x_train.iloc[va_pos])
        f1s.append(float(f1_score(y_train[va_pos], preds, average="macro", zero_division=0)))
        if len(np.unique(y_train[va_pos])) > 1 and hasattr(est, "predict_proba"):
            proba = est.predict_proba(x_train.iloc[va_pos])
            if proba.shape[1] >= 2:
                aucs.append(float(roc_auc_score(y_train[va_pos], proba[:, 1])))
    return {
        "cv_f1_macro_mean": float(np.mean(f1s)) if f1s else float("nan"),
        "cv_f1_macro_std": float(np.std(f1s)) if f1s else float("nan"),
        "cv_roc_auc_mean": float(np.mean(aucs)) if aucs else float("nan"),
    }


def _select_and_build_pipelines(
    tree_ct: ColumnTransformer,
    nb_ct: ColumnTransformer,
    mlp_ct: ColumnTransformer,
    train_df: pd.DataFrame,
    x_cols: list[str],
) -> tuple[dict[str, Pipeline], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Tune basic regularization/depth via expanding-window CV on x_train ONLY (zero test leakage)."""
    x_train = train_df[x_cols]
    y_train = train_df[TARGET_COL].to_numpy()
    folds = _expanding_year_folds(train_df)

    # 1. Shallow MLP: solver and L2 penalty chosen by CV
    mlp_grid: list[dict[str, Any]] = []
    for solver in MLP_SOLVERS:
        for alpha in MLP_ALPHAS:
            cand = Pipeline(steps=[("prep", clone(mlp_ct)), ("clf", _make_mlp(solver, alpha))])
            mlp_grid.append(
                {"solver": solver, "alpha": alpha, **_cv_score_pipeline(cand, x_train, y_train, folds)}
            )
    best_mlp = max(mlp_grid, key=lambda row: row["cv_f1_macro_mean"])
    mlp_pipe = Pipeline(
        steps=[("prep", clone(mlp_ct)), ("clf", _make_mlp(best_mlp["solver"], best_mlp["alpha"]))]
    )

    # 2. Decision Tree (limited depth)
    best_dt_pipe: Pipeline | None = None
    best_dt_score = -1.0
    best_dt_meta: dict[str, Any] = {}
    for depth in (2, 3, 4):
        cand = Pipeline(
            steps=[
                ("prep", clone(tree_ct)),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=depth,
                        min_samples_leaf=5,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        cv_res = _cv_score_pipeline(cand, x_train, y_train, folds)
        if cv_res["cv_f1_macro_mean"] > best_dt_score:
            best_dt_score = cv_res["cv_f1_macro_mean"]
            best_dt_pipe = cand
            best_dt_meta = {"max_depth": depth, "min_samples_leaf": 5, **cv_res}
    assert best_dt_pipe is not None

    # 3. Gaussian Naive Bayes
    nb_pipe = Pipeline(steps=[("prep", clone(nb_ct)), ("clf", GaussianNB())])
    nb_cv = _cv_score_pipeline(nb_pipe, x_train, y_train, folds)

    # 4. Dummy baseline
    dummy_pipe = Pipeline(
        steps=[
            ("prep", clone(tree_ct)),
            ("clf", DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
        ]
    )
    dummy_cv = _cv_score_pipeline(dummy_pipe, x_train, y_train, folds)

    pipelines = {
        "dummy": dummy_pipe,
        "decision_tree": best_dt_pipe,
        "gaussian_nb": nb_pipe,
        "mlp": mlp_pipe,
    }
    cv_meta = {
        "dummy": {"strategy": "most_frequent", **dummy_cv},
        "decision_tree": best_dt_meta,
        "gaussian_nb": nb_cv,
        "mlp": best_mlp,
    }
    return pipelines, cv_meta, mlp_grid


def _evaluate_estimator(pipeline: Pipeline, x_test: pd.DataFrame, y_test: np.ndarray) -> dict[str, Any]:
    y_pred = pipeline.predict(x_test)
    y_score = pipeline.predict_proba(x_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_score)),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
    }


def _describe_mlp_training(pipe: Pipeline, x_train: pd.DataFrame, y_train: np.ndarray) -> dict[str, Any]:
    """Size of the network and how closely it fits the training set (overfitting check)."""
    clf: MLPClassifier = pipe.named_steps["clf"]
    return {
        "n_inputs": int(clf.n_features_in_),
        "n_parameters": int(sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_)),
        "n_train_rows": int(len(x_train)),
        "n_iter": int(clf.n_iter_),
        "final_loss": float(clf.loss_),
        "train_accuracy": float(pipe.score(x_train, y_train)),
        "train_f1_macro": float(f1_score(y_train, pipe.predict(x_train), average="macro")),
    }


def _mlp_seed_stability(
    mlp_ct: ColumnTransformer,
    solver: str,
    alpha: float,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Repeat training with different initial weights; a single seed may be lucky or unlucky."""
    rows = []
    for seed in STABILITY_SEEDS:
        pipe = Pipeline(steps=[("prep", clone(mlp_ct)), ("clf", _make_mlp(solver, alpha, seed))])
        pipe.fit(x_train, y_train)
        scores = _evaluate_estimator(pipe, x_test, y_test)
        scores.pop("confusion_matrix")
        rows.append(scores)
    summary = pd.DataFrame(rows).agg(["mean", "std", "min", "max"])
    return {metric: {k: float(v) for k, v in summary[metric].items()} for metric in summary.columns}


def _save_confusion_matrices(
    pipelines: dict[str, Pipeline], x_test: pd.DataFrame, y_test: np.ndarray, out_path: Path
) -> None:
    names = [n for n in MODEL_NAMES if n != "dummy"]
    fig, axes = plt.subplots(1, len(names), figsize=(12, 4.2))
    for ax, name in zip(axes, names, strict=True):
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            pipelines[name].predict(x_test),
            display_labels=["zwykłe", "wysokie"],
            cmap="Greens",
            ax=ax,
            colorbar=False,
            text_kw={"fontsize": 18},
        )
        ax.grid(False)
        ax.set_title(MODEL_TITLES[name])
        ax.set_xlabel("Klasa przewidziana")
        ax.set_ylabel("Klasa rzeczywista" if ax is axes[0] else "")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _save_model_comparison(
    metrics: dict[str, dict[str, Any]], stability: dict[str, dict[str, float]], out_path: Path
) -> None:
    """MLP bars show the mean over seeds, with the standard deviation as the error bar."""
    x = np.arange(len(MODEL_NAMES))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for shift, key, label, color in (
        (-width / 2, "f1_macro", "Macro F1", "#257de0"),
        (width / 2, "roc_auc", "ROC-AUC", "#f47230"),
    ):
        values = [stability[key]["mean"] if n == "mlp" else metrics[n][key] for n in MODEL_NAMES]
        errors = [stability[key]["std"] if n == "mlp" else 0.0 for n in MODEL_NAMES]
        ax.bar(x + shift, values, width, label=label, color=color)
        ax.errorbar(x[-1] + shift, values[-1], yerr=errors[-1], color="black", capsize=4)
        for xi, value, err in zip(x + shift, values, errors, strict=True):
            ax.text(xi, value + err + 0.015, f"{value:.3f}", ha="center", fontsize=10)
    ax.set_xticks(x, [MODEL_TITLES[n] for n in MODEL_NAMES])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Wynik na zbiorze testowym")
    ax.set_title(f"Porównanie modeli (sieć: średnia ± odch. std z {len(STABILITY_SEEDS)} ziaren)")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _save_loss_curve(mlp_pipe: Pipeline, out_path: Path) -> None:
    """Only the adam solver records the loss after every epoch."""
    losses = getattr(mlp_pipe.named_steps["clf"], "loss_curve_", None)
    if losses is None:
        out_path.unlink(missing_ok=True)
        return
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(range(1, len(losses) + 1), losses, color="#257de0", linewidth=2)
    ax.set_xlabel("Epoka")
    ax.set_ylabel("Funkcja straty (zbiór treningowy)")
    ax.set_title("Przebieg uczenia sieci MLP")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _save_decision_tree(dt_pipe: Pipeline, out_path: Path) -> None:
    clf = dt_pipe.named_steps["clf"]
    names = [n.split("__", 1)[-1] for n in dt_pipe.named_steps["prep"].get_feature_names_out()]
    fig, ax = plt.subplots(figsize=(11, 5))
    plot_tree(
        clf,
        feature_names=names,
        class_names=["zwykłe", "wysokie"],
        filled=True,
        rounded=True,
        impurity=False,
        fontsize=13,
        ax=ax,
    )
    # plot_tree writes its labels in English
    labels = {"samples = ": "wiersze: ", "value = ": "[zwykłe, wysokie]: ", "class = ": "klasa: ", "True": "tak", "False": "nie"}
    for text in ax.texts:
        content = text.get_text()
        for english, polish in labels.items():
            content = content.replace(english, polish)
        text.set_text(content)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _feature_group(name: str) -> str:
    if name in CATEGORICAL_COLS:
        return "region i technologia"
    if name.startswith("ecosystem_"):
        return "cały rynek startupów"
    if name.startswith("cb_"):
        return "aktywność firm"
    return "wojsko i gospodarka"


def _save_feature_importance(
    mlp_pipe: Pipeline, x_test: pd.DataFrame, y_test: np.ndarray, out_path: Path
) -> list[dict[str, Any]]:
    imp = permutation_importance(
        mlp_pipe, x_test, y_test, scoring="f1_macro", n_repeats=25, random_state=RANDOM_STATE
    )
    table = pd.DataFrame(
        {"feature": x_test.columns, "importance_mean": imp.importances_mean, "importance_std": imp.importances_std}
    ).sort_values("importance_mean", ascending=False)
    top = table.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    groups = top["feature"].map(_feature_group)
    ax.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"],
        color=groups.map(FEATURE_GROUP_COLORS),
        ecolor="#444444",
        capsize=3,
    )
    used = [g for g in FEATURE_GROUP_COLORS if g in set(groups)]
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=FEATURE_GROUP_COLORS[g]) for g in used], used, loc="lower right")
    ax.axvline(0.0, color="black", linewidth=1)
    ax.set_xlabel("Spadek Macro F1 po wymieszaniu cechy")
    ax.set_title("Ważność cech dla sieci MLP (10 najważniejszych)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return table.to_dict(orient="records")


def _write_comparison_report(
    config: ProjectConfig,
    split: SplitInfo,
    reliability: ReliabilityResult,
    threshold: float,
    results: dict[str, Any],
) -> None:
    """Tables ready to be copied into the written report."""
    test, cv, train_info = results["test"], results["cv_train"], results["mlp_training"]
    lines = [
        "# Wyniki modeli",
        "",
        "## Zbiór danych",
        "",
        "- Jeden wiersz: region × technologia × rok.",
        f"- Regiony: {', '.join(ACTIVE_CB_REGIONS)}.",
        f"- Trening: lata {split.train_years}, {reliability.n_train} wierszy, klasy {reliability.train_class_counts}.",
        f"- Test: lata {split.test_years}, {reliability.n_test} wierszy, klasy {reliability.test_class_counts}.",
        f"- Klasa „wysokie”: finansowanie z lat t+1 i t+2 powyżej {threshold / 1e6:.2f} mln USD "
        f"(kwantyl {QUANTILE} policzony na treningu).",
        "",
        "## Dobór ustawień sieci (walidacja krocząca na treningu)",
        "",
        "| Solver | alfa | Macro F1 | ROC-AUC |",
        "| --- | ---: | ---: | ---: |",
        *(
            f"| {r['solver']} | {r['alpha']} | {r['cv_f1_macro_mean']:.3f} ± {r['cv_f1_macro_std']:.3f} | {r['cv_roc_auc_mean']:.3f} |"
            for r in results["mlp_cv_grid"]
        ),
        "",
        f"Wybrano: solver {cv['mlp']['solver']}, alfa {cv['mlp']['alpha']}.",
        "",
        "## Przebieg uczenia wybranej sieci",
        "",
        f"- Wejścia: {train_info['n_inputs']}, neurony ukryte: {HIDDEN_NEURONS}, parametry: {train_info['n_parameters']}.",
        f"- Liczba iteracji: {train_info['n_iter']}, końcowa strata: {train_info['final_loss']:.4f}.",
        f"- Trafność na treningu: {train_info['train_accuracy']:.3f}, na teście: {test['mlp']['accuracy']:.3f}.",
        "",
        "## Wyniki na zbiorze testowym",
        "",
        "| Model | Accuracy | Precision | Recall | Macro F1 | ROC-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *(
            f"| {MODEL_TITLES[n]} | {test[n]['accuracy']:.3f} | {test[n]['precision']:.3f} | {test[n]['recall']:.3f} | "
            f"{test[n]['f1_macro']:.3f} | {test[n]['roc_auc']:.3f} |"
            for n in MODEL_NAMES
        ),
        "",
        f"## Sieć dla {len(STABILITY_SEEDS)} ziaren losowych",
        "",
        "| Metryka | Średnia | Odch. std | Min | Max |",
        "| --- | ---: | ---: | ---: | ---: |",
        *(
            f"| {metric} | {s['mean']:.3f} | {s['std']:.3f} | {s['min']:.3f} | {s['max']:.3f} |"
            for metric, s in results["mlp_seed_stability"].items()
        ),
        "",
    ]
    path = report_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def train_models(config: ProjectConfig) -> None:
    """Tune on the training years, fit all models, evaluate them on the later test years."""
    logger.info("Rozpoczęcie etapu treningu modeli.")
    config.outputs_models.mkdir(parents=True, exist_ok=True)
    config.outputs_charts.mkdir(parents=True, exist_ok=True)

    labeled, split, reliability, threshold = prepare_labeled_dataset(config)
    cat_cols, num_cols, miss_cols = feature_columns()
    x_cols = cat_cols + num_cols + miss_cols
    experiment = {
        "reliable": reliability.reliable,
        "failed_conditions": reliability.failed_conditions,
        "random_state": RANDOM_STATE,
        "quantile": QUANTILE,
        "threshold": threshold,
        "horizon_years": HORIZON_YEARS,
        "model_window": [MODEL_WINDOW_START, MODEL_WINDOW_END],
        "train_years": split.train_years,
        "test_years": split.test_years,
        "n_train": reliability.n_train,
        "n_test": reliability.n_test,
        "train_class_counts": reliability.train_class_counts,
        "test_class_counts": reliability.test_class_counts,
        "active_regions": list(ACTIVE_CB_REGIONS),
        "feature_names": x_cols,
    }
    write_json(experiment_config_path(config), experiment)
    if not reliability.reliable or threshold is None:
        logger.warning(build_warning_message(reliability, split, threshold))
        return

    train_df = labeled.loc[labeled["_train_mask"]].copy()
    test_df = labeled.loc[labeled["_test_mask"]].copy()
    x_train, y_train = train_df[x_cols], train_df[TARGET_COL].to_numpy()
    x_test, y_test = test_df[x_cols], test_df[TARGET_COL].to_numpy()

    tree_ct, nb_ct, mlp_ct = _make_preprocessors(cat_cols, num_cols, miss_cols)
    pipelines, cv_meta, mlp_grid = _select_and_build_pipelines(tree_ct, nb_ct, mlp_ct, train_df, x_cols)
    test_metrics: dict[str, dict[str, Any]] = {}
    for name, pipe in pipelines.items():
        pipe.fit(x_train, y_train)
        joblib.dump(pipe, config.outputs_models / f"{name}.joblib")
        test_metrics[name] = _evaluate_estimator(pipe, x_test, y_test)

    best = cv_meta["mlp"]
    stability = _mlp_seed_stability(mlp_ct, best["solver"], best["alpha"], x_train, y_train, x_test, y_test)

    charts = config.outputs_charts
    _save_loss_curve(pipelines["mlp"], charts / "mlp_loss_curve.png")
    _save_confusion_matrices(pipelines, x_test, y_test, charts / "confusion_matrices.png")
    _save_model_comparison(test_metrics, stability, charts / "model_comparison.png")
    _save_decision_tree(pipelines["decision_tree"], charts / "decision_tree.png")
    importance = _save_feature_importance(pipelines["mlp"], x_test, y_test, charts / "feature_importance_mlp.png")

    results = {
        "test": test_metrics,
        "cv_train": cv_meta,
        "mlp_cv_grid": mlp_grid,
        "mlp_training": _describe_mlp_training(pipelines["mlp"], x_train, y_train),
        "mlp_seed_stability": stability,
        "mlp_permutation_importance": importance,
    }
    write_json(metrics_path(config), results)
    _write_comparison_report(config, split, reliability, threshold, results)
    logger.info("Trening zakończony — metryki zapisano w %s.", metrics_path(config))
