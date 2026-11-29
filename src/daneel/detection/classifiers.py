"""Classifier interfaces reserved for the detection course exercises."""



from importlib.metadata import metadata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # figures are only saved to file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier as SkRandomForest
from sklearn.metrics import (accuracy_score, average_precision_score,
      classification_report, confusion_matrix,
      precision_recall_curve, precision_score,
      recall_score, roc_auc_score, roc_curve)
import joblib
from daneel.detection.data_process import create_balanced_dataset

from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import tensorflow.keras.backend as K


class RandomForestClassifier:
    """Random-forest transit detector for TESS light curves.

    Parameters
    ----------
    params : dict
        Settings from the ``detection`` section of the YAML file. Keys:
        ``data_path``, ``n_bins``, ``test_size``, ``random_state``,
        ``samples_per_class``, ``use_scaler``, ``output_dir`` and a
        ``random_forest`` dictionary (``n_estimators``, ``max_depth``,
        ``min_samples_leaf``, ``max_features``, ``bootstrap``,
        ``class_weight``, ``oob_score``). All have defaults except
        ``data_path``.
    """
    def __init__(self, params=None):
        params = params or {}
        self.data_path = params.get("data_path", "tess_data.csv")
        self.n_bins = params.get("n_bins", 1000)
        self.test_size = params.get("test_size", 0.2)
        self.random_state = params.get("random_state", 42)
        self.samples_per_class = params.get("samples_per_class", 350)
        self.use_scaler = params.get("use_scaler", False)
        self.output_dir = Path(params.get("output_dir", "rf_results"))
        self.rf_params = {
            "n_estimators": 500,
            "max_depth": None,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "bootstrap": True,
            "class_weight": None,
            "oob_score": True,
        }
        self.rf_params.update(params.get("random_forest", {}) or {})
        self.model = None
        self.scaler = None

    def load_data(self):
        print("\n" + "="*70)
        print("LOADING DATA")
        print("="*70)
    
        df = pd.read_csv(self.data_path)
        print(f"Dataset: {df.shape[0]} samples")
    
        flux_cols = [f'flux_{i:04d}' for i in range(self.n_bins)]
        flux_err_cols = [f'flux_err_{i:04d}' for i in range(self.n_bins)]
        X = df[flux_cols].values
        y = df['label'].values
    
        print(f"  Class 0: {(y==0).sum()}, Class 1: {(y==1).sum()}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size,
            random_state=self.random_state, stratify=y)

        np.random.seed(self.random_state)  # augmentation uses numpy's RNG
        X_train, y_train = create_balanced_dataset(
            X_train, y_train, samples_per_class=self.samples_per_class)
        
        if self.use_scaler:
            self.scaler = StandardScaler()
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)

        print(f"Train: {X_train.shape}, Test: {X_test.shape}")
        return X_train, X_test, y_train, y_test
    
    def build_model(self):
        return SkRandomForest(
            random_state=self.random_state, n_jobs=-1, **self.rf_params)

    def fit(self, X, y):
        self.model = self.build_model()
        self.model.fit(X, y)
        if getattr(self.model, "oob_score_", None) is not None:
            print(f"OOB score: {self.model.oob_score_:.4f}")
        return self
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]
    
    def evaluate(self, X_test, y_test):
        """Statistics at the default (0.5) and the Youden-J threshold."""
        proba = self.predict_proba(X_test)
        fpr, tpr, thresholds = roc_curve(y_test, proba)
        best = int(np.argmax(tpr - fpr))
        threshold = float(thresholds[best])

        results = {"proba": proba, "threshold": threshold,
           "auc": roc_auc_score(y_test, proba),
           "tpr": float(tpr[best]), "fpr": float(fpr[best])}
        for name, thr in (("default", 0.5), ("optimal", threshold)):
            pred = (proba >= thr).astype(int)
            results[name] = {
                "threshold": thr,
                "pred": pred,
                "confusion_matrix": confusion_matrix(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred),
                "accuracy": accuracy_score(y_test, pred),
                "report": classification_report(
                    y_test, pred, target_names=["Non-Planet", "Planet"],
                    digits=4, zero_division=0),
            }
        return results
    
    def format_report(self, results):
        d, o = results["default"], results["optimal"]
        lines = ["Random Forest - TESS transit detection", ""]
        if getattr(self.model, "oob_score_", None) is not None:
            lines.append(f"OOB Score: {self.model.oob_score_:.4f}")
        lines += [
            f"Optimal threshold: {results['threshold']:.4f} (default=0.5)",
            f"  At this threshold: TPR={results['tpr']:.4f}, "
            f"FPR={results['fpr']:.4f}",
            f"AUC-ROC: {results['auc']:.4f}",
            f"Accuracy @0.5: {d['accuracy']:.4f} ({d['accuracy'] * 100:.2f}%)",
            f"Accuracy @{results['threshold']:.4f}: {o['accuracy']:.4f} "
            f"({o['accuracy'] * 100:.2f}%)",
            "", "Classification report (optimal threshold):", o["report"]]
        return "\n".join(lines)

    def plot_all(self, y_test, results):
        out = self.output_dir
        proba, thr = results["proba"], results["threshold"]
        cm = results["optimal"]["confusion_matrix"]

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation="nearest")
        fig.colorbar(im, ax=ax)
        ax.set(xticks=[0, 1], yticks=[0, 1],
               xticklabels=["Non-Planet", "Planet"],
               yticklabels=["Non-Planet", "Planet"],
               xlabel="Predicted", ylabel="True",
               title=f"Confusion Matrix (threshold={thr:.3f})")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm.sum() * 100:.1f}%)",
                        ha="center", va="center")
        fig.tight_layout()
        fig.savefig(out / "confusion_matrix_rf.png", dpi=300)
        plt.close(fig)

        fpr, tpr, _ = roc_curve(y_test, proba)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, linewidth=2)
        ax.plot([0, 1], [0, 1], linestyle="--")
        ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
               title=f"ROC Curve (AUC={results['auc']:.4f})")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "roc_curve_rf.png", dpi=300)
        plt.close(fig)

        prec, rec, _ = precision_recall_curve(y_test, proba)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(rec, prec, linewidth=2)
        ax.set(xlabel="Recall", ylabel="Precision",
               title="Precision-Recall Curve "
                     f"(AP={average_precision_score(y_test, proba):.4f})")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "pr_curve_rf.png", dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.hist(proba[y_test == 0], bins=30, alpha=0.6, density=True,
                label="Non-Planet")
        ax.hist(proba[y_test == 1], bins=30, alpha=0.6, density=True,
                label="Planet")
        ax.set(xlabel="Predicted probability (class=1)", ylabel="Density",
               title="Predicted Probability Distributions by Class")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "probability_hist_rf.png", dpi=300)
        plt.close(fig)

    def run(self):
        """Full pipeline: load, train, evaluate, save report/figures/model."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        X_train, X_test, y_train, y_test = self.load_data()
        self.fit(X_train, y_train)
        results = self.evaluate(X_test, y_test)

        text = self.format_report(results)
        print(text)
        (self.output_dir / "report_random_forest.txt").write_text(text)

        self.plot_all(y_test, results)
        joblib.dump(self.model, self.output_dir / "tess_rf_model.joblib")
        np.save(self.output_dir / "rf_optimal_threshold.npy",
                results["threshold"])
        print(f"\nResults saved in {self.output_dir}/")
        return results

def focal_loss(self, gamma=2.5, alpha=0.75):
    """Focal loss optimized for severe imbalance (binary)."""
    def focal_loss_fixed(y_true, y_pred):
        epsilon = K.epsilon()
        y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)

        pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        alpha_factor = tf.where(tf.equal(y_true, 1), alpha, 1 - alpha)
        focal_weight = alpha_factor * K.pow(1 - pt, gamma)
        bce = -K.log(pt)
        return K.mean(focal_weight * bce)
    return focal_loss_fixed

class CNNClassifier:
    def __init__(self, params=None):
        params = params or {}
        # shared dataset settings
        self.data_path = params.get("data_path", "tess_data.csv")
        self.n_bins = params.get("n_bins", 1000)
        self.test_size = params.get("test_size", 0.2)
        self.random_state = params.get("random_state", 42)
        self.samples_per_class = params.get("samples_per_class", 350)
        # CNN-specific settings (``cnn:`` subsection of the YAML)
        cnn = params.get("cnn", {}) or {}
        self.output_dir = Path(cnn.get("output_dir", "CNN"))
        self.epochs = cnn.get("epochs", 200)
        self.batch_size = cnn.get("batch_size", 32)
        self.patience = cnn.get("patience", 20)
        self.n_plot_samples = cnn.get("n_plot_samples", 6)
        self.cnn_params = {
            "conv_filters": [64, 128, 256],
            "conv_dropout": [0.3, 0.3, 0.4],
            "dense_units": [512, 256, 128],
            "dense_dropout": 0.2,
            "l2": 0.001,
            "learning_rate": 0.0005,
            "focal_gamma": 2.5,
            "focal_alpha": 0.75,
        }
        self.cnn_params.update(cnn.get("network", {}) or {})
        self.model = None
        self.scaler = None
        self.history = None
        self.metadata_test = None
        self.X_err_test = None
    
    def load_data(self):
        """Load CSV, split, balance train set, and standardize features."""
        print("\n" + "="*70)
        print("LOADING DATA")
        print("="*70)
        
        df = pd.read_csv(self.csv_path)
        print(f"Dataset: {df.shape[0]} samples")
        flux_cols = [f'flux_{i:04d}' for i in range(self.n_bins)]
        flux_err_cols = [f'flux_err_{i:04d}' for i in range(self.n_bins)]
        X = df[flux_cols].values
        y = df['label'].values
        
        print("\nOriginal distribution:")
        print(f"  Class 0: {(y==0).sum()}, Class 1: {(y==1).sum()}")
        if (y==0).sum() > 0:
            print(f"  Ratio: {(y==1).sum() / (y==0).sum():.2f}:1")
        
        # Train/test split (keep errors aligned; stratify to preserve class ratio)
        X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=self.test_size,
                    random_state=self.random_state, stratify=y)
            
        np.random.seed(self.random_state)  # augmentation uses numpy's RNG
        X_train, y_train = create_balanced_dataset(
            X_train, y_train, samples_per_class=self.samples_per_class)
        
        print(f"\nInitial split - Train: {len(X_train)}, Test: {len(X_test)}")
        
        # Balance training set
        X_train, y_train = create_balanced_dataset(X_train, y_train, samples_per_class=350)
        
        # Standardize (fit on train, apply to test)
        print("\n" + "="*70)
        print("STANDARDIZATION")
        print("="*70)
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        print(f"Train: mean={X_train.mean():.6f}, std={X_train.std():.6f}")
        print(f"Test:  mean={X_test.mean():.6f}, std={X_test.std():.6f}")
        
        # Reshape for Conv1D: (samples, timesteps, channels)
        X_train = X_train.reshape(-1, n_bins, 1)
        X_test = X_test.reshape(-1, n_bins, 1)
        metadata_test = metadata.iloc[idx_test].reset_index(drop=True)
        
        print(f"\nFinal - X_train: {X_train.shape}, X_test: {X_test.shape}")
        print(f"Train dist: 0={( y_train==0).sum()}, 1={(y_train==1).sum()}")
        
        # Return standardized test for model input, but also return the standardized
        # copy (X_test_orig) so we can inverse-transform for plotting with error bars.
        return X_train, X_test, y_train, y_test, metadata_test, X_test.copy(), X_err_test, scaler

    def build_model(self):
        p = self.cnn_params
        if len(p["conv_filters"]) != len(p["conv_dropout"]):
            raise ValueError("conv_filters and conv_dropout need the same length")
        model = models.Sequential([layers.Input(shape=(self.n_bins, 1))])
        n_conv = len(p["conv_filters"])
        for i, (f, d) in enumerate(zip(p["conv_filters"], p["conv_dropout"])):
            model.add(layers.Conv1D(f, kernel_size=3, padding="same",
                                    activation="relu"))
            model.add(layers.BatchNormalization())
            if i < n_conv - 1:
                model.add(layers.MaxPooling1D(2))
            else:
                model.add(layers.GlobalAveragePooling1D())
            model.add(layers.Dropout(d))
        for units in p["dense_units"]:
            model.add(layers.Dense(units, activation="relu",
                                   kernel_regularizer=regularizers.l2(p["l2"])))
            model.add(layers.Dropout(p["dense_dropout"]))
        model.add(layers.Dense(1, activation="sigmoid"))
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=p["learning_rate"]),
            loss=focal_loss(gamma=p["focal_gamma"], alpha=p["focal_alpha"]),
            metrics=["accuracy",
                     keras.metrics.Precision(name="precision"),
                     keras.metrics.Recall(name="recall"),
                     keras.metrics.AUC(name="auc")])
        model.summary()
        return model
    
    def fit(self, X, y, X_val, y_val):
        keras.utils.set_random_seed(self.random_state)
        self.model = self.build_model()
        callbacks = [
            EarlyStopping(monitor="val_auc", patience=self.patience,
                          restore_best_weights=True, mode="max", verbose=1),
            ReduceLROnPlateau(monitor="val_auc", factor=0.5, patience=8,
                              min_lr=1e-7, mode="max", verbose=1),
            ModelCheckpoint(str(self.output_dir / "best_model_final.keras"),
                            monitor="val_auc", save_best_only=True,
                            mode="max", verbose=1),
        ]
        self.history = self.model.fit(
            X, y, validation_data=(X_val, y_val), epochs=self.epochs,
            batch_size=self.batch_size, callbacks=callbacks, verbose=1)
        return self

    def predict_proba(self, X):
        return self.model.predict(X, verbose=0).flatten()
    
    def evaluate(self, X_test, y_test):
        proba = self.predict_proba(X_test)
        fpr, tpr, thresholds = roc_curve(y_test, proba)
        best = int(np.argmax(tpr - fpr))
        thr = float(thresholds[best])
        pred = (proba >= thr).astype(int)
        pred_default = (proba >= 0.5).astype(int)
        return {
            "proba": proba, "pred": pred, "threshold": thr,
            "tpr": float(tpr[best]), "fpr": float(fpr[best]),
            "auc": roc_auc_score(y_test, proba),
            "acc_default": accuracy_score(y_test, pred_default),
            "acc_optimal": accuracy_score(y_test, pred),
            "report": classification_report(
                y_test, pred, target_names=["Non-Planet", "Planet"],
                digits=4, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, pred),
            "n_pred": [int((pred == 0).sum()), int((pred == 1).sum())],
            "n_true": [int((y_test == 0).sum()), int((y_test == 1).sum())],
        }

    def format_report(self, r):
        return "\n".join([
            "CNN - TESS transit detection", "",
            f"Optimal threshold: {r['threshold']:.4f} (default=0.5)",
            f"  At this threshold: TPR={r['tpr']:.4f}, FPR={r['fpr']:.4f}",
            "", "Results:",
            f"  AUC-ROC: {r['auc']:.4f}",
            f"  Accuracy (default threshold=0.5): {r['acc_default']:.4f} "
            f"({r['acc_default'] * 100:.2f}%)",
            f"  Accuracy (optimal threshold={r['threshold']:.4f}): "
            f"{r['acc_optimal']:.4f} ({r['acc_optimal'] * 100:.2f}%)",
            "", "With optimal threshold:", r["report"], "",
            "Prediction distribution (optimal threshold):",
            f"  Predicted 0: {r['n_pred'][0]}", f"  Predicted 1: {r['n_pred'][1]}",
            "True distribution:",
            f"  True 0: {r['n_true'][0]}", f"  True 1: {r['n_true'][1]}"])

    def plot_all(self, X_test, y_test, r):
        out = self.output_dir
        cm, thr = r["confusion_matrix"], r["threshold"]

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.figure.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(2), yticks=np.arange(2),
               xticklabels=["Non-Planet", "Planet"],
               yticklabels=["Non-Planet", "Planet"],
               xlabel="Predicted", ylabel="True",
               title=f"Confusion Matrix (threshold={thr:.3f})")
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                pct = cm[i, j] / total * 100 if total > 0 else 0.0
                ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center",
                        va="center", color="black", fontsize=10)
        plt.tight_layout()
        plt.savefig(out / "confusion_matrix_final.png", dpi=300)
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        h = self.history.history
        for k, (metric, title) in enumerate([("loss", "Loss"),
                                             ("accuracy", "Accuracy"),
                                             ("auc", "AUC"),
                                             ("recall", "Recall")]):
            ax = axes[k // 2, k % 2]
            if metric in h and f"val_{metric}" in h:
                ax.plot(h[metric], label="Train", linewidth=2)
                ax.plot(h[f"val_{metric}"], label="Val", linewidth=2)
                ax.set_xlabel("Epoch")
                ax.set_ylabel(title)
                ax.set_title(f"{title} vs Epoch", fontweight="bold")
                ax.legend()
                ax.grid(alpha=0.3)
        plt.suptitle("Training History - Final Model", fontsize=14,
                     fontweight="bold")
        plt.tight_layout()
        plt.savefig(out / "training_history_final.png", dpi=300)
        plt.close(fig)

        self.plot_lightcurves(X_test, y_test, r)

    def plot_lightcurves(self, X_test, y_test, r):
        pred, proba, thr = r["pred"], r["proba"], r["threshold"]
        n = min(self.n_plot_samples, len(X_test))
        groups = [np.where((y_test == 1) & (pred == 1))[0],
                  np.where((y_test == 1) & (pred == 0))[0],
                  np.where((y_test == 0) & (pred == 0))[0],
                  np.where((y_test == 0) & (pred == 1))[0]]
        sel = []
        for g in groups:
            if len(g) > 0:
                sel.extend(np.random.choice(g, min(max(1, n // 4), len(g)),
                                            replace=False))
        while len(sel) < n:
            rest = list(set(range(len(y_test))) - set(sel))
            if not rest:
                break
            sel.append(np.random.choice(rest))
        sel = np.array(sel[:n])

        n_rows = (n + 1) // 2
        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 4 * n_rows))
        axes = np.atleast_1d(axes).flatten()
        for ax, idx in zip(axes, sel):
            flux = self.scaler.inverse_transform(
                X_test[idx].reshape(1, -1)).flatten()
            m = self.metadata_test.loc[idx]
            ok = y_test[idx] == pred[idx]
            color = "green" if ok else "red"
            ax.errorbar(np.arange(len(flux)), flux, yerr=self.X_err_test[idx],
                        fmt="o", markersize=2, ecolor="gray", elinewidth=0.5,
                        capsize=0, alpha=0.6, label="Data")
            ax.axhline(np.median(flux), linestyle="--", linewidth=1,
                       alpha=0.7, label="Baseline")
            ax.set_xlabel("Time Bin", fontsize=10, fontweight="bold")
            ax.set_ylabel("Flux (original scale)", fontsize=10,
                          fontweight="bold")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
            t = "Transit" if y_test[idx] == 1 else "Non-Transit"
            p = "Transit" if pred[idx] == 1 else "Non-Transit"
            ax.set_title(
                f"TOI {m['toi_name']} (TIC {m['tic']}, {m['disp']}) - "
                f"TESS Sector {m['sector']}\nTrue: {t} | Pred: {p} "
                f"(p={proba[idx]:.3f}) {'✓' if ok else '✗'}",
                fontsize=10, fontweight="bold", color=color, pad=10)
            for s in ax.spines.values():
                s.set_edgecolor(color)
                s.set_linewidth(2.0)
        for ax in axes[len(sel):]:
            ax.axis("off")
        plt.suptitle(f"Sample Light-curve Predictions (Threshold={thr:.3f})",
                     fontsize=14, fontweight="bold", y=0.995)
        plt.tight_layout()
        plt.savefig(self.output_dir / "sample_lightcurves_predictions.png",
                    dpi=300, bbox_inches="tight")
        plt.close(fig)
    
    def run(self):
        """Full pipeline: load, build, train, evaluate, save everything."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        X_train, X_test, y_train, y_test = self.load_data()
        # as in the notebook, the test set is used as validation data
        self.fit(X_train, y_train, X_test, y_test)
        results = self.evaluate(X_test, y_test)

        text = self.format_report(results)
        print(text)
        (self.output_dir / "report_CNN.txt").write_text(text)

        self.plot_all(X_test, y_test, results)
        self.model.save(self.output_dir / "tess_model_final.keras")
        np.save(self.output_dir / "optimal_threshold.npy", results["threshold"])
        print(f"\nResults saved in {self.output_dir}/")
        return results
