from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix,
    precision_recall_curve, roc_curve, average_precision_score, f1_score
)
import matplotlib.pyplot as plt
import numpy as np
import os
import time

plt.rcParams["figure.dpi"] = 120

def _ensure_results_dir():
    os.makedirs("results", exist_ok=True)

def _plot_confusion_matrix_pretty(cm, model_name: str):
    _ensure_results_dir()
    fig = plt.figure()
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"Confusion Matrix (0: Normal, 1: Fraud) — {model_name}")
    plt.colorbar(im)
    xlabels = ["Predicted: 0", "Predicted: 1"]
    ylabels = ["Actual: 0", "Actual: 1"]
    ticks = np.arange(2)
    ax.set_xticks(ticks); ax.set_xticklabels(xlabels)
    ax.set_yticks(ticks); ax.set_yticklabels(ylabels)
    tags = np.array([["TN", "FP"], ["FN", "TP"]])
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i,
                f"{tags[i, j]}\n{cm[i, j]}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )
    ax.set_ylabel("Actual Class")
    ax.set_xlabel("Predicted Class")
    fig.tight_layout()
    out_path = f"results/Confusion_{model_name}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Save] {out_path}")

def _plot_roc_pr(y_true, scores, model_name: str):
    _ensure_results_dir()
    # ROC
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = roc_auc_score(y_true, scores)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve — {model_name}")
    plt.legend(loc="lower right")
    out_path = f"results/ROC_{model_name}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Save] {out_path}")

    # PR
    prec, rec, _ = precision_recall_curve(y_true, scores)
    pr_auc = average_precision_score(y_true, scores)
    plt.figure()
    plt.plot(rec, prec, label=f"AP = {pr_auc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision–Recall Curve — {model_name}")
    plt.legend(loc="lower left")
    out_path = f"results/PR_{model_name}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Save] {out_path}")

def _plot_threshold_f1_curve(y_true, scores, model_name: str):
    _ensure_results_dir()
    prec, rec, thr = precision_recall_curve(y_true, scores)
    valid = ~np.isnan(prec[:-1]) & ~np.isnan(rec[:-1]) & (prec[:-1] + rec[:-1] > 0)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    thr_valid = thr[valid]
    f1_valid = f1[valid]

    best_idx = int(np.argmax(f1_valid))
    best_thr = float(thr_valid[best_idx])
    best_f1 = float(f1_valid[best_idx])

    plt.figure()
    plt.plot(thr_valid, f1_valid, marker=".", linestyle="-")
    plt.axvline(best_thr, linestyle="--")
    plt.title(f"Threshold vs F1 — {model_name}")
    plt.xlabel("Threshold")
    plt.ylabel("F1 Score")
    plt.grid(True, alpha=0.3)
    out_path = f"results/ThresholdF1_{model_name}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Save] {out_path}")

    return best_thr, best_f1

def evaluate_supervised_with_val_threshold(model, X_val, y_val, X_test, y_test, model_name: str):

    t0 = time.perf_counter()

    # scan f1-scores on validation set with threshold from 0-1
    if hasattr(model, "predict_proba"):
        scores_val = model.predict_proba(X_val)[:, 1]
    elif hasattr(model, "decision_function"):
        scores_val = model.decision_function(X_val)
    else:
        scores_val = model.predict(X_val)

    # select threshold on validation set.
    best_thr, best_f1 = _plot_threshold_f1_curve(y_val, scores_val, model_name=f"{model_name}_VAL")

    print(f"[VAL] Best threshold by F1: {best_thr:.6f}, F1={best_f1:.6f}")

    # use this threshold on test set.
    if hasattr(model, "predict_proba"):
        scores_test = model.predict_proba(X_test)[:, 1]
        y_pred_test = (scores_test >= best_thr).astype(int)
    elif hasattr(model, "decision_function"):
        scores_test = model.decision_function(X_test)
        y_pred_test = (scores_test >= best_thr).astype(int)
    else:
        y_pred_test = model.predict(X_test)
        scores_test = y_pred_test

    print(classification_report(y_test, y_pred_test, digits=6))

    #AUC
    try:
        roc_auc = roc_auc_score(y_test, scores_test)
        print("ROC-AUC:", f"{roc_auc:.6f}")
    except Exception:
        print("ROC-AUC: N/A")

    # CM
    cm = confusion_matrix(y_test, y_pred_test)
    _plot_confusion_matrix_pretty(cm, model_name=model_name)

    # ROC / PR
    if np.unique(scores_test).size > 2:
        _plot_roc_pr(y_test, scores_test, model_name=model_name)

    print(f"[Eval SUP] {model_name} used threshold={best_thr:.6f} | time {time.perf_counter() - t0:.2f}s")

def evaluate_isolation_forest(model, X_test, y_test, model_name: str):

    #predict：1=normal，-1=abnormal；-1 means fraud.
    t0 = time.perf_counter()
    y_pred_raw = model.predict(X_test)
    y_pred = (y_pred_raw == -1).astype(int)  # -1 abnormal
    scores = -model.decision_function(X_test) #after adding a '-', score higher, more like fraud, reversely.

    print(classification_report(y_test, y_pred, digits=6))
    roc_auc = roc_auc_score(y_test, scores)
    print("ROC-AUC:", f"{roc_auc:.6f}")

    cm = confusion_matrix(y_test, y_pred)
    _plot_confusion_matrix_pretty(cm, model_name=model_name)
    _plot_roc_pr(y_test, scores, model_name=model_name)

    print(f"[Eval IF] {model_name} time used {time.perf_counter() - t0:.2f}s")