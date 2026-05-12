"""
============================================
ml_models.py - Module huấn luyện mô hình ML
============================================
Khóa luận tốt nghiệp: Phát hiện giao dịch gian lận
dựa trên mạng Neural đồ thị (GNN)

Module này chứa:
- Định nghĩa các mô hình ML (DT, RF, XGBoost, LightGBM, KNN, NB, Bagging)
- Hàm huấn luyện và đánh giá
- Hàm so sánh kết quả giữa các mô hình
- Visualization kết quả
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from time import time

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, 
    BaggingClassifier,
    GradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)

from src.utils import CONFIG, FIGURES_DIR, RESULTS_DIR, print_separator


# ============================================
# 1. ĐỊNH NGHĨA CÁC MÔ HÌNH ML
# ============================================

def get_models(class_weight: str = "balanced") -> Dict[str, object]:
    """
    Trả về dictionary chứa tất cả các mô hình ML cần huấn luyện.
    
    Mỗi mô hình đã được cấu hình với các hyperparameters phù hợp
    cho bài toán fraud detection (mất cân bằng dữ liệu).
    
    Parameters
    ----------
    class_weight : str
        Phương pháp xử lý mất cân bằng: "balanced" hoặc None
    
    Returns
    -------
    Dict[str, object]
        Dictionary mapping tên model → model instance
    """
    seed = CONFIG["random_seed"]
    
    models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            class_weight=class_weight,
            random_state=seed
        ),
        
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight=class_weight,
            random_state=seed,
            n_jobs=-1
        ),
        
        "KNN": KNeighborsClassifier(
            n_neighbors=7,
            weights="distance",
            n_jobs=-1
        ),
        
        "Naive Bayes": GaussianNB(),
        
        "Bagging": BaggingClassifier(
            n_estimators=100,
            max_samples=0.8,
            max_features=0.8,
            random_state=seed,
            n_jobs=-1
        ),
    }
    
    # XGBoost (import riêng vì có thể chưa cài)
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=20,  # Xử lý mất cân bằng
            eval_metric="auc",
            use_label_encoder=False,
            random_state=seed,
            n_jobs=-1
        )
    except ImportError:
        print("⚠️  XGBoost chưa được cài đặt, bỏ qua")
    
    # LightGBM
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            # scale_pos_weight sẽ được tính tự động trong train_single_model
            min_child_samples=50,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1
        )
    except ImportError:
        print("⚠️  LightGBM chưa được cài đặt, bỏ qua")
    
    return models


# ============================================
# 2. HUẤN LUYỆN VÀ ĐÁNH GIÁ MÔ HÌNH
# ============================================

def evaluate_model(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    y_prob: np.ndarray = None
) -> Dict[str, float]:
    """
    Đánh giá mô hình với các metrics phù hợp cho fraud detection.
    
    Parameters
    ----------
    y_true : array-like
        Nhãn thực tế
    y_pred : array-like
        Nhãn dự đoán
    y_prob : array-like, optional
        Xác suất dự đoán (cho AUC)
    
    Returns
    -------
    dict
        Dictionary chứa các metrics
    """
    metrics = {
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
    }
    
    if y_prob is not None:
        try:
            metrics["AUC-ROC"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["AUC-ROC"] = 0.0
        
        try:
            metrics["AUC-PR"] = average_precision_score(y_true, y_prob)
        except ValueError:
            metrics["AUC-PR"] = 0.0
    
    return metrics


def train_single_model(
    model,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame = None,
    y_val: pd.Series = None,
    X_test: pd.DataFrame = None,
    y_test: pd.Series = None,
    verbose: bool = True
) -> Dict:
    """
    Huấn luyện và đánh giá một mô hình ML.
    
    Parameters
    ----------
    model : sklearn estimator
        Mô hình cần huấn luyện
    model_name : str
        Tên mô hình
    X_train, y_train : training data
    X_val, y_val : validation data (optional)
    X_test, y_test : test data (optional)
    verbose : bool
    
    Returns
    -------
    dict
        Kết quả bao gồm model, metrics, thời gian
    """
    if verbose:
        print(f"\n{'='*50}")
        print(f"🔄 Huấn luyện: {model_name}")
        print(f"{'='*50}")
    
    # Xử lý NaN/inf trong dữ liệu trước khi train
    X_train_clean = X_train.copy()
    X_train_clean = X_train_clean.replace([np.inf, -np.inf], np.nan)
    X_train_clean = X_train_clean.fillna(0)
    
    X_val_clean = None
    if X_val is not None:
        X_val_clean = X_val.copy()
        X_val_clean = X_val_clean.replace([np.inf, -np.inf], np.nan)
        X_val_clean = X_val_clean.fillna(0)
    
    X_test_clean = None
    if X_test is not None:
        X_test_clean = X_test.copy()
        X_test_clean = X_test_clean.replace([np.inf, -np.inf], np.nan)
        X_test_clean = X_test_clean.fillna(0)
    
    # Huấn luyện
    start_time = time()
    
    try:
        # Tính scale_pos_weight tự động cho LightGBM
        if model_name == "LightGBM":
            ratio = int((y_train == 0).sum() / max((y_train == 1).sum(), 1))
            model.set_params(scale_pos_weight=ratio)
            print(f"   scale_pos_weight={ratio} (tự động từ dữ liệu)")
        
        # XGBoost hỗ trợ early stopping
        if model_name == "XGBoost" and X_val_clean is not None:
            model.fit(
                X_train_clean, y_train,
                eval_set=[(X_val_clean, y_val)],
                verbose=False
            )
        else:
            # LightGBM và các model khác: train bình thường (không early stopping)
            model.fit(X_train_clean, y_train)
    except Exception as e:
        print(f"   ⚠️  Early stopping failed, training without it: {e}")
        model.fit(X_train_clean, y_train)
    
    train_time = time() - start_time
    
    result = {
        "model": model,
        "model_name": model_name,
        "train_time": train_time,
    }
    
    # Đánh giá trên validation set
    if X_val_clean is not None and y_val is not None:
        y_val_pred = model.predict(X_val_clean)
        y_val_prob = model.predict_proba(X_val_clean)[:, 1] if hasattr(model, "predict_proba") else None
        result["val_metrics"] = evaluate_model(y_val, y_val_pred, y_val_prob)
        result["y_val_pred"] = y_val_pred
        result["y_val_prob"] = y_val_prob
    
    # Đánh giá trên test set
    if X_test_clean is not None and y_test is not None:
        y_test_pred = model.predict(X_test_clean)
        y_test_prob = model.predict_proba(X_test_clean)[:, 1] if hasattr(model, "predict_proba") else None
        result["test_metrics"] = evaluate_model(y_test, y_test_pred, y_test_prob)
        result["y_test_pred"] = y_test_pred
        result["y_test_prob"] = y_test_prob
    
    if verbose:
        print(f"   ⏱️  Thời gian train: {train_time:.1f}s")
        if "val_metrics" in result:
            m = result["val_metrics"]
            auc_roc = f"{m['AUC-ROC']:.4f}" if "AUC-ROC" in m else "N/A"
            auc_pr = f"{m['AUC-PR']:.4f}" if "AUC-PR" in m else "N/A"
            print(f"   📊 Validation: F1={m['F1-Score']:.4f}, AUC-ROC={auc_roc}, AUC-PR={auc_pr}")
        if "test_metrics" in result:
            m = result["test_metrics"]
            auc_roc = f"{m['AUC-ROC']:.4f}" if "AUC-ROC" in m else "N/A"
            auc_pr = f"{m['AUC-PR']:.4f}" if "AUC-PR" in m else "N/A"
            print(f"   📊 Test:       F1={m['F1-Score']:.4f}, AUC-ROC={auc_roc}, AUC-PR={auc_pr}")
    
    return result


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame = None,
    y_val: pd.Series = None,
    X_test: pd.DataFrame = None,
    y_test: pd.Series = None,
    scenario_name: str = "default"
) -> Dict[str, Dict]:
    """
    Huấn luyện TẤT CẢ các mô hình ML và trả về kết quả tổng hợp.
    
    Parameters
    ----------
    X_train, y_train : training data
    X_val, y_val : validation data
    X_test, y_test : test data
    scenario_name : str
        Tên kịch bản (vd: "tabular_only", "graph_only", "combined")
    
    Returns
    -------
    Dict[str, Dict]
        Dictionary mapping tên model → kết quả
    """
    print_separator(f"HUẤN LUYỆN MÔ HÌNH - Kịch bản: {scenario_name}")
    
    models = get_models()
    all_results = {}
    
    for model_name, model in models.items():
        try:
            result = train_single_model(
                model, model_name,
                X_train, y_train,
                X_val, y_val,
                X_test, y_test
            )
            result["scenario"] = scenario_name
            all_results[model_name] = result
        except Exception as e:
            print(f"❌ Lỗi khi train {model_name}: {e}")
            continue
    
    return all_results


# ============================================
# 3. BẢNG SO SÁNH KẾT QUẢ
# ============================================

def create_comparison_table(
    all_results: Dict[str, Dict],
    metric_set: str = "test"
) -> pd.DataFrame:
    """
    Tạo bảng so sánh kết quả giữa các mô hình.
    
    Parameters
    ----------
    all_results : dict
        Kết quả từ train_all_models()
    metric_set : str
        "test" hoặc "val"
    
    Returns
    -------
    pd.DataFrame
        Bảng so sánh
    """
    metric_key = f"{metric_set}_metrics"
    rows = []
    
    for model_name, result in all_results.items():
        if metric_key in result:
            row = {"Model": model_name}
            row.update(result[metric_key])
            row["Train Time (s)"] = round(result["train_time"], 1)
            if "scenario" in result:
                row["Scenario"] = result["scenario"]
            rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Sắp xếp theo F1-Score giảm dần
    if "F1-Score" in df.columns:
        df = df.sort_values("F1-Score", ascending=False).reset_index(drop=True)
    
    # Format số
    for col in ["Precision", "Recall", "F1-Score", "AUC-ROC", "AUC-PR"]:
        if col in df.columns:
            df[col] = df[col].round(4)
    
    return df


def create_multi_scenario_comparison(
    scenario_results: Dict[str, Dict[str, Dict]],
    metric_set: str = "test"
) -> pd.DataFrame:
    """
    Tạo bảng so sánh giữa nhiều kịch bản (Tabular, Graph, Combined).
    
    Parameters
    ----------
    scenario_results : dict
        Dict mapping tên kịch bản → kết quả train_all_models()
    metric_set : str
    
    Returns
    -------
    pd.DataFrame
    """
    all_rows = []
    
    for scenario_name, results in scenario_results.items():
        df_scenario = create_comparison_table(results, metric_set)
        df_scenario["Scenario"] = scenario_name
        all_rows.append(df_scenario)
    
    df = pd.concat(all_rows, ignore_index=True)
    df = df.sort_values(["Model", "Scenario"]).reset_index(drop=True)
    
    return df


# ============================================
# 4. VISUALIZATION KẾT QUẢ
# ============================================

def plot_confusion_matrix(
    y_true: np.ndarray, 
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: str = None
):
    """
    Vẽ confusion matrix.
    
    Parameters
    ----------
    y_true, y_pred : nhãn thực và dự đoán
    model_name : str
    save_path : str, optional
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues",
        xticklabels=["Hợp lệ", "Gian lận"],
        yticklabels=["Hợp lệ", "Gian lận"],
        ax=ax
    )
    ax.set_xlabel("Dự đoán", fontsize=12)
    ax.set_ylabel("Thực tế", fontsize=12)
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=14)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Đã lưu: {save_path}")
    
    plt.show()


def plot_roc_curves(
    results: Dict[str, Dict],
    y_true: np.ndarray,
    save_path: str = None
):
    """
    Vẽ ROC curves cho tất cả các mô hình.
    
    Parameters
    ----------
    results : dict
        Kết quả từ train_all_models()
    y_true : array-like
        Nhãn thực tế (test set)
    save_path : str, optional
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))
    
    for (model_name, result), color in zip(results.items(), colors):
        if "y_test_prob" in result and result["y_test_prob"] is not None:
            fpr, tpr, _ = roc_curve(y_true, result["y_test_prob"])
            auc = result["test_metrics"].get("AUC-ROC", 0)
            ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.4f})", 
                    color=color, linewidth=2)
    
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve - So sánh các mô hình", fontsize=14)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Đã lưu: {save_path}")
    
    plt.show()


def plot_precision_recall_curves(
    results: Dict[str, Dict],
    y_true: np.ndarray,
    save_path: str = None
):
    """
    Vẽ Precision-Recall curves cho tất cả các mô hình.
    
    PR curve đặc biệt hữu ích cho dữ liệu mất cân bằng 
    vì nó tập trung vào lớp minority (fraud).
    
    Parameters
    ----------
    results : dict
    y_true : array-like
    save_path : str, optional
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))
    
    for (model_name, result), color in zip(results.items(), colors):
        if "y_test_prob" in result and result["y_test_prob"] is not None:
            precision, recall, _ = precision_recall_curve(y_true, result["y_test_prob"])
            auc_pr = result["test_metrics"].get("AUC-PR", 0)
            ax.plot(recall, precision, label=f"{model_name} (AP={auc_pr:.4f})",
                    color=color, linewidth=2)
    
    # Baseline = tỷ lệ fraud
    baseline = y_true.mean()
    ax.axhline(y=baseline, color="k", linestyle="--", alpha=0.5, label=f"Baseline ({baseline:.4f})")
    
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve - So sánh các mô hình", fontsize=14)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Đã lưu: {save_path}")
    
    plt.show()


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    metrics: List[str] = None,
    save_path: str = None
):
    """
    Vẽ biểu đồ so sánh các mô hình theo nhiều metrics.
    
    Parameters
    ----------
    comparison_df : pd.DataFrame
        Bảng so sánh từ create_comparison_table()
    metrics : list, optional
        Danh sách metrics cần vẽ
    save_path : str, optional
    """
    if metrics is None:
        metrics = ["Precision", "Recall", "F1-Score", "AUC-ROC", "AUC-PR"]
    
    metrics = [m for m in metrics if m in comparison_df.columns]
    
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 6))
    if len(metrics) == 1:
        axes = [axes]
    
    colors = sns.color_palette("husl", len(comparison_df))
    
    for ax, metric in zip(axes, metrics):
        bars = ax.barh(comparison_df["Model"], comparison_df[metric], color=colors)
        ax.set_xlabel(metric)
        ax.set_title(metric, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.grid(axis="x", alpha=0.3)
        
        # Thêm giá trị trên bar
        for bar, val in zip(bars, comparison_df[metric]):
            ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", fontsize=9)
    
    plt.suptitle("So sánh hiệu năng các mô hình ML", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Đã lưu: {save_path}")
    
    plt.show()


def plot_scenario_comparison(
    multi_df: pd.DataFrame,
    metric: str = "F1-Score",
    save_path: str = None
):
    """
    Vẽ biểu đồ so sánh giữa các kịch bản (Tabular vs Graph vs Combined).
    
    Parameters
    ----------
    multi_df : pd.DataFrame
        Bảng so sánh đa kịch bản
    metric : str
    save_path : str, optional
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    pivot = multi_df.pivot(index="Model", columns="Scenario", values=metric)
    pivot.plot(kind="bar", ax=ax, width=0.8)
    
    ax.set_ylabel(metric, fontsize=12)
    ax.set_title(f"So sánh {metric} giữa các kịch bản", fontsize=14, fontweight="bold")
    ax.legend(title="Kịch bản")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=45, ha="right")
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Đã lưu: {save_path}")
    
    plt.show()


def plot_feature_importance(
    model,
    feature_names: List[str],
    top_n: int = 20,
    model_name: str = "Model",
    save_path: str = None
):
    """
    Vẽ feature importance cho tree-based models.
    
    Parameters
    ----------
    model : sklearn estimator
        Mô hình có feature_importances_
    feature_names : list
        Tên features
    top_n : int
        Số features hiển thị
    model_name : str
    save_path : str, optional
    """
    if not hasattr(model, "feature_importances_"):
        print(f"⚠️  {model_name} không hỗ trợ feature importance")
        return
    
    importance = pd.Series(model.feature_importances_, index=feature_names)
    importance = importance.nlargest(top_n)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Tô màu khác cho graph features
    colors = ["#e74c3c" if "graph_" in feat else "#3498db" 
              for feat in importance.index]
    
    importance.plot(kind="barh", ax=ax, color=colors)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importance - {model_name}", fontsize=14)
    ax.grid(axis="x", alpha=0.3)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#3498db", label="Tabular Feature"),
        Patch(facecolor="#e74c3c", label="Graph Feature")
    ]
    ax.legend(handles=legend_elements, loc="lower right")
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Đã lưu: {save_path}")
    
    plt.show()
