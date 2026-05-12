"""
============================================
preprocessing.py - Module tiền xử lý dữ liệu
============================================
Khóa luận tốt nghiệp: Phát hiện giao dịch gian lận
dựa trên mạng Neural đồ thị (GNN)

Module này chứa các hàm tiền xử lý dữ liệu IEEE-CIS:
- Xử lý giá trị thiếu (missing values)
- Mã hóa biến phân loại (categorical encoding)
- Feature engineering cơ bản
- Chuẩn hóa và chia tập dữ liệu
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Dict, Optional

from src.utils import CONFIG, set_seed, reduce_memory_usage, get_feature_groups


# ============================================
# 1. XỬ LÝ GIÁ TRỊ THIẾU (MISSING VALUES)
# ============================================

def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Phân tích giá trị thiếu trong DataFrame.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame cần phân tích
    
    Returns
    -------
    pd.DataFrame
        Bảng thống kê missing values cho từng cột
    """
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    
    result = pd.DataFrame({
        "Số lượng thiếu": missing,
        "Tỷ lệ thiếu (%)": missing_pct.round(2),
        "Kiểu dữ liệu": df.dtypes
    })
    
    result = result[result["Số lượng thiếu"] > 0].sort_values(
        "Tỷ lệ thiếu (%)", ascending=False
    )
    
    print(f"📊 Tổng số cột có missing values: {len(result)}/{df.shape[1]}")
    print(f"   Cột thiếu >50%: {(result['Tỷ lệ thiếu (%)'] > 50).sum()}")
    print(f"   Cột thiếu >90%: {(result['Tỷ lệ thiếu (%)'] > 90).sum()}")
    
    return result


def handle_missing_values(
    df: pd.DataFrame, 
    drop_threshold: float = 0.9,
    numeric_strategy: str = "median",
    categorical_strategy: str = "mode"
) -> pd.DataFrame:
    """
    Xử lý giá trị thiếu cho toàn bộ DataFrame.
    
    Chiến lược:
    1. Loại bỏ cột có tỷ lệ thiếu > drop_threshold
    2. Điền giá trị cho cột số (median/mean)
    3. Điền giá trị cho cột phân loại (mode/"unknown")
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame cần xử lý
    drop_threshold : float
        Ngưỡng tỷ lệ thiếu để loại bỏ cột (mặc định 0.9 = 90%)
    numeric_strategy : str
        Chiến lược cho cột số: "median" hoặc "mean"
    categorical_strategy : str
        Chiến lược cho cột phân loại: "mode" hoặc "unknown"
    
    Returns
    -------
    pd.DataFrame
        DataFrame đã xử lý missing values
    """
    df = df.copy()
    initial_cols = df.shape[1]
    
    # Bước 1: Loại bỏ cột có quá nhiều missing values
    missing_pct = df.isnull().sum() / len(df)
    cols_to_drop = missing_pct[missing_pct > drop_threshold].index.tolist()
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)
        print(f"🗑️  Đã loại bỏ {len(cols_to_drop)} cột có missing > {drop_threshold*100}%")
    
    # Bước 2: Xử lý cột số
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            if numeric_strategy == "median":
                df[col].fillna(df[col].median(), inplace=True)
            elif numeric_strategy == "mean":
                df[col].fillna(df[col].mean(), inplace=True)
            else:
                df[col].fillna(-999, inplace=True)
    
    # Bước 3: Xử lý cột phân loại
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        if df[col].isnull().any():
            if categorical_strategy == "mode":
                mode_val = df[col].mode()
                if len(mode_val) > 0:
                    df[col].fillna(mode_val[0], inplace=True)
                else:
                    df[col].fillna("unknown", inplace=True)
            else:
                df[col].fillna("unknown", inplace=True)
    
    print(f"✅ Xử lý missing values hoàn tất: {initial_cols} → {df.shape[1]} cột")
    print(f"   Remaining missing: {df.isnull().sum().sum()}")
    
    return df


# ============================================
# 2. MÃ HÓA BIẾN PHÂN LOẠI (ENCODING)
# ============================================

def encode_categorical_features(
    df: pd.DataFrame,
    method: str = "label",
    max_cardinality: int = 100
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Mã hóa các biến phân loại thành dạng số.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame cần mã hóa
    method : str
        Phương pháp: "label" (Label Encoding) hoặc "frequency"
    max_cardinality : int
        Số lượng giá trị unique tối đa cho label encoding
    
    Returns
    -------
    Tuple[pd.DataFrame, dict]
        DataFrame đã mã hóa và dictionary các encoder
    """
    df = df.copy()
    encoders = {}
    
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    print(f"🔄 Mã hóa {len(cat_cols)} cột phân loại (phương pháp: {method})")
    
    for col in cat_cols:
        n_unique = df[col].nunique()
        
        if method == "label" or n_unique <= max_cardinality:
            le = LabelEncoder()
            # Xử lý giá trị mới (unseen) bằng cách thêm "unknown"
            df[col] = df[col].astype(str)
            le.fit(df[col])
            df[col] = le.transform(df[col])
            encoders[col] = le
            
        elif method == "frequency":
            # Frequency encoding: thay giá trị bằng tần suất xuất hiện
            freq_map = df[col].value_counts(normalize=True).to_dict()
            df[col] = df[col].map(freq_map).astype(np.float32)
    
    print(f"✅ Đã mã hóa {len(cat_cols)} cột phân loại")
    
    return df, encoders


# ============================================
# 3. FEATURE ENGINEERING CƠ BẢN
# ============================================

def create_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tạo các features cơ bản từ dữ liệu giao dịch.
    
    Các features được tạo:
    - TransactionAmt_log: log transform của số tiền
    - TransactionAmt_decimal: phần thập phân
    - Hour, DayOfWeek: trích xuất từ TransactionDT
    - Card_combination: kết hợp thông tin thẻ
    - Email features: trích xuất domain
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame IEEE-CIS
    
    Returns
    -------
    pd.DataFrame
        DataFrame với các features mới
    """
    df = df.copy()
    n_features_before = df.shape[1]
    
    # --- 3.1 Features từ TransactionAmt ---
    df["TransactionAmt_log"] = np.log1p(df["TransactionAmt"])
    df["TransactionAmt_decimal"] = (
        (df["TransactionAmt"] - df["TransactionAmt"].astype(int)) * 1000
    ).astype(int)
    df["TransactionAmt_is_round"] = (
        df["TransactionAmt"] == df["TransactionAmt"].astype(int)
    ).astype(int)
    
    # --- 3.2 Features từ TransactionDT ---
    # TransactionDT là giây kể từ một mốc thời gian tham chiếu
    START_DATE = "2017-12-01"
    df["TransactionDT_days"] = df["TransactionDT"] / (24 * 60 * 60)
    df["Hour"] = np.floor(df["TransactionDT"] / 3600) % 24
    df["DayOfWeek"] = np.floor(df["TransactionDT"] / (3600 * 24)) % 7
    df["DayOfMonth"] = np.floor(df["TransactionDT"] / (3600 * 24)) % 30
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
    df["IsNight"] = ((df["Hour"] >= 22) | (df["Hour"] <= 6)).astype(int)
    
    # --- 3.3 Features từ Card ---
    if "card1" in df.columns and "card2" in df.columns:
        df["card1_card2"] = df["card1"].astype(str) + "_" + df["card2"].astype(str)
    
    # --- 3.4 Features từ Email ---
    for col in ["P_emaildomain", "R_emaildomain"]:
        if col in df.columns:
            df[f"{col}_suffix"] = df[col].astype(str).apply(
                lambda x: x.split(".")[-1] if "." in str(x) else "unknown"
            )
            df[f"{col}_is_free"] = df[col].astype(str).apply(
                lambda x: 1 if any(p in str(x).lower() 
                                   for p in ["gmail", "yahoo", "hotmail", "outlook"]) 
                else 0
            )
    
    # --- 3.5 Aggregation features ---
    # Trung bình số tiền theo card1
    if "card1" in df.columns:
        card1_amt = df.groupby("card1")["TransactionAmt"].agg(["mean", "std", "count"])
        card1_amt.columns = ["card1_amt_mean", "card1_amt_std", "card1_amt_count"]
        df = df.merge(card1_amt, on="card1", how="left")
        df["card1_amt_deviation"] = (
            (df["TransactionAmt"] - df["card1_amt_mean"]) / 
            (df["card1_amt_std"] + 1e-8)
        )
    
    # Trung bình số tiền theo addr1
    if "addr1" in df.columns:
        addr1_amt = df.groupby("addr1")["TransactionAmt"].agg(["mean", "count"])
        addr1_amt.columns = ["addr1_amt_mean", "addr1_amt_count"]
        df = df.merge(addr1_amt, on="addr1", how="left")
    
    n_features_after = df.shape[1]
    print(f"✅ Feature engineering: {n_features_before} → {n_features_after} features "
          f"(+{n_features_after - n_features_before} mới)")
    
    return df


# ============================================
# 4. CHUẨN HÓA VÀ CHIA DỮ LIỆU
# ============================================

def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Lấy danh sách các cột features (loại bỏ target, ID).
    
    Parameters
    ----------
    df : pd.DataFrame
    
    Returns
    -------
    List[str]
        Danh sách tên cột features
    """
    exclude_cols = ["TransactionID", "isFraud", "TransactionDT"]
    feature_cols = [c for c in df.columns 
                    if c not in exclude_cols 
                    and df[c].dtype != "object"]
    return feature_cols


def prepare_train_test(
    df: pd.DataFrame,
    test_size: float = None,
    val_size: float = None,
    temporal_split: bool = True
) -> dict:
    """
    Chia dữ liệu thành tập train/validation/test.
    
    Hỗ trợ 2 phương pháp:
    1. Temporal split: chia theo thời gian (phù hợp thực tế)
    2. Random split: chia ngẫu nhiên có stratify
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame đã xử lý
    test_size : float
        Tỷ lệ tập test
    val_size : float
        Tỷ lệ tập validation
    temporal_split : bool
        Sử dụng temporal split (True) hay random split (False)
    
    Returns
    -------
    dict
        Dictionary chứa X_train, X_val, X_test, y_train, y_val, y_test
    """
    if test_size is None:
        test_size = CONFIG["test_size"]
    if val_size is None:
        val_size = CONFIG["val_size"]
    
    set_seed()
    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df["isFraud"]
    
    if temporal_split and "TransactionDT" in df.columns:
        # Temporal split: chia theo thời gian giao dịch
        print("📅 Sử dụng Temporal Split (chia theo thời gian)")
        
        df_sorted = df.sort_values("TransactionDT").reset_index(drop=True)
        n = len(df_sorted)
        
        train_end = int(n * (1 - test_size - val_size))
        val_end = int(n * (1 - test_size))
        
        X = df_sorted[feature_cols]
        y = df_sorted["isFraud"]
        
        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
        X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]
    else:
        # Random split với stratify
        print("🔀 Sử dụng Random Stratified Split")
        
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, 
            stratify=y, random_state=CONFIG["random_seed"]
        )
        
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio,
            stratify=y_temp, random_state=CONFIG["random_seed"]
        )
    
    result = {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "feature_cols": feature_cols,
    }
    
    print(f"\n📊 Kích thước các tập dữ liệu:")
    print(f"   Train: {X_train.shape[0]:>8,} ({y_train.mean():.4f} fraud)")
    print(f"   Val:   {X_val.shape[0]:>8,} ({y_val.mean():.4f} fraud)")
    print(f"   Test:  {X_test.shape[0]:>8,} ({y_test.mean():.4f} fraud)")
    
    return result


def scale_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame, 
    X_test: pd.DataFrame,
    method: str = "robust"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, object]:
    """
    Chuẩn hóa features sử dụng Scaler.
    
    Parameters
    ----------
    X_train, X_val, X_test : pd.DataFrame
    method : str
        "standard" hoặc "robust"
    
    Returns
    -------
    Tuple
        X_train_scaled, X_val_scaled, X_test_scaled, scaler
    """
    if method == "standard":
        scaler = StandardScaler()
    else:
        scaler = RobustScaler()
    
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val),
        columns=X_val.columns,
        index=X_val.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    
    print(f"✅ Chuẩn hóa features hoàn tất (phương pháp: {method})")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


# ============================================
# 5. XỬ LÝ MẤT CÂN BẰNG DỮ LIỆU
# ============================================

def handle_class_imbalance(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    method: str = "smote",
    sampling_strategy: float = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Xử lý mất cân bằng lớp trên tập train.
    
    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series
    method : str
        "smote", "undersample", hoặc "combined"
    sampling_strategy : float
        Tỷ lệ minority/majority mong muốn
    
    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
        X_train_resampled, y_train_resampled
    """
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.combine import SMOTETomek
    
    if sampling_strategy is None:
        sampling_strategy = CONFIG["smote_sampling_strategy"]
    
    print(f"\n⚖️  Xử lý mất cân bằng (phương pháp: {method})")
    print(f"   Trước: {len(y_train):,} mẫu "
          f"(Fraud: {y_train.sum():,}, Legit: {(~y_train.astype(bool)).sum():,})")
    
    if method == "smote":
        sampler = SMOTE(
            sampling_strategy=sampling_strategy,
            random_state=CONFIG["random_seed"],
            n_jobs=-1
        )
    elif method == "undersample":
        sampler = RandomUnderSampler(
            sampling_strategy=sampling_strategy,
            random_state=CONFIG["random_seed"]
        )
    elif method == "combined":
        sampler = SMOTETomek(
            sampling_strategy=sampling_strategy,
            random_state=CONFIG["random_seed"],
            n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    
    X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
    
    # Chuyển về DataFrame/Series
    X_resampled = pd.DataFrame(X_resampled, columns=X_train.columns)
    y_resampled = pd.Series(y_resampled, name="isFraud")
    
    print(f"   Sau:  {len(y_resampled):,} mẫu "
          f"(Fraud: {y_resampled.sum():,}, Legit: {(~y_resampled.astype(bool)).sum():,})")
    
    return X_resampled, y_resampled
