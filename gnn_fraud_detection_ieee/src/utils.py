"""
============================================
utils.py - Module tiện ích chung
============================================
Khóa luận tốt nghiệp: Phát hiện giao dịch gian lận
dựa trên mạng Neural đồ thị (GNN)

Module này chứa các hàm tiện ích dùng chung cho toàn bộ project:
- Cấu hình đường dẫn và tham số
- Hàm load/save dữ liệu
- Hàm thiết lập seed cho reproducibility
- Hàm logging và hiển thị thông tin
"""

import os
import random
import logging
import pickle
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

# ============================================
# 1. CẤU HÌNH ĐƯỜNG DẪN (PATH CONFIGURATION)
# ============================================

# Thư mục gốc của project
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# Các đường dẫn chính
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"
NEO4J_DIR = PROJECT_ROOT / "neo4j"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = OUTPUT_DIR / "models"
FIGURES_DIR = OUTPUT_DIR / "figures"
RESULTS_DIR = OUTPUT_DIR / "results"

# Tạo thư mục output nếu chưa tồn tại
for dir_path in [OUTPUT_DIR, MODELS_DIR, FIGURES_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


# ============================================
# 2. CẤU HÌNH THAM SỐ (HYPERPARAMETERS)
# ============================================

CONFIG = {
    # Tham số dữ liệu
    "random_seed": 42,
    "test_size": 0.2,
    "val_size": 0.1,
    
    # Tham số Neo4j
    "neo4j_uri": "bolt://localhost:7687",
    "neo4j_user": "neo4j",
    "neo4j_password": "12345678",  # Thay đổi khi sử dụng
    "neo4j_database": "dbieee",   # Tên database Neo4j
    
    # Tham số ML
    "n_folds": 5,
    "early_stopping_rounds": 50,
    
    # Tham số GNN
    "gnn_hidden_dim": 128,
    "gnn_num_layers": 3,
    "gnn_dropout": 0.3,
    "gnn_lr": 0.001,
    "gnn_epochs": 200,
    "gnn_patience": 20,
    
    # Tham số xử lý mất cân bằng
    "smote_sampling_strategy": 0.5,
}


# ============================================
# 3. THIẾT LẬP SEED CHO REPRODUCIBILITY
# ============================================

def set_seed(seed: int = None):
    """
    Thiết lập random seed cho tất cả các thư viện để đảm bảo 
    kết quả có thể tái tạo (reproducibility).
    
    Parameters
    ----------
    seed : int, optional
        Giá trị seed. Mặc định sử dụng CONFIG["random_seed"]
    """
    if seed is None:
        seed = CONFIG["random_seed"]
    
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    # Thiết lập seed cho PyTorch nếu có
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    
    print(f"✅ Random seed đã được thiết lập: {seed}")


# ============================================
# 4. HÀM LOAD VÀ SAVE DỮ LIỆU
# ============================================

def load_transaction_data(nrows: int = None) -> pd.DataFrame:
    """
    Load dữ liệu giao dịch từ file CSV.
    
    Parameters
    ----------
    nrows : int, optional
        Số hàng tối đa cần load. None = load toàn bộ.
    
    Returns
    -------
    pd.DataFrame
        DataFrame chứa dữ liệu giao dịch
    """
    filepath = DATA_DIR / "train_transaction.csv"
    print(f"📂 Đang load dữ liệu giao dịch từ: {filepath}")
    df = pd.read_csv(filepath, nrows=nrows)
    print(f"   Shape: {df.shape}")
    return df


def load_identity_data(nrows: int = None) -> pd.DataFrame:
    """
    Load dữ liệu danh tính từ file CSV.
    
    Parameters
    ----------
    nrows : int, optional
        Số hàng tối đa cần load. None = load toàn bộ.
    
    Returns
    -------
    pd.DataFrame
        DataFrame chứa dữ liệu danh tính
    """
    filepath = DATA_DIR / "train_identity.csv"
    print(f"📂 Đang load dữ liệu danh tính từ: {filepath}")
    df = pd.read_csv(filepath, nrows=nrows)
    print(f"   Shape: {df.shape}")
    return df


def load_full_dataset(nrows: int = None) -> pd.DataFrame:
    """
    Load và merge dữ liệu giao dịch với dữ liệu danh tính.
    
    Parameters
    ----------
    nrows : int, optional
        Số hàng tối đa cần load từ bảng giao dịch.
    
    Returns
    -------
    pd.DataFrame
        DataFrame đã merge (left join trên TransactionID)
    """
    df_trans = load_transaction_data(nrows=nrows)
    df_id = load_identity_data()
    
    print(f"\n🔗 Đang merge Transaction + Identity...")
    df = df_trans.merge(df_id, on="TransactionID", how="left")
    print(f"   Shape sau merge: {df.shape}")
    print(f"   Tỷ lệ fraud: {df['isFraud'].mean():.4f} ({df['isFraud'].sum():,}/{len(df):,})")
    
    return df


def save_dataframe(df: pd.DataFrame, filename: str, directory: Path = None):
    """
    Lưu DataFrame ra file CSV hoặc Pickle.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame cần lưu
    filename : str
        Tên file (bao gồm extension .csv hoặc .pkl)
    directory : Path, optional
        Thư mục lưu. Mặc định là OUTPUT_DIR
    """
    if directory is None:
        directory = OUTPUT_DIR
    
    filepath = directory / filename
    
    if filename.endswith(".csv"):
        df.to_csv(filepath, index=False)
    elif filename.endswith(".pkl"):
        df.to_pickle(filepath)
    else:
        raise ValueError(f"Unsupported format: {filename}. Use .csv or .pkl")
    
    print(f"💾 Đã lưu DataFrame ({df.shape}) → {filepath}")


def load_dataframe(filename: str, directory: Path = None) -> pd.DataFrame:
    """
    Load DataFrame từ file.
    
    Parameters
    ----------
    filename : str
        Tên file
    directory : Path, optional
        Thư mục chứa file. Mặc định là OUTPUT_DIR
    
    Returns
    -------
    pd.DataFrame
    """
    if directory is None:
        directory = OUTPUT_DIR
    
    filepath = directory / filename
    
    if filename.endswith(".csv"):
        return pd.read_csv(filepath)
    elif filename.endswith(".pkl"):
        return pd.read_pickle(filepath)
    else:
        raise ValueError(f"Unsupported format: {filename}")


def save_model(model, filename: str):
    """
    Lưu model đã train ra file pickle.
    
    Parameters
    ----------
    model : object
        Model cần lưu
    filename : str
        Tên file
    """
    filepath = MODELS_DIR / filename
    with open(filepath, "wb") as f:
        pickle.dump(model, f)
    print(f"💾 Model đã lưu → {filepath}")


def load_model(filename: str):
    """
    Load model từ file pickle.
    
    Parameters
    ----------
    filename : str
        Tên file
    
    Returns
    -------
    object
        Model đã load
    """
    filepath = MODELS_DIR / filename
    with open(filepath, "rb") as f:
        model = pickle.load(f)
    print(f"📂 Model đã load ← {filepath}")
    return model


# ============================================
# 5. HÀM HIỂN THỊ THÔNG TIN
# ============================================

def print_separator(title: str = "", char: str = "=", length: int = 60):
    """In dòng phân cách có tiêu đề."""
    if title:
        padding = (length - len(title) - 2) // 2
        print(f"\n{char * padding} {title} {char * padding}")
    else:
        print(f"\n{char * length}")


def print_dataframe_info(df: pd.DataFrame, name: str = "DataFrame"):
    """
    In thông tin tổng quan về DataFrame.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame cần kiểm tra
    name : str
        Tên hiển thị
    """
    print_separator(name)
    print(f"  Shape: {df.shape}")
    print(f"  Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    print(f"  Missing values: {df.isnull().sum().sum():,} "
          f"({df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100:.1f}%)")
    
    # Thống kê theo kiểu dữ liệu
    dtype_counts = df.dtypes.value_counts()
    print(f"  Data types:")
    for dtype, count in dtype_counts.items():
        print(f"    {dtype}: {count} cột")


def print_class_distribution(y: pd.Series, label_map: dict = None):
    """
    In phân phối nhãn lớp.
    
    Parameters
    ----------
    y : pd.Series
        Cột nhãn
    label_map : dict, optional
        Mapping nhãn. VD: {0: "Legit", 1: "Fraud"}
    """
    if label_map is None:
        label_map = {0: "Hợp lệ (Legit)", 1: "Gian lận (Fraud)"}
    
    print_separator("Phân phối nhãn lớp")
    total = len(y)
    for label, count in y.value_counts().sort_index().items():
        name = label_map.get(label, str(label))
        pct = count / total * 100
        print(f"  {name}: {count:>8,} ({pct:6.2f}%)")
    print(f"  {'Tổng':>20s}: {total:>8,}")
    print(f"  Tỷ lệ imbalance: 1:{total // y.sum():.0f}")


# ============================================
# 6. LOGGING SETUP
# ============================================

def setup_logger(name: str = "ieee_fraud", log_file: str = None) -> logging.Logger:
    """
    Thiết lập logger cho project.
    
    Parameters
    ----------
    name : str
        Tên logger
    log_file : str, optional
        Tên file log. None = chỉ log ra console
    
    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        file_path = OUTPUT_DIR / log_file
        file_handler = logging.FileHandler(file_path)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


# ============================================
# 7. HÀM TIỆN ÍCH KHÁC
# ============================================

def reduce_memory_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Giảm bộ nhớ sử dụng bằng cách downcast kiểu dữ liệu.
    Rất hữu ích cho dataset lớn như IEEE-CIS (>600MB).
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame cần tối ưu
    verbose : bool
        Có in thông tin chi tiết không
    
    Returns
    -------
    pd.DataFrame
        DataFrame đã tối ưu bộ nhớ
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    
    for col in df.columns:
        col_type = df[col].dtype
        
        if col_type != object and col_type.name != 'category':
            c_min = df[col].min()
            c_max = df[col].max()
            
            if str(col_type)[:3] == "int":
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float32)  # float16 gây lỗi, dùng float32
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    
    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    
    if verbose:
        reduction = 100 * (start_mem - end_mem) / start_mem
        print(f"🔧 Giảm bộ nhớ: {start_mem:.1f} MB → {end_mem:.1f} MB "
              f"(giảm {reduction:.1f}%)")
    
    return df


def get_feature_groups(df: pd.DataFrame) -> dict:
    """
    Phân loại các cột trong dataset IEEE-CIS theo nhóm features.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame IEEE-CIS
    
    Returns
    -------
    dict
        Dictionary mapping tên nhóm → list các cột
    """
    cols = df.columns.tolist()
    
    groups = {
        "target": ["isFraud"],
        "id": ["TransactionID"],
        "time": ["TransactionDT"],
        "amount": ["TransactionAmt"],
        "product": ["ProductCD"],
        "card": [c for c in cols if c.startswith("card")],
        "address": [c for c in cols if c.startswith("addr")],
        "distance": [c for c in cols if c.startswith("dist")],
        "email": [c for c in cols if c.endswith("emaildomain")],
        "count": [c for c in cols if c.startswith("C") and c[1:].isdigit()],
        "timedelta": [c for c in cols if c.startswith("D") and c[1:].isdigit()],
        "match": [c for c in cols if c.startswith("M") and c[1:].isdigit()],
        "vesta": [c for c in cols if c.startswith("V") and c[1:].isdigit()],
        "identity": [c for c in cols if c.startswith("id_")],
        "device": ["DeviceType", "DeviceInfo"] if "DeviceType" in cols else [],
    }
    
    return groups


# Suppress warnings cho notebook
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
