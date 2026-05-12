<![CDATA[<div align="center">

# 🔍 PHÁT HIỆN GIAO DỊCH GIAN LẬN DỰA TRÊN MẠNG NEURAL ĐỒ THỊ

### Fraud Detection Based on Graph Neural Networks

**Khóa luận tốt nghiệp**

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch)
![PyG](https://img.shields.io/badge/PyG-2.3+-3C2179?logo=pyg)
![Neo4j](https://img.shields.io/badge/Neo4j-5.0+-008CC1?logo=neo4j)
![License](https://img.shields.io/badge/License-Academic-green)

</div>

---

## 📋 Mục lục

- [Giới thiệu tổng quan](#-giới-thiệu-tổng-quan)
- [Kiến trúc tổng thể](#-kiến-trúc-tổng-thể)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Mô tả từng Dataset](#-mô-tả-từng-dataset)
- [Các mô hình GNN](#-các-mô-hình-gnn-được-triển-khai)
- [Hướng dẫn cài đặt & chạy](#-hướng-dẫn-cài-đặt--chạy)
- [Kết quả thực nghiệm](#-kết-quả-thực-nghiệm)
- [Công nghệ sử dụng](#-công-nghệ-sử-dụng)
- [Tác giả & Hướng dẫn](#-tác-giả--hướng-dẫn)

---

## 🎯 Giới thiệu tổng quan

### Bài toán nghiên cứu

Gian lận tài chính gây thiệt hại hàng tỷ USD mỗi năm. Các phương pháp Machine Learning truyền thống xử lý từng giao dịch độc lập, **bỏ qua mối quan hệ giữa các thực thể** (thẻ, email, thiết bị, ví tiền điện tử). Khóa luận này nghiên cứu ứng dụng **Mạng Neural Đồ thị (Graph Neural Networks - GNN)** để khai thác cấu trúc quan hệ trong dữ liệu giao dịch, từ đó nâng cao khả năng phát hiện gian lận.

### Mục tiêu

1. **Xây dựng pipeline phát hiện gian lận end-to-end** trên 3 bộ dữ liệu đa dạng
2. **So sánh hiệu quả** giữa ML truyền thống và GNN trong bài toán phát hiện gian lận
3. **Triển khai và đánh giá** nhiều kiến trúc GNN: GCN, GAT, GIN, GraphSAGE, RGCN
4. **Phân tích ảnh hưởng** của đặc trưng đồ thị đến hiệu suất phát hiện gian lận

### Tại sao chọn GNN?

| Đặc điểm | ML truyền thống | GNN |
|-----------|----------------|-----|
| Đầu vào | Bảng (tabular) | Đồ thị (graph) |
| Quan hệ giữa thực thể | ❌ Bỏ qua | ✅ Khai thác |
| Truyền thông tin | Độc lập từng mẫu | Lan truyền qua hàng xóm |
| Phát hiện cộng đồng | Cần feature thủ công | Tự động học |

---

## 🏗️ Kiến trúc tổng thể

```
┌─────────────────────────────────────────────────────────────────┐
│                    PIPELINE TỔNG QUÁT                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐    ┌──────────────┐    ┌───────────────────┐     │
│  │ Raw Data │───▶│ Tiền xử lý   │───▶│ Feature Eng.      │     │
│  │ (CSV)    │    │ Missing/Encode│    │ Tabular + Graph   │     │
│  └──────────┘    └──────────────┘    └─────────┬─────────┘     │
│                                                 │               │
│                    ┌────────────────────────────┼────────┐      │
│                    ▼                            ▼        ▼      │
│           ┌──────────────┐          ┌──────────────────────┐   │
│           │ ML Baseline  │          │   Graph Construction  │   │
│           │ DT/RF/XGB/   │          │   Neo4j / NetworkX /  │   │
│           │ LGBM/KNN/NB  │          │   PyG HeteroData      │   │
│           └──────┬───────┘          └──────────┬───────────┘   │
│                  │                             │               │
│                  │                    ┌────────┴────────┐      │
│                  │                    ▼                 ▼      │
│                  │            ┌────────────┐   ┌────────────┐ │
│                  │            │ GNN Models │   │ Graph Feat. │ │
│                  │            │ GCN/GAT/   │   │ PageRank/   │ │
│                  │            │ GIN/SAGE   │   │ Louvain/... │ │
│                  │            └─────┬──────┘   └──────┬─────┘ │
│                  │                  │                  │       │
│                  ▼                  ▼                  ▼       │
│           ┌─────────────────────────────────────────────────┐  │
│           │          ĐÁNH GIÁ & SO SÁNH                     │  │
│           │   Precision / Recall / F1 / AUC-ROC / AUC-PR   │  │
│           └─────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 Cấu trúc thư mục

```
gnn-fraud-detection/
│
├── 📄 README.md                          # Tài liệu tổng quan (file này)
├── 📄 link_dataset.txt                   # Links tải dataset
│
├── 📂 gnn_fraud_detection_p2p/           # ═══ DATASET 1: P2P ═══
│   ├── p2p_eda.ipynb                     # Phân tích khám phá dữ liệu
│   └── p2p_project.ipynb                 # Pipeline ML + GNN đầy đủ
│
├── 📂 gnn_fraud_detection_elliptic/      # ═══ DATASET 2: ELLIPTIC ═══
│   ├── data/elliptic/                    # Dữ liệu Elliptic Bitcoin
│   ├── elliptic_project.ipynb.ipynb      # Pipeline GNN (GCN, GAT, GIN)
│   └── ml_baseline_notebook.ipynb        # Baseline ML (7 mô hình × 3 kịch bản)
│
└── 📂 gnn_fraud_detection_ieee/          # ═══ DATASET 3: IEEE-CIS ═══
    ├── data/                             # Dữ liệu IEEE-CIS Fraud Detection
    ├── notebooks/
    │   ├── 01_EDA.ipynb                  # Exploratory Data Analysis
    │   ├── 02_Graph_Construction_Neo4j.ipynb  # Xây dựng đồ thị Neo4j
    │   ├── 03_Feature_Engineering.ipynb  # Feature Engineering (Tabular + Graph)
    │   ├── 04_ML_Training.ipynb          # Huấn luyện 7 mô hình ML × 3 kịch bản
    │   ├── 05_Export_Neo4j_to_PyG.ipynb  # Export đồ thị sang PyG HeteroData
    │   └── 06_GNN_Training_Colab.ipynb   # Huấn luyện GNN trên Google Colab
    ├── src/
    │   ├── __init__.py
    │   ├── utils.py                      # Cấu hình, tiện ích chung
    │   ├── preprocessing.py              # Tiền xử lý dữ liệu
    │   ├── graph_features.py             # Trích xuất đặc trưng đồ thị (Neo4j)
    │   ├── ml_models.py                  # Mô hình ML (DT, RF, XGB, LGBM...)
    │   └── gnn_models.py                 # Mô hình GNN (HeteroGAT/SAGE/RGCN)
    ├── neo4j/
    │   ├── import.cypher                 # Script import dữ liệu vào Neo4j
    │   └── queries.cypher               # Cypher queries phân tích đồ thị
    ├── output/
    │   ├── models/                       # Model weights (.pt)
    │   ├── figures/                      # Biểu đồ kết quả
    │   └── results/                      # Metrics (CSV, JSON)
    └── requirements.txt                  # Dependencies
```

---

## 📊 Mô tả từng Dataset

### 1️⃣ P2P Payment Fraud (`gnn_fraud_detection_p2p`)

| Thuộc tính | Chi tiết |
|-----------|---------|
| **Nguồn dữ liệu** | [Google Drive](https://drive.google.com/drive/folders/1LaNFObKnZb1Ty8T7kPLCYlXDUlHU7FGa?usp=sharing) |
| **Mô tả** | Giao dịch chuyển tiền ngang hàng (P2P) với thông tin thẻ, thiết bị, IP |
| **Số nodes** | 33,732 users |
| **Số edges** | ~70,414 (P2P + SHARED_IDS) |
| **Tỷ lệ gian lận** | ~1.33% (90/6,747 trong test set) |
| **Graph Database** | Neo4j + GDS Library |
| **Node types** | User, Card, Device, IP |
| **Edge types** | P2P, HAS_CC, HAS_IP, USED, SHARED_IDS |

**Pipeline:**
1. Kết nối Neo4j, trích xuất đặc trưng đồ thị (Degree, PageRank, Louvain Community, WCC)
2. ML Baseline: 7 mô hình × 3 kỹ thuật xử lý mất cân bằng (Base, Class Weighting, SMOTE, Focal Loss)
3. GNN: GraphSAGE + GAT hybrid model (`GraphFraudDetector`) với Focal Loss và CosineAnnealingLR

**Mô hình GNN sử dụng:** GraphSAGE + GAT (hybrid)

---

### 2️⃣ Elliptic Bitcoin (`gnn_fraud_detection_elliptic`)

| Thuộc tính | Chi tiết |
|-----------|---------|
| **Nguồn dữ liệu** | [Kaggle - Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) |
| **Mô tả** | Giao dịch Bitcoin được gán nhãn illicit/licit/unknown |
| **Số nodes** | 203,768 giao dịch |
| **Số edges** | 234,355 |
| **Số features** | 166 features (ẩn danh) |
| **Phân phối lớp** | 2.23% illicit, 20.62% licit, 77.15% unknown |
| **Train/Val/Test** | 37,251 / 4,656 / 4,657 (chỉ known nodes) |

**Pipeline:**
1. EDA: Phân tích phân phối lớp, centrality measures, community detection (Louvain)
2. ML Baseline (`ml_baseline_notebook.ipynb`): 7 mô hình × 3 kịch bản (Tabular / Graph / Combined)
3. GNN (`elliptic_project.ipynb.ipynb`): GCN, GAT, GIN với PyTorch Geometric

**Mô hình GNN sử dụng:** GCN, GAT, GIN

---

### 3️⃣ IEEE-CIS Fraud Detection (`gnn_fraud_detection_ieee`)

| Thuộc tính | Chi tiết |
|-----------|---------|
| **Nguồn dữ liệu** | [Kaggle - IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) |
| **Mô tả** | Giao dịch thẻ tín dụng từ Vesta Corporation |
| **Số giao dịch** | 590,540 (train_transaction) |
| **Số features** | 394 (transaction) + 41 (identity) |
| **Tỷ lệ gian lận** | ~3.5% |
| **Graph type** | Heterogeneous (đồ thị không đồng nhất) |
| **Node types** | Transaction, Card, Email, Device, Product, Address |
| **Edge types** | USES_CARD, USES_EMAIL, USES_DEVICE + reverse edges + txn-txn (same_card) |

**Pipeline:**
1. EDA → Tiền xử lý (xử lý missing values, encoding, feature engineering)
2. Xây dựng đồ thị trong Neo4j → Trích xuất graph features (PageRank, Louvain, Betweenness, Clustering Coefficient)
3. ML: 7 mô hình × 3 kịch bản (Tabular Only / Graph Only / Combined)
4. Export đồ thị Neo4j → PyG HeteroData → Huấn luyện GNN trên Google Colab

**Graph Schema:**
```
(:Transaction)-[:USES_CARD]->(:Card)
(:Transaction)-[:USES_EMAIL]->(:Email)
(:Transaction)-[:USES_DEVICE]->(:Device)
(:Transaction)-[:same_card]->(:Transaction)
```

**Mô hình GNN sử dụng:** HeteroGAT, HeteroSAGE, HeteroRGCN

---

## 🧠 Các mô hình GNN được triển khai

### 1. GCN — Graph Convolutional Network
- **Dataset:** Elliptic
- **Kiến trúc:** 2 lớp GCNConv (input → 16 → num_classes)
- **Ý tưởng:** Tổng hợp đặc trưng từ hàng xóm bằng phép tích chập trên đồ thị
- **Công thức:** `H^(l+1) = σ(D̃^(-½) Ã D̃^(-½) H^(l) W^(l))`

### 2. GAT — Graph Attention Network
- **Dataset:** Elliptic, P2P (hybrid)
- **Kiến trúc:** 2 lớp GATConv, 8 attention heads, dropout=0.6
- **Ý tưởng:** Sử dụng cơ chế attention để học trọng số cho từng hàng xóm
- **Ưu điểm:** Tự động xác định hàng xóm quan trọng

### 3. GIN — Graph Isomorphism Network
- **Dataset:** Elliptic
- **Kiến trúc:** 2 lớp GINConv với MLP (Linear → ReLU → Linear)
- **Ý tưởng:** Mạnh nhất về mặt lý thuyết (tương đương WL test)

### 4. GraphSAGE — Sample and Aggregate
- **Dataset:** P2P (hybrid), IEEE-CIS (HeteroSAGE)
- **Kiến trúc:** SAGEConv với mini-batch training (NeighborLoader)
- **Ý tưởng:** Sampling hàng xóm và tổng hợp, hỗ trợ inductive learning

### 5. HeteroGNN — Heterogeneous GNN (IEEE-CIS)
- **Kiến trúc chung:** Feature MLP + Learnable Entity Embeddings + HeteroConv + Residual + Classifier MLP
- **3 biến thể:**
  - **HeteroGAT**: HeteroConv với GATConv, 4 heads
  - **HeteroSAGE**: HeteroConv với SAGEConv
  - **HeteroRGCN**: HeteroConv với GraphConv (Relational GCN)
- **Kỹ thuật nâng cao:**
  - Focal Loss (α=0.85, γ=2.0) cho xử lý mất cân bằng
  - AdamW + CosineAnnealingLR
  - NeighborLoader cho mini-batch training
  - Early Stopping trên AUC-PR
  - Gradient Clipping (max_norm=1.0)

---

## 🚀 Hướng dẫn cài đặt & chạy

### Yêu cầu môi trường

- **Python**: 3.10+
- **CUDA** (khuyến nghị): 11.8+ cho huấn luyện GNN
- **Neo4j Desktop**: 5.0+ với plugin GDS (cho IEEE-CIS và P2P)
- **RAM**: ≥16GB (IEEE-CIS dataset lớn)

### 1. Clone repository

```bash
git clone https://github.com/<username>/gnn-fraud-detection.git
cd gnn-fraud-detection
```

### 2. Cài đặt dependencies

```bash
# Dependencies chung
pip install numpy pandas scipy matplotlib seaborn plotly scikit-learn
pip install xgboost lightgbm imbalanced-learn joblib tqdm

# Neo4j (cho IEEE-CIS và P2P)
pip install neo4j py2neo graphdatascience

# PyTorch & PyTorch Geometric
pip install torch torchvision torchaudio
pip install torch-geometric torch-scatter torch-sparse
```

### 3. Tải dữ liệu

| Dataset | Link |
|---------|------|
| P2P | [Google Drive](https://drive.google.com/drive/folders/1LaNFObKnZb1Ty8T7kPLCYlXDUlHU7FGa?usp=sharing) |
| Elliptic | [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) |
| IEEE-CIS | [Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data) |

### 4. Chạy từng dataset

#### 🔹 P2P
```bash
cd gnn_fraud_detection_p2p
# Mở Jupyter Notebook
jupyter notebook p2p_eda.ipynb        # EDA
jupyter notebook p2p_project.ipynb    # ML + GNN pipeline
```

#### 🔹 Elliptic
```bash
cd gnn_fraud_detection_elliptic
jupyter notebook ml_baseline_notebook.ipynb        # ML Baseline (7 models × 3 scenarios)
jupyter notebook elliptic_project.ipynb.ipynb      # GNN (GCN, GAT, GIN)
```

#### 🔹 IEEE-CIS
```bash
cd gnn_fraud_detection_ieee
pip install -r requirements.txt

# Chạy theo thứ tự:
jupyter notebook notebooks/01_EDA.ipynb
jupyter notebook notebooks/02_Graph_Construction_Neo4j.ipynb  # Cần Neo4j
jupyter notebook notebooks/03_Feature_Engineering.ipynb
jupyter notebook notebooks/04_ML_Training.ipynb
jupyter notebook notebooks/05_Export_Neo4j_to_PyG.ipynb
jupyter notebook notebooks/06_GNN_Training_Colab.ipynb        # Khuyến nghị Google Colab
```

#### ⚙️ Cấu hình Neo4j (cho IEEE-CIS)
1. Cài [Neo4j Desktop](https://neo4j.com/download/) + plugin **Graph Data Science**
2. Tạo database `dbieee`
3. Copy file CSV vào thư mục `import/` của Neo4j
4. Chạy `neo4j/import.cypher` theo từng block

---

## 📈 Kết quả thực nghiệm

### Dataset 1: P2P — ML Baseline (Top models)

| Mô hình | Precision | Recall | F1-Score | Accuracy |
|---------|-----------|--------|----------|----------|
| LightGBM (Base) | 0.7778 | 0.1556 | 0.2593 | 0.9881 |
| Bagging (Base) | 0.6522 | 0.1667 | 0.2655 | 0.9877 |
| XGBoost (Base) | 0.6087 | 0.1556 | 0.2478 | 0.9874 |
| Random Forest (Base) | 0.7500 | 0.1000 | 0.1765 | 0.9876 |
| **GNN (Focal Loss)** | — | — | **~0.4364** | — |

> **Nhận xét:** GNN với Focal Loss đạt F1-Score cao nhất (~0.44), vượt trội so với tất cả ML baseline trên dataset P2P có tỷ lệ gian lận cực thấp (1.33%).

### Dataset 2: Elliptic — GNN Results

| Mô hình | Accuracy | Precision | Recall | F1-Score |
|---------|----------|-----------|--------|----------|
| GCN | 0.9431 | 0.9394 | 0.9431 | 0.9353 |
| GAT | **0.9485** | **0.9458** | **0.9485** | **0.9423** |
| GIN | **0.9519** | **0.9505** | **0.9519** | **0.9511** |

### Dataset 2: Elliptic — ML Baseline (Top models, Test set)

| Mô hình | Kịch bản | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|----------|-----------|--------|----------|---------|--------|
| XGBoost | Combined | 0.9654 | 0.9516 | 0.9584 | 0.9977 | 0.9869 |
| LightGBM | Tabular | 0.9815 | 0.9329 | 0.9566 | 0.9975 | 0.9855 |
| LightGBM | Combined | 0.9803 | 0.9296 | 0.9543 | 0.9974 | 0.9852 |
| Random Forest | Tabular | 0.9916 | 0.9076 | 0.9477 | 0.9973 | 0.9832 |
| Random Forest (Graph Only) | Graph | 0.3541 | 0.5688 | 0.4365 | 0.8324 | 0.4884 |

> **Nhận xét:** Trên Elliptic, GNN đạt hiệu suất tốt (GIN F1=0.9511). ML truyền thống với tabular features cũng rất mạnh (LightGBM F1=0.9566). Graph features đơn lẻ cho kết quả thấp hơn nhiều, nhưng khi kết hợp (Combined) giúp cải thiện nhẹ.

### Dataset 3: IEEE-CIS — GNN Results (Heterogeneous)

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| **HeteroGAT** | **0.5470** | 0.3741 | **0.4443** | **0.8598** | **0.4322** |
| HeteroSAGE | 0.4646 | 0.3428 | 0.3946 | 0.8205 | 0.3542 |
| HeteroRGCN | 0.2948 | **0.4436** | 0.3542 | 0.8543 | 0.3304 |

### Dataset 3: IEEE-CIS — ML Results (Top models, Test set)

| Mô hình | Kịch bản | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|----------|-----------|--------|----------|---------|--------|
| XGBoost | Combined | 0.3462 | 0.5753 | 0.4323 | **0.9003** | 0.4996 |
| LightGBM | Combined | 0.3277 | 0.5925 | 0.4220 | 0.9002 | **0.5083** |
| Bagging | Combined | **0.5167** | 0.3241 | 0.3983 | 0.8752 | 0.4407 |
| XGBoost | Tabular | 0.3375 | 0.5556 | 0.4199 | 0.8936 | 0.4965 |

> **Nhận xét:** HeteroGAT đạt F1-Score (0.4443) và Precision (0.547) cao nhất trong các mô hình GNN. ML truyền thống (XGBoost, LightGBM) có AUC-ROC cao hơn (~0.90 vs 0.86) nhưng F1-Score tương đương. Combined features (tabular + graph) cải thiện đáng kể so với dùng riêng lẻ.

### Tổng hợp so sánh qua 3 dataset

| Dataset | Best ML Model | ML F1 | Best GNN Model | GNN F1 | Nhận xét |
|---------|--------------|-------|----------------|--------|----------|
| **P2P** | LightGBM | 0.2593 | GNN + Focal Loss | **0.4364** | GNN vượt trội rõ rệt |
| **Elliptic** | LightGBM | **0.9566** | GIN | 0.9511 | ML và GNN tương đương |
| **IEEE-CIS** | XGBoost | 0.4323 | HeteroGAT | **0.4443** | GNN nhỉnh hơn nhẹ |

---

## 🛠️ Công nghệ sử dụng

| Danh mục | Công nghệ |
|---------|-----------|
| **Ngôn ngữ** | Python 3.12 |
| **Deep Learning** | PyTorch 2.0+ |
| **GNN Framework** | PyTorch Geometric (PyG) 2.3+ |
| **Graph Database** | Neo4j 5.0+ với Graph Data Science (GDS) Library |
| **ML Framework** | Scikit-learn, XGBoost, LightGBM |
| **Xử lý mất cân bằng** | SMOTE (imbalanced-learn), Focal Loss, Class Weighting |
| **Xử lý dữ liệu** | Pandas, NumPy, Polars |
| **Trực quan hóa** | Matplotlib, Seaborn, Plotly |
| **Graph Analysis** | NetworkX, python-louvain |
| **Môi trường** | Jupyter Notebook, Google Colab (GNN training) |

---

## 👨‍🎓 Tác giả & Hướng dẫn

| Vai trò | Thông tin |
|---------|-----------|
| **Sinh viên thực hiện** | Võ Anh Tuấn |
| **Đề tài** | Phát hiện giao dịch gian lận dựa trên mạng Neural đồ thị |

---

<div align="center">

**⭐ Nếu project hữu ích, hãy cho một star!**

*Khóa luận tốt nghiệp — 2025*

</div>
]]>
