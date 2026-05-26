<div align="center">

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

![alt text](pipeline123.png)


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
    │   ├── 06_GNN_Training_Colab.ipynb   # Huấn luyện GNN trên Google Colab│
    │   └── 07_Graph_Visualization.ipynb  # Trực quan hóa đồ thị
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

Các kết quả dưới đây được tổng hợp theo ba bộ dữ liệu và hai nhóm phương pháp: mô hình học máy truyền thống sử dụng đặc trưng thủ công, và mô hình GNN học trực tiếp trên cấu trúc đồ thị.

### Dataset 1: P2P Payment Fraud

#### Đặc trưng đồ thị sử dụng

Từ Neo4j GDS, hệ thống trích xuất 10 đặc trưng đồ thị dựa trên **PageRank**, **Degree Centrality** và **Weakly Connected Components (WCC)**, tiêu biểu như `p2pSentPageRank`, `sharedIdsDegree` và `communitySize`. Bộ dữ liệu có tỷ lệ gian lận rất thấp, khoảng **1.34%**, do đó hiệu quả được đánh giá trọng tâm qua F1-Score và AUC-PR.

#### ML Baseline (Base)

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| Decision Tree | 0.1466 | 0.1889 | 0.1650 | 0.6021 | 0.0430 |
| Random Forest | 0.7500 | 0.1000 | 0.1765 | 0.7960 | 0.2176 |
| LightGBM | 0.7778 | 0.1556 | 0.2593 | 0.8771 | 0.3095 |
| KNN | 0.4167 | 0.0556 | 0.0980 | 0.5438 | 0.0150 |
| Naive Bayes | 0.0516 | 0.0889 | 0.0653 | 0.4831 | 0.0130 |
| **Bagging** | 0.6522 | 0.1667 | **0.2655** | 0.7920 | 0.2463 |
| XGBoost | 0.6087 | 0.1556 | 0.2478 | 0.8563 | 0.2711 |

> **Nhận xét:** Trong nhóm mô hình cơ sở, **Bagging** đạt F1-Score cao nhất (**0.2655**), trong khi **LightGBM** đạt AUC-ROC (**0.8771**) và AUC-PR (**0.3095**) cao nhất. Recall của các mô hình vẫn thấp, cho thấy nhiều giao dịch gian lận bị bỏ sót trong bối cảnh mất cân bằng mạnh.

#### Xử lý mất cân bằng bằng SMOTE

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| Decision Tree | 0.1103 | 0.1778 | 0.1362 | 0.5833 | 0.0307 |
| Random Forest | 0.2778 | 0.1667 | 0.2083 | 0.8092 | 0.1269 |
| Naive Bayes | 0.0363 | 0.1000 | 0.0533 | 0.4564 | 0.0122 |
| KNN | 0.0949 | **0.4111** | 0.1542 | 0.5127 | 0.0139 |
| Bagging | 0.1646 | 0.1444 | 0.1538 | 0.6936 | 0.0907 |
| **LightGBM** | **0.3214** | 0.2000 | **0.2466** | **0.8661** | **0.2095** |
| XGBoost | 0.2807 | 0.1778 | 0.2177 | 0.8594 | 0.1929 |

> **Nhận xét:** SMOTE giúp **KNN** tăng recall lên **0.4111**, nhưng precision rất thấp. **LightGBM** vẫn ổn định nhất theo F1-Score (**0.2466**) và AUC-PR (**0.2095**), song chưa vượt kết quả tốt nhất của nhóm Base.

#### Xử lý mất cân bằng bằng Class Weighting

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| Decision Tree | 0.1939 | 0.2111 | 0.2021 | 0.5999 | 0.0590 |
| Random Forest | 0.1905 | 0.0444 | 0.0721 | 0.8055 | 0.1388 |
| Bagging | **0.3871** | 0.1333 | 0.1983 | 0.7791 | 0.2179 |
| LightGBM | 0.1309 | **0.5222** | 0.2094 | **0.8829** | **0.3030** |
| **XGBoost** | 0.1742 | 0.3000 | **0.2204** | 0.8379 | 0.2368 |

> **Nhận xét:** Class Weighting ưu tiên phát hiện lớp gian lận hơn: **LightGBM** đạt recall cao nhất (**0.5222**) nhưng precision giảm mạnh; **XGBoost** có F1-Score cao nhất trong nhóm (**0.2204**). Kỹ thuật này giảm bỏ sót gian lận nhưng làm tăng cảnh báo sai.

#### Xử lý mất cân bằng bằng Focal Loss

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| LightGBM | 0.0133 | **1.0000** | 0.0263 | **0.8650** | **0.2940** |
| XGBoost | 0.0133 | **1.0000** | 0.0263 | 0.5000 | 0.0133 |

> **Nhận xét:** Hai mô hình đạt recall **100%**, nhưng precision chỉ **1.33%** và F1-Score **0.0263**, cho thấy ngưỡng phân loại hiện tại tạo quá nhiều False Positive. Focal Loss cần kết hợp hiệu chỉnh ngưỡng hoặc tinh chỉnh tham số để có giá trị triển khai thực tế.

#### Kết quả mô hình GNN (`GraphFraudDetector`)

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| **GNN** | **0.5694** | 0.4556 | **0.5062** | 0.8029 | 0.4265 |
| GNN (Focal Loss) | 0.5125 | 0.4556 | 0.4824 | **0.8709** | **0.4933** |
| GNN (Class Weighted) | 0.3308 | **0.4889** | 0.3946 | 0.8611 | 0.3584 |

> **Nhận xét:** **GNN cơ bản** đạt F1-Score tốt nhất trên P2P (**0.5062**), vượt đáng kể so với ML Base tốt nhất là Bagging (**0.2655**). Biến thể **GNN (Focal Loss)** đạt AUC-PR cao nhất (**0.4933**), cho thấy khả năng xếp hạng mẫu gian lận tốt hơn dù F1-Score thấp hơn GNN cơ bản.

---

### Dataset 2: Elliptic Bitcoin

#### ML — Tabular Only (166 đặc trưng gốc)

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| Decision Tree | 0.808554 | 0.872527 | 0.839323 | 0.975917 | 0.874431 |
| **Random Forest** | **0.983010** | 0.890110 | 0.934256 | 0.995630 | 0.976206 |
| **LightGBM** | 0.967667 | 0.920879 | **0.943694** | **0.995910** | 0.977748 |
| KNN | 0.609145 | 0.907692 | 0.729038 | 0.952692 | 0.753891 |
| Naive Bayes | 0.227083 | **0.958242** | 0.367158 | 0.815906 | 0.230948 |
| Bagging | 0.944573 | 0.898901 | 0.921171 | 0.992432 | 0.966007 |
| XGBoost | 0.948315 | 0.927473 | 0.937778 | 0.995894 | **0.979510** |

> **Nhận xét:** Các mô hình sử dụng 166 đặc trưng dạng bảng đạt kết quả cao, cho thấy đặc trưng gốc của Elliptic chứa nhiều tín hiệu phân biệt giao dịch hợp lệ và bất hợp pháp. **LightGBM** đạt F1-Score cao nhất (**0.943694**) và AUC-ROC cao nhất (**0.995910**), trong khi **XGBoost** đạt AUC-PR cao nhất (**0.979510**). **Random Forest** có precision cao nhất (**0.983010**) nhưng recall thấp hơn LightGBM và XGBoost. **Naive Bayes** đạt recall cao nhất (**0.958242**) nhưng precision chỉ **0.227083**, cho thấy nhiều cảnh báo sai.

#### ML — Graph Only (7 đặc trưng đồ thị)

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| Decision Tree | 0.203922 | 0.685714 | 0.314358 | 0.761966 | 0.253942 |
| **Random Forest** | **0.342446** | 0.523077 | **0.413913** | **0.829232** | **0.490740** |
| LightGBM | 0.223538 | 0.705495 | 0.339503 | 0.798556 | 0.353702 |
| KNN | 0.255729 | 0.613187 | 0.360931 | 0.771036 | 0.301889 |
| Naive Bayes | 0.102782 | **0.982418** | 0.186095 | 0.687748 | 0.167373 |
| Bagging | 0.215345 | 0.734066 | 0.333001 | 0.791941 | 0.339893 |
| XGBoost | 0.144853 | 0.934066 | 0.250811 | 0.803560 | 0.371533 |

> **Nhận xét:** Khi chỉ sử dụng 7 đặc trưng đồ thị trích xuất thủ công, hiệu quả phân loại giảm mạnh so với Tabular Only. **Random Forest** cho kết quả tốt nhất với F1-Score **0.413913** và AUC-PR **0.490740**. **Naive Bayes** và **XGBoost** có recall rất cao, lần lượt **0.982418** và **0.934066**, nhưng precision thấp, cho thấy mô hình tạo ra nhiều cảnh báo sai. Như vậy, đặc trưng cấu trúc đồ thị có giá trị bổ trợ nhưng chưa đủ thay thế bộ đặc trưng gốc 166 chiều.

#### ML — Combined (166 đặc trưng gốc + 7 đặc trưng đồ thị)

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| Decision Tree | 0.819277 | 0.896703 | 0.856243 | 0.980810 | 0.901682 |
| **Random Forest** | **0.990268** | 0.894505 | 0.939954 | 0.995317 | 0.975784 |
| LightGBM | 0.958621 | 0.916484 | 0.937079 | 0.996398 | 0.979014 |
| KNN | 0.585960 | 0.898901 | 0.709454 | 0.951649 | 0.749572 |
| Naive Bayes | 0.227749 | **0.956044** | 0.367865 | 0.816285 | 0.231856 |
| Bagging | 0.935484 | 0.892308 | 0.913386 | 0.992277 | 0.961659 |
| **XGBoost** | 0.948546 | 0.931868 | **0.940133** | **0.996402** | **0.980326** |

> **Nhận xét:** Việc kết hợp 166 đặc trưng dạng bảng với 7 đặc trưng đồ thị giúp một số mô hình cải thiện nhẹ so với Tabular Only. **XGBoost** đạt kết quả tốt nhất trong nhóm Combined với F1-Score **0.940133**, AUC-ROC **0.996402** và AUC-PR **0.980326**, cao hơn kết quả Tabular Only của chính mô hình này. **Decision Tree** cũng cải thiện F1-Score từ **0.839323** lên **0.856243**. Tuy nhiên, mức biến động của Random Forest và LightGBM không lớn, cho thấy phần lớn tín hiệu phân loại vẫn đến từ đặc trưng dạng bảng.

#### GNN — GCN, GAT và GIN

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| GCN | 0.9394 | 0.9431 | 0.9353 | 0.9252 | 0.9899 |
| GAT | 0.9458 | 0.9485 | 0.9423 | 0.9507 | 0.9937 |
| **GIN** | **0.9505** | **0.9519** | **0.9511** | **0.9591** | **0.9947** |

> **Nhận xét:** **GIN** là mô hình GNN tốt nhất trên Elliptic, đạt F1-Score **0.9511** và AUC-PR **0.9947**. So với kịch bản Graph Only, các mô hình GNN đạt hiệu quả vượt trội do học trực tiếp biểu diễn từ cấu trúc kết nối giao dịch thay vì chỉ phụ thuộc vào một số đặc trưng đồ thị được tính toán thủ công.

---

### Dataset 3: IEEE-CIS Fraud Detection

#### Thiết lập đồ thị dị thể

Dữ liệu IEEE-CIS được chuyển từ dạng bảng thành đồ thị dị thể gồm bốn loại thực thể: **Transaction**, **Card**, **Email** và **Device**. Các mô hình ML sử dụng ba kịch bản gồm **Tabular Only**, **Graph Only** và **Combined**; các mô hình HeteroGNN học trực tiếp trên quan hệ giữa các thực thể.

#### ML — Tabular Only

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| Decision Tree | 0.1329 | **0.6521** | 0.2208 | 0.7819 | 0.3353 |
| Random Forest | 0.2571 | 0.5524 | 0.3509 | 0.8640 | 0.4458 |
| Naive Bayes | 0.1555 | 0.4178 | 0.2266 | 0.7706 | 0.1290 |
| KNN | 0.3382 | 0.0684 | 0.1138 | 0.6685 | 0.1205 |
| Bagging | **0.4776** | 0.3258 | 0.3874 | 0.8668 | 0.4241 |
| LightGBM | 0.3142 | 0.5750 | 0.4064 | 0.8889 | 0.4953 |
| **XGBoost** | 0.3375 | 0.5556 | **0.4199** | **0.8936** | **0.4965** |

> **Nhận xét:** Với đặc trưng dạng bảng, **XGBoost** đạt kết quả tổng thể tốt nhất với F1-Score **0.4199** và AUC-PR **0.4965**.

#### ML — Graph Only

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| Decision Tree | 0.0806 | **0.6011** | 0.1421 | 0.7301 | 0.1258 |
| Random Forest | 0.1015 | 0.5189 | 0.1699 | 0.7388 | 0.1400 |
| Naive Bayes | 0.0794 | 0.0012 | 0.0024 | 0.6820 | 0.0719 |
| KNN | 0.2931 | 0.0883 | 0.1358 | 0.6037 | 0.0944 |
| Bagging | **0.4247** | 0.0770 | 0.1304 | 0.7238 | **0.1641** |
| LightGBM | 0.0918 | 0.5812 | 0.1586 | 0.7464 | 0.1406 |
| **XGBoost** | 0.1115 | 0.4906 | **0.1817** | **0.7476** | 0.1419 |

> **Nhận xét:** Graph Only cho kết quả thấp hơn rõ rệt; **XGBoost** chỉ đạt F1-Score **0.1817**. Sáu đặc trưng đồ thị thủ công chưa đủ biểu diễn đầy đủ hành vi gian lận của IEEE-CIS.

#### ML — Combined

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| Decision Tree | 0.1527 | **0.6471** | 0.2470 | 0.7998 | 0.3323 |
| Random Forest | 0.2716 | 0.5497 | 0.3635 | 0.8706 | 0.4483 |
| Naive Bayes | 0.1510 | 0.4498 | 0.2261 | 0.7726 | 0.1289 |
| KNN | 0.4046 | 0.1029 | 0.1640 | 0.6872 | 0.1598 |
| Bagging | **0.5167** | 0.3241 | 0.3983 | 0.8752 | 0.4407 |
| LightGBM | 0.3277 | 0.5925 | 0.4220 | 0.9002 | **0.5083** |
| **XGBoost** | 0.3462 | 0.5753 | **0.4323** | **0.9003** | 0.4996 |

> **Nhận xét:** Kịch bản Combined cải thiện so với Tabular Only. **XGBoost** đạt F1-Score cao nhất (**0.4323**) và **LightGBM** đạt AUC-PR cao nhất (**0.5083**), cho thấy đặc trưng đồ thị bổ sung tín hiệu hữu ích cho mô hình học máy.

#### HeteroGNN — HeteroGAT, HeteroSAGE và HeteroRGCN

| Mô hình | Precision | Recall | F1-Score | AUC-ROC | AUC-PR |
|---------|-----------|--------|----------|---------|--------|
| **HeteroGAT** | **0.5470** | 0.3741 | **0.4443** | **0.8598** | **0.4322** |
| HeteroSAGE | 0.4646 | 0.3428 | 0.3946 | 0.8205 | 0.3542 |
| HeteroRGCN | 0.2948 | **0.4436** | 0.3542 | 0.8543 | 0.3304 |

> **Nhận xét:** **HeteroGAT** đạt F1-Score cao nhất (**0.4443**), nhỉnh hơn XGBoost Combined (**0.4323**) dù mô hình GNN chỉ sử dụng 9 đặc trưng đầu vào. **HeteroRGCN** có recall cao nhất (**0.4436**) nhưng precision thấp hơn, phù hợp hơn trong kịch bản ưu tiên hạn chế bỏ sót gian lận.

---

### Tổng hợp kết quả tốt nhất qua ba dataset

| Dataset | Mô hình ML tốt nhất theo F1 | ML F1-Score | Mô hình GNN tốt nhất theo F1 | GNN F1-Score | Kết luận |
|---------|------------------------------|-------------|--------------------------------|--------------|----------|
| **P2P** | Bagging (Base) | 0.2655 | **GNN** | **0.5062** | GNN cải thiện rõ rệt trên dữ liệu mất cân bằng và có quan hệ chia sẻ thực thể |
| **Elliptic** | XGBoost (Combined) | 0.940133 | **GIN** | **0.9511** | GNN đạt F1-Score cao hơn; XGBoost Combined vẫn đạt kết quả ML tốt nhất |
| **IEEE-CIS** | XGBoost (Combined) | 0.4323 | **HeteroGAT** | **0.4443** | GNN dị thể nhỉnh hơn theo F1-Score với số đặc trưng đầu vào ít hơn |

> **Kết luận chung:** Kết quả thực nghiệm cho thấy lợi ích của GNN phụ thuộc vào cấu trúc và đặc trưng sẵn có của từng bộ dữ liệu. GNN đạt F1-Score cao nhất trên cả ba bộ dữ liệu: nổi bật trên **P2P**, nhỉnh hơn trên **IEEE-CIS**, và vượt mô hình ML tốt nhất trên **Elliptic**; trong khi đó, các mô hình boosting vẫn cho hiệu quả rất cao khi khai thác đặc trưng dạng bảng kết hợp đồ thị.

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
| **Sinh viên thực hiện** | Trần Mỹ Yên và Võ Anh Tuấn |
| **Đề tài** | Phát hiện giao dịch gian lận dựa trên mạng Neural đồ thị |

---

<div align="center">

*Khóa luận tốt nghiệp — 2026*

</div>
