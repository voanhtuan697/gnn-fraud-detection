# 🔍 Phát hiện giao dịch gian lận dựa trên mạng Neural đồ thị (GNN)

## Khóa luận tốt nghiệp

> **Dataset:** IEEE-CIS Fraud Detection (Kaggle)  
> **Phương pháp:** Machine Learning truyền thống + Graph Neural Networks

---

## 📁 Cấu trúc Project

```
project_root/
├── data/                          # Dataset IEEE-CIS
│   ├── train_transaction.csv      # 590,540 × 394
│   └── train_identity.csv         # 144,233 × 41
├── notebooks/
│   ├── 01_EDA.ipynb               # Exploratory Data Analysis
│   ├── 02_Graph_Construction_Neo4j.ipynb  # Xây dựng đồ thị
│   ├── 03_Feature_Engineering.ipynb       # Feature engineering
│   ├── 04_ML_Training.ipynb       # Huấn luyện ML models
│   └── 05_GNN_Training_Colab.ipynb # Huấn luyện GNN (Colab)
├── src/
│   ├── utils.py                   # Tiện ích chung
│   ├── preprocessing.py           # Tiền xử lý dữ liệu
│   ├── graph_features.py          # Trích xuất đặc trưng đồ thị
│   ├── ml_models.py               # Mô hình ML
│   └── gnn_models.py              # Mô hình GNN (GCN, GraphSAGE, GAT)
├── neo4j/
│   ├── import.cypher              # Script import Neo4j
│   └── queries.cypher             # Cypher queries phân tích
├── output/                        # Kết quả (tự động tạo)
│   ├── models/
│   ├── figures/
│   └── results/
├── requirements.txt
└── README.md
```

## 🚀 Hướng dẫn sử dụng

### 1. Cài đặt dependencies
```bash
pip install -r requirements.txt
```

### 2. Chạy theo thứ tự
1. **01_EDA.ipynb** - Phân tích khám phá dữ liệu
2. **02_Graph_Construction_Neo4j.ipynb** - Xây dựng đồ thị (cần Neo4j)
3. **03_Feature_Engineering.ipynb** - Tạo features (tabular + graph)
4. **04_ML_Training.ipynb** - Huấn luyện 7 mô hình ML × 3 kịch bản
5. **05_GNN_Training_Colab.ipynb** - Huấn luyện GNN trên Google Colab

### 3. Neo4j Setup
- Cài [Neo4j Desktop](https://neo4j.com/download/) + plugin GDS
- Copy CSV vào thư mục `import/` của Neo4j
- Chạy `neo4j/import.cypher`

## 📊 Mô hình

### Machine Learning
| Model | Mô tả |
|-------|--------|
| Decision Tree | Cây quyết định |
| Random Forest | Rừng ngẫu nhiên |
| XGBoost | Gradient boosting |
| LightGBM | Light gradient boosting |
| KNN | K-nearest neighbors |
| Naive Bayes | Phân loại Bayes |
| Bagging | Bootstrap aggregating |

### Graph Neural Networks
| Model | Mô tả |
|-------|--------|
| GCN | Graph Convolutional Network |
| GraphSAGE | Sample & Aggregate |
| GAT | Graph Attention Network |

### 3 Kịch bản thí nghiệm
1. **Tabular Only**: Chỉ features gốc
2. **Graph Only**: Chỉ graph features
3. **Combined**: Tabular + Graph features

## 📈 Metrics đánh giá
- Precision, Recall, F1-Score
- AUC-ROC, AUC-PR

## 🔗 Graph Schema
```
(:Transaction)-[:USES_CARD]->(:Card)
(:Transaction)-[:USES_EMAIL]->(:Email)
(:Transaction)-[:USES_DEVICE]->(:Device)
```

## ⚙️ Cấu hình
Thay đổi tham số trong `src/utils.py` → biến `CONFIG`.
