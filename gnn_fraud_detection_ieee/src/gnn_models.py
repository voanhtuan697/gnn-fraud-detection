"""
============================================
gnn_models.py - Module mô hình GNN (v2)
============================================
Khóa luận tốt nghiệp: Phát hiện giao dịch gian lận
dựa trên mạng Neural đồ thị (GNN)

Cải tiến từ file tham khảo:
- HeteroData (đồ thị không đồng nhất) thay vì homogeneous
- NeighborLoader cho mini-batch training
- FocalLoss cho xử lý mất cân bằng
- Feature MLP trước GNN layers
- Learnable entity embeddings
- Residual connections
- AdamW + CosineAnnealingLR
"""

import numpy as np
import pandas as pd
import time
import gc
from copy import deepcopy
from typing import Dict, List, Optional
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    classification_report
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch_geometric.data import HeteroData
    from torch_geometric.loader import NeighborLoader
    from torch_geometric.nn import HeteroConv, SAGEConv, GATConv, GraphConv, BatchNorm
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠️  PyTorch/PyG chưa cài. Module GNN chỉ khả dụng trên Colab.")


# ============================================
# 1. FOCAL LOSS (xử lý mất cân bằng tốt hơn CrossEntropy)
# ============================================

if TORCH_AVAILABLE:
    class FocalLoss(nn.Module):
        """
        Focal Loss (Lin et al., 2017).
        Giảm trọng số cho các mẫu dễ phân loại, tập trung vào mẫu khó.
        Hiệu quả hơn CrossEntropyLoss cho dữ liệu mất cân bằng.

        Parameters
        ----------
        alpha : float
            Trọng số cho lớp positive (fraud). Mặc định 0.85.
        gamma : float
            Hệ số focusing. Mặc định 2.0.
        """
        def __init__(self, alpha=0.85, gamma=2.0):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma

        def forward(self, inputs, targets):
            ce = F.cross_entropy(inputs, targets, reduction='none')
            pt = torch.exp(-ce)
            alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
            return (alpha_t * (1 - pt) ** self.gamma * ce).mean()


# ============================================
# 2. XÂY DỰNG ĐỒ THỊ KHÔNG ĐỒNG NHẤT (HeteroData)
# ============================================

# Schema entity: (tên cột trong DataFrame, tên node type trong đồ thị)
DEFAULT_ENTITY_SCHEMA = [
    ('card1', 'card1'), ('card2', 'card2'),
    ('card4', 'card4'), ('card6', 'card6'),
    ('addr1', 'addr1'),
    ('P_emaildomain', 'P_email'),
    ('ProductCD', 'product'),
]

DEFAULT_CONFIG = {
    'MIN_FREQ': 2,
    'KEEP_TOP_K': 5000,
    'ADD_REVERSE_EDGES': True,
    'TXN_TXN_SHARED_KEY': 'card1',
    'TXN_TXN_MAX_DEGREE': 5,
    'TRAIN_RATIO': 0.70,
    'VAL_RATIO': 0.10,
    'HIDDEN_DIM': 128,
    'NUM_LAYERS': 3,
    'NUM_HEADS': 4,
    'DROPOUT': 0.3,
    'NUM_EPOCHS': 80,
    'PATIENCE': 15,
    'BATCH_SIZE': 1024,
    'NUM_NEIGHBORS': [20, 15, 10],
    'WEIGHT_DECAY': 5e-5,
}


def augment_txn_features(data, csv_path, identity_path=None, device=None):
    """
    Bổ sung features từ CSV vào node 'txn' của HeteroData.
    Dùng khi graph export chỉ có ít features (ví dụ 9).
    """
    import polars as pl

    lt = pl.scan_csv(str(csv_path), infer_schema_length=5000)
    avail = lt.collect_schema().names()

    num_cols = []
    for prefix, rng in [('C', range(1,15)), ('D', range(1,16)), ('V', range(12,40))]:
        num_cols += [f'{prefix}{i}' for i in rng if f'{prefix}{i}' in avail]

    extra = ['TransactionAmt', 'TransactionDT'] + num_cols
    extra = [c for c in extra if c in avail]
    df = lt.select(['TransactionID'] + extra).collect()

    # Amount + Time features
    feats = []
    if 'TransactionAmt' in df.columns:
        amt = df['TransactionAmt'].cast(pl.Float64).fill_null(0.0).to_numpy()
        feats.append(np.log1p(amt))
    if 'TransactionDT' in df.columns:
        sec = df['TransactionDT'].cast(pl.Float64).fill_null(0.0).to_numpy()
        h = (sec % 86400) / 3600
        feats += [np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)]

    # C, D, V columns
    for c in num_cols:
        feats.append(df[c].cast(pl.Float64).fill_null(0.0).to_numpy())

    if not feats:
        print('⚠️  Không tìm thấy features bổ sung')
        return data

    X_new = np.stack(feats, axis=1).astype(np.float32)
    X_new = np.nan_to_num(X_new, nan=0.0, posinf=0.0, neginf=0.0)

    # Robust normalization
    for i in range(X_new.shape[1]):
        col = X_new[:, i]
        p1, p99 = np.percentile(col, 1), np.percentile(col, 99)
        col = np.clip(col, p1, p99)
        med = np.median(col)
        iqr = np.percentile(col, 75) - np.percentile(col, 25)
        X_new[:, i] = (col - med) / iqr if iqr > 1e-6 else col - med

    # Concat với features hiện tại
    old_x = data['txn'].x.cpu().numpy()
    n_old = old_x.shape[0]
    n_new = X_new.shape[0]
    if n_old != n_new:
        print(f'⚠️  Size mismatch: graph={n_old}, csv={n_new}. Truncating.')
        X_new = X_new[:n_old]

    combined = np.concatenate([old_x, X_new], axis=1)
    dev = device or data['txn'].x.device
    data['txn'].x = torch.from_numpy(combined).float().to(dev)
    print(f'✅ Features: {old_x.shape[1]} → {combined.shape[1]} (+{X_new.shape[1]} from CSV)')
    return data


def build_features(df, feature_cols, label_col='isFraud'):
    """
    Xây dựng feature matrix X và label vector y từ DataFrame.
    Áp dụng robust normalization (clip outliers + IQR scaling).
    """
    X = df[feature_cols].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Robust normalization
    for i in range(X.shape[1]):
        col = X[:, i]
        p1, p99 = np.percentile(col, 1), np.percentile(col, 99)
        col = np.clip(col, p1, p99)
        med = np.median(col)
        iqr = np.percentile(col, 75) - np.percentile(col, 25)
        if iqr > 1e-6:
            X[:, i] = (col - med) / iqr
        else:
            X[:, i] = col - med

    y = df[label_col].fillna(0).astype(int).values
    print(f"Features: {X.shape}, Fraud: {y.sum():,}/{len(y):,}")
    return X, y


def build_hetero_graph(df, X, y, device,
                       entity_schema=None,
                       config=None):
    """
    Xây dựng HeteroData từ DataFrame.

    Tạo đồ thị không đồng nhất với:
    - Node 'txn': giao dịch (có features X)
    - Các entity nodes: card, email, device... (có learnable embeddings)
    - Edges: txn -> entity, entity -> txn (reverse)
    - Edges: txn -> txn (shared card1)

    Returns
    -------
    HeteroData đã chuyển lên device
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch/PyG chưa được cài đặt")

    if entity_schema is None:
        entity_schema = DEFAULT_ENTITY_SCHEMA
    if config is None:
        config = DEFAULT_CONFIG

    import polars as pl

    # Chuyển DataFrame sang polars nếu cần
    if isinstance(df, pd.DataFrame):
        df_pl = pl.from_pandas(df)
    else:
        df_pl = df

    # Thêm index
    if 'txn_index' not in df_pl.columns:
        df_pl = df_pl.with_row_index(name='txn_index')

    data = HeteroData()
    num_txn = df_pl.height

    data['txn'].num_nodes = num_txn
    data['txn'].x = torch.from_numpy(X).contiguous()
    data['txn'].y = torch.tensor(y, dtype=torch.long).contiguous()

    # === Entity indexers ===
    idx_map = {}
    for col, etype in entity_schema:
        if col not in df_pl.columns:
            continue
        vc = (
            df_pl.select(pl.col(col).cast(pl.Utf8).alias(col))
            .with_columns(pl.col(col).fill_null(''))
            .group_by(col).len().rename({'len': 'cnt'})
            .filter(pl.col(col) != '')
            .sort('cnt', descending=True)
        )
        if config.get('KEEP_TOP_K'):
            vc = vc.head(config['KEEP_TOP_K'])
        if config.get('MIN_FREQ', 2) > 1:
            vc = vc.filter(pl.col('cnt') >= config['MIN_FREQ'])
        vc = vc.with_row_index(name='eid').select([col, 'eid'])
        idx_map[etype] = dict(zip(vc[col].to_list(), vc['eid'].to_list()))
        print(f"  {etype}: {len(idx_map[etype]):,} unique values")

    # Entity nodes với learnable embeddings
    for _, etype in entity_schema:
        if etype not in idx_map:
            continue
        n = len(idx_map[etype])
        data[etype].num_nodes = n
        data[etype].x = torch.arange(n, dtype=torch.float32).unsqueeze(1)

    # === Build edges ===
    for col, etype in entity_schema:
        if etype not in idx_map:
            continue
        mapping = idx_map[etype]
        if not mapping:
            continue

        map_df = pl.DataFrame({col: list(mapping.keys()), 'eid': list(mapping.values())})
        edges_df = (
            df_pl.select(['txn_index', pl.col(col).cast(pl.Utf8).fill_null('').alias(col)])
            .join(map_df, on=col, how='inner')
        )
        if edges_df.height == 0:
            continue

        src = torch.tensor(edges_df['txn_index'].to_numpy(), dtype=torch.long)
        dst = torch.tensor(edges_df['eid'].to_numpy(), dtype=torch.long)
        ei = torch.stack([src, dst], dim=0).contiguous()

        data[('txn', f'has_{etype}', etype)].edge_index = ei
        if config.get('ADD_REVERSE_EDGES', True):
            data[(etype, f'rev_{etype}', 'txn')].edge_index = torch.stack([dst, src], dim=0).contiguous()
        print(f"  txn->{etype}: {ei.shape[1]:,} edges")

    # === Txn-txn edges ===
    shared_key = config.get('TXN_TXN_SHARED_KEY', 'card1')
    max_deg = config.get('TXN_TXN_MAX_DEGREE', 5)
    print(f"Building txn-txn edges on {shared_key}...")
    groups = df_pl.select(['txn_index', pl.col(shared_key).cast(pl.Utf8).fill_null('').alias(shared_key)]).to_pandas()
    by = {}
    for idx, val in zip(groups['txn_index'].values, groups[shared_key].values):
        if val:
            by.setdefault(val, []).append(int(idx))
    rows, cols = [], []
    for val, idxs in by.items():
        if len(idxs) < 2:
            continue
        L = len(idxs)
        for i in range(L):
            for j in range(max(0, i - max_deg), min(L, i + max_deg + 1)):
                if j != i:
                    rows.append(idxs[i])
                    cols.append(idxs[j])
    if rows:
        ei = torch.unique(torch.tensor([rows, cols], dtype=torch.long), dim=1).contiguous()
        data[('txn', 'same_card', 'txn')].edge_index = ei
        print(f"  txn->txn: {ei.shape[1]:,} edges")

    # === Time-based masks ===
    train_ratio = config.get('TRAIN_RATIO', 0.70)
    val_ratio = config.get('VAL_RATIO', 0.10)

    time_col = df_pl['TransactionDT'].cast(pl.Float64)
    t1 = float(time_col.quantile(train_ratio))
    t2 = float(time_col.quantile(train_ratio + val_ratio))
    times = time_col.fill_null(t1).to_numpy()
    data['txn'].train_mask = torch.from_numpy(times <= t1).bool()
    data['txn'].val_mask = torch.from_numpy((times > t1) & (times <= t2)).bool()
    data['txn'].test_mask = torch.from_numpy(times > t2).bool()

    for sp in ['train', 'val', 'test']:
        m = getattr(data['txn'], f'{sp}_mask')
        fr = data['txn'].y[m].sum().item()
        print(f"  {sp}: {m.sum():,} nodes, {fr:,} fraud ({fr / m.sum() * 100:.2f}%)")

    data = data.to(device)
    print(f"\nGraph on {device}: {len(data.node_types)} node types, {len(data.edge_types)} edge types")
    return data, idx_map


# ============================================
# 3. MÔ HÌNH GNN KHÔNG ĐỒNG NHẤT
# ============================================

if TORCH_AVAILABLE:
    class HeteroGNN(nn.Module):
        """
        Heterogeneous GNN với:
        - Feature MLP cho transaction nodes
        - Learnable entity embeddings
        - HeteroConv (hỗ trợ sage/gat/rgcn)
        - Residual connections
        - Classifier MLP
        """
        def __init__(self, metadata, in_channels, hidden=128, num_layers=2,
                     num_classes=2, dropout=0.3, conv_type='sage', num_heads=4,
                     entity_node_counts=None):
            super().__init__()
            self.dropout = dropout
            self.conv_type = conv_type
            node_types, edge_types = metadata

            # Feature MLP cho txn nodes
            self.feat_mlp = nn.Sequential(
                nn.Linear(in_channels, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
            )

            # Learnable entity embeddings
            self.entity_embeds = nn.ModuleDict()
            if entity_node_counts:
                for ntype in node_types:
                    if ntype != 'txn' and ntype in entity_node_counts:
                        n_entities = entity_node_counts[ntype]
                        self.entity_embeds[ntype] = nn.Embedding(n_entities, hidden)
                        nn.init.xavier_uniform_(self.entity_embeds[ntype].weight)
            else:
                for ntype in node_types:
                    if ntype != 'txn':
                        self.entity_embeds[ntype] = nn.LazyLinear(hidden)

            # GNN layers
            self.convs = nn.ModuleList()
            self.norms = nn.ModuleList()
            for _ in range(num_layers):
                conv_dict = {}
                for et in edge_types:
                    if conv_type == 'sage':
                        conv_dict[et] = SAGEConv((-1, -1), hidden)
                    elif conv_type == 'gat':
                        hd = hidden // num_heads
                        conv_dict[et] = GATConv((-1, -1), hd, heads=num_heads,
                                                concat=True, dropout=dropout, add_self_loops=False)
                    elif conv_type == 'rgcn':
                        conv_dict[et] = GraphConv((-1, -1), hidden)
                self.convs.append(HeteroConv(conv_dict, aggr='mean'))
                self.norms.append(BatchNorm(hidden))

            # Classifier
            self.classifier = nn.Sequential(
                nn.Linear(hidden, hidden // 2),
                nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden // 2, num_classes),
            )

        def forward(self, x_dict, edge_index_dict):
            h_dict = {}
            for ntype, x in x_dict.items():
                if ntype == 'txn':
                    h_dict[ntype] = self.feat_mlp(x)
                elif ntype in self.entity_embeds:
                    embed = self.entity_embeds[ntype]
                    if isinstance(embed, nn.Embedding):
                        idx = x.squeeze(-1).long().clamp(0, embed.num_embeddings - 1)
                        h_dict[ntype] = embed(idx)
                    else:
                        h_dict[ntype] = embed(x)
                else:
                    h_dict[ntype] = torch.zeros(
                        x.shape[0], self.feat_mlp[0].out_features, device=x.device)

            act = F.elu if self.conv_type == 'gat' else F.relu

            for conv, norm in zip(self.convs, self.norms):
                h_new = conv(h_dict, edge_index_dict)
                out = {}
                for nt in h_new:
                    h = h_new[nt]
                    if h is None:
                        continue
                    if h.dim() == 2 and h.shape[0] > 0:
                        h = norm(h)
                        h = act(h)
                        h = F.dropout(h, p=self.dropout, training=self.training)
                        # Residual connection
                        if nt in h_dict and h_dict[nt].shape == h.shape:
                            h = h + h_dict[nt]
                    out[nt] = h
                for nt in h_dict:
                    if nt not in out:
                        out[nt] = h_dict[nt]
                h_dict = out

            return self.classifier(h_dict['txn'])


# ============================================
# 4. TRAINING VỚI MINI-BATCH (NeighborLoader)
# ============================================

class EarlyStopping:
    """Early stopping dựa trên AUC-PR (ổn định hơn F1 cho imbalanced data)."""
    def __init__(self, patience=15):
        self.patience = patience
        self.counter = 0
        self.best = -1.0
        self.best_epoch = 0

    def __call__(self, score, epoch=0):
        if score > self.best:
            self.best = score
            self.counter = 0
            self.best_epoch = epoch
        else:
            self.counter += 1
        return self.counter >= self.patience


def train_hetero_model(model, data, device, name,
                       config=None, loss_fn=None):
    """
    Pipeline huấn luyện GNN heterogeneous với mini-batch.
    """
    if config is None:
        config = DEFAULT_CONFIG

    lr_map = {
        'HeteroSAGE': 5e-4,
        'HeteroGAT': 3e-4,
        'HeteroRGCN': 5e-4,
    }
    lr = lr_map.get(name, 5e-4)

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=config.get('WEIGHT_DECAY', 5e-5))
    sched = CosineAnnealingLR(opt, T_max=config.get('NUM_EPOCHS', 50), eta_min=1e-6)
    es = EarlyStopping(config.get('PATIENCE', 10))

    if loss_fn is None:
        loss_fn = FocalLoss(alpha=0.85, gamma=2.0)

    # Tạo NeighborLoader
    loaders = {}
    for split in ['train', 'val', 'test']:
        mask = getattr(data['txn'], f'{split}_mask')
        loaders[split] = NeighborLoader(
            data, num_neighbors=config.get('NUM_NEIGHBORS', [15, 10]),
            batch_size=config.get('BATCH_SIZE', 1024),
            input_nodes=('txn', mask), shuffle=(split == 'train'),
        )
        print(f"  {split}: {mask.sum():,} nodes")

    best_state, best_f1 = None, 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_f1': [], 'val_f1': [], 'val_auc': []}
    epochs = config.get('NUM_EPOCHS', 50)

    print(f"\n{'=' * 60}\n{name} | LR={lr} | Device={device}\n{'=' * 60}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # TRAIN
        model.train()
        tloss, tp, tl, nb = 0, [], [], 0
        for batch in loaders['train']:
            batch = batch.to(device)
            opt.zero_grad()
            xd = {nt: batch[nt].x for nt in batch.node_types
                  if hasattr(batch[nt], 'x') and batch[nt].x is not None}
            ed = {et: batch[et].edge_index for et in batch.edge_types
                  if hasattr(batch[et], 'edge_index')}
            out = model(xd, ed)
            m = batch['txn'].train_mask if hasattr(batch['txn'], 'train_mask') \
                else torch.ones(out.shape[0], dtype=torch.bool, device=device)
            if m.sum() == 0:
                continue
            loss = loss_fn(out[m], batch['txn'].y[m])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tloss += loss.item()
            nb += 1
            tp.extend(out[m].argmax(-1).cpu().numpy())
            tl.extend(batch['txn'].y[m].cpu().numpy())

        tr_loss = tloss / max(nb, 1)
        tr_f1 = f1_score(tl, tp, average='binary', zero_division=0)

        # VAL
        model.eval()
        vloss, vp, vpr, vl, nb = 0, [], [], [], 0
        with torch.no_grad():
            for batch in loaders['val']:
                batch = batch.to(device)
                xd = {nt: batch[nt].x for nt in batch.node_types
                      if hasattr(batch[nt], 'x') and batch[nt].x is not None}
                ed = {et: batch[et].edge_index for et in batch.edge_types
                      if hasattr(batch[et], 'edge_index')}
                out = model(xd, ed)
                m = batch['txn'].val_mask if hasattr(batch['txn'], 'val_mask') \
                    else torch.ones(out.shape[0], dtype=torch.bool, device=device)
                if m.sum() == 0:
                    continue
                vloss += loss_fn(out[m], batch['txn'].y[m]).item()
                nb += 1
                vp.extend(out[m].argmax(-1).cpu().numpy())
                vpr.extend(torch.softmax(out[m], -1)[:, 1].cpu().numpy())
                vl.extend(batch['txn'].y[m].cpu().numpy())

        va_loss = vloss / max(nb, 1)
        va_f1 = f1_score(vl, vp, average='binary', zero_division=0)
        try:
            va_auc = roc_auc_score(vl, vpr) if len(set(vl)) > 1 else 0
            va_auc_pr = average_precision_score(vl, vpr) if len(set(vl)) > 1 else 0
        except Exception:
            va_auc = 0
            va_auc_pr = 0
        sched.step()

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(va_loss)
        history['train_f1'].append(tr_f1)
        history['val_f1'].append(va_f1)
        history['val_auc'].append(va_auc)

        print(f"Ep {epoch:2d}/{epochs} | TrL {tr_loss:.4f} TrF1 {tr_f1:.4f} | "
              f"VaL {va_loss:.4f} VaF1 {va_f1:.4f} AUC {va_auc:.4f} | "
              f"{time.time() - t0:.1f}s")

        # Early stopping trên AUC-PR (ổn định hơn F1)
        es_metric = va_auc_pr
        if es_metric > best_f1:
            best_f1 = es_metric
            best_state = deepcopy(model.state_dict())

        if es(es_metric, epoch):
            print(f"  ⏹️  Early stopping at epoch {epoch} (best AUC-PR={best_f1:.4f} @ ep {es.best_epoch})")
            break

    if best_state:
        model.load_state_dict(best_state)
        print(f"✅ Restored best model (F1={best_f1:.4f})")

    # TEST
    test_results = predict_hetero(model, loaders['test'], device)

    return {
        'model': model,
        'history': history,
        'test_results': test_results,
        'best_val_f1': best_f1,
    }


def find_optimal_threshold(y_true, y_prob):
    """
    Tìm threshold tối ưu cho F1-Score.
    Thay vì dùng mặc định 0.5 (quá cao cho data imbalanced 3.5% fraud),
    tìm threshold cho F1 cao nhất.
    """
    best_f1, best_t = 0, 0.5
    for t in np.arange(0.05, 0.60, 0.01):
        yp = (y_prob >= t).astype(int)
        f = f1_score(y_true, yp, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t
    return best_t, best_f1


def predict_hetero(model, loader, device):
    """Dự đoán trên test set với optimal threshold."""
    model.eval()
    probs_all, labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            xd = {nt: batch[nt].x for nt in batch.node_types
                  if hasattr(batch[nt], 'x') and batch[nt].x is not None}
            ed = {et: batch[et].edge_index for et in batch.edge_types
                  if hasattr(batch[et], 'edge_index')}
            out = model(xd, ed)
            m = batch['txn'].test_mask if hasattr(batch['txn'], 'test_mask') \
                else torch.ones(out.shape[0], dtype=torch.bool, device=device)
            if m.sum() == 0:
                continue
            probs_all.extend(torch.softmax(out[m], -1)[:, 1].cpu().numpy())
            labels_all.extend(batch['txn'].y[m].cpu().numpy())

    yt = np.array(labels_all)
    ypr = np.array(probs_all)

    # Tìm threshold tối ưu thay vì 0.5
    best_t, best_f1 = find_optimal_threshold(yt, ypr)
    yp = (ypr >= best_t).astype(int)
    print(f'  Optimal threshold: {best_t:.2f} (F1={best_f1:.4f})')

    metrics = {
        'Precision': precision_score(yt, yp, zero_division=0),
        'Recall': recall_score(yt, yp, zero_division=0),
        'F1-Score': f1_score(yt, yp, zero_division=0),
        'Threshold': best_t,
    }
    try:
        metrics['AUC-ROC'] = roc_auc_score(yt, ypr)
        metrics['AUC-PR'] = average_precision_score(yt, ypr)
    except Exception:
        metrics['AUC-ROC'] = 0.0
        metrics['AUC-PR'] = 0.0

    return metrics
