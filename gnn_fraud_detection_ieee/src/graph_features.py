"""
============================================
graph_features.py - Module trích xuất đặc trưng đồ thị
============================================
Khóa luận tốt nghiệp: Phát hiện giao dịch gian lận
dựa trên mạng Neural đồ thị (GNN)

Module này chứa các hàm:
- Kết nối Neo4j và trích xuất graph features
- Tính toán các đặc trưng đồ thị: Degree, PageRank, Betweenness, etc.
- Community Detection (Louvain)
- Export và merge graph features với tabular data
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import warnings

from src.utils import CONFIG, print_separator


# ============================================
# 1. KẾT NỐI NEO4J
# ============================================

class Neo4jConnection:
    """
    Class quản lý kết nối tới Neo4j Database.
    
    Sử dụng Neo4j Python Driver chính thức.
    
    Parameters
    ----------
    uri : str
        URI kết nối (vd: bolt://localhost:7687)
    user : str
        Username
    password : str
        Password
    database : str
        Tên database (mặc định: db_ieee)
    """
    
    def __init__(self, uri: str = None, user: str = None, password: str = None, database: str = None):
        from neo4j import GraphDatabase
        
        self.uri = uri or CONFIG["neo4j_uri"]
        self.user = user or CONFIG["neo4j_user"]
        self.password = password or CONFIG["neo4j_password"]
        self.database = database or CONFIG.get("neo4j_database", "dbieee")
        
        self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        print(f"✅ Đã kết nối Neo4j: {self.uri} (database: {self.database})")
    
    def close(self):
        """Đóng kết nối."""
        if self.driver:
            self.driver.close()
            print("🔌 Đã đóng kết nối Neo4j")
    
    def run_query(self, query: str, parameters: dict = None) -> list:
        """
        Chạy Cypher query và trả về kết quả.
        
        Parameters
        ----------
        query : str
            Câu truy vấn Cypher
        parameters : dict, optional
            Tham số cho query
        
        Returns
        -------
        list
            Danh sách kết quả
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]
    
    def run_query_to_df(self, query: str, parameters: dict = None) -> pd.DataFrame:
        """
        Chạy Cypher query và trả về DataFrame.
        
        Parameters
        ----------
        query : str
            Câu truy vấn Cypher
        parameters : dict, optional
            Tham số cho query
        
        Returns
        -------
        pd.DataFrame
        """
        results = self.run_query(query, parameters)
        if results:
            return pd.DataFrame(results)
        return pd.DataFrame()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# ============================================
# 2. TẠO ĐỒ THỊ TRONG NEO4J
# ============================================

def get_graph_creation_queries() -> Dict[str, str]:
    """
    Trả về các Cypher queries để tạo đồ thị trong Neo4j.
    
    Returns
    -------
    dict
        Dictionary mapping tên bước → Cypher query
    """
    queries = {
        # Tạo constraints và indexes
        "create_constraints": """
            CREATE CONSTRAINT IF NOT EXISTS FOR (t:Transaction) REQUIRE t.id IS UNIQUE;
            CREATE CONSTRAINT IF NOT EXISTS FOR (c:Card) REQUIRE c.card_id IS UNIQUE;
            CREATE CONSTRAINT IF NOT EXISTS FOR (e:Email) REQUIRE e.domain IS UNIQUE;
            CREATE CONSTRAINT IF NOT EXISTS FOR (d:Device) REQUIRE d.device_info IS UNIQUE;
        """,
        
        # Tạo Transaction nodes
        "create_transactions": """
            LOAD CSV WITH HEADERS FROM 'file:///transactions.csv' AS row
            CREATE (t:Transaction {
                id: toInteger(row.TransactionID),
                amount: toFloat(row.TransactionAmt),
                dt: toInteger(row.TransactionDT),
                product_cd: row.ProductCD,
                is_fraud: toInteger(row.isFraud)
            })
        """,
        
        # Tạo Card nodes và relationships
        "create_cards": """
            LOAD CSV WITH HEADERS FROM 'file:///transactions.csv' AS row
            WITH row WHERE row.card1 IS NOT NULL
            MERGE (c:Card {card_id: row.card1 + '_' + COALESCE(row.card4,'') + '_' + COALESCE(row.card6,'')})
            WITH c, row
            MATCH (t:Transaction {id: toInteger(row.TransactionID)})
            CREATE (t)-[:USES_CARD]->(c)
        """,
        
        # Tạo Email nodes và relationships
        "create_emails": """
            LOAD CSV WITH HEADERS FROM 'file:///transactions.csv' AS row
            WITH row WHERE row.P_emaildomain IS NOT NULL
            MERGE (e:Email {domain: row.P_emaildomain})
            WITH e, row
            MATCH (t:Transaction {id: toInteger(row.TransactionID)})
            CREATE (t)-[:USES_EMAIL]->(e)
        """,
        
        # Tạo Device nodes và relationships
        "create_devices": """
            LOAD CSV WITH HEADERS FROM 'file:///identity.csv' AS row
            WITH row WHERE row.DeviceInfo IS NOT NULL
            MERGE (d:Device {device_info: row.DeviceInfo})
            WITH d, row
            MATCH (t:Transaction {id: toInteger(row.TransactionID)})
            CREATE (t)-[:USES_DEVICE]->(d)
        """,
        
        # Tạo indexes cho performance
        "create_indexes": """
            CREATE INDEX IF NOT EXISTS FOR (t:Transaction) ON (t.id);
            CREATE INDEX IF NOT EXISTS FOR (c:Card) ON (c.card_id);
            CREATE INDEX IF NOT EXISTS FOR (e:Email) ON (e.domain);
            CREATE INDEX IF NOT EXISTS FOR (d:Device) ON (d.device_info);
        """,
    }
    
    return queries


# ============================================
# 3. TRÍCH XUẤT ĐẶC TRƯNG ĐỒ THỊ TỪ NEO4J
# ============================================

def extract_degree_centrality(conn: Neo4jConnection) -> pd.DataFrame:
    """
    Trích xuất Degree Centrality cho các Transaction nodes.
    
    Degree Centrality đo lường mức độ kết nối của một node.
    Giao dịch gian lận thường có degree khác biệt so với bình thường.
    
    Parameters
    ----------
    conn : Neo4jConnection
        Kết nối Neo4j
    
    Returns
    -------
    pd.DataFrame
        DataFrame với cột TransactionID và degree centrality
    """
    query = """
    MATCH (t:Transaction)
    OPTIONAL MATCH (t)-[r]-()
    WITH t, count(r) as degree
    RETURN t.id AS TransactionID,
           degree AS graph_degree,
           toFloat(degree) / (CASE WHEN degree > 0 THEN degree ELSE 1 END) AS graph_degree_norm
    """
    
    df = conn.run_query_to_df(query)
    print(f"✅ Degree Centrality: {len(df)} nodes")
    return df


def extract_pagerank(conn: Neo4jConnection, project_name: str = "fraud_graph") -> pd.DataFrame:
    """
    Trích xuất PageRank cho các Transaction nodes.
    Sử dụng Neo4j Graph Data Science (GDS) library.
    
    PageRank đo lường "tầm quan trọng" của node dựa trên 
    cấu trúc liên kết. Giao dịch gian lận có thể có PageRank
    cao nếu kết nối với nhiều entities đáng ngờ.
    
    Parameters
    ----------
    conn : Neo4jConnection
        Kết nối Neo4j
    project_name : str
        Tên graph projection trong GDS
    
    Returns
    -------
    pd.DataFrame
    """
    # Tạo graph projection nếu chưa có
    # Sử dụng UNDIRECTED orientation (yêu cầu bởi LocalClusteringCoefficient)
    try:
        conn.run_query(f"""
            CALL gds.graph.project(
                '{project_name}',
                ['Transaction', 'Card', 'Email', 'Device'],
                {{
                    USES_CARD: {{orientation: 'UNDIRECTED'}},
                    USES_EMAIL: {{orientation: 'UNDIRECTED'}},
                    USES_DEVICE: {{orientation: 'UNDIRECTED'}}
                }}
            )
        """)
    except Exception:
        # Graph projection đã tồn tại
        pass
    
    # Chạy PageRank
    query = f"""
    CALL gds.pageRank.stream('{project_name}')
    YIELD nodeId, score
    WITH gds.util.asNode(nodeId) AS node, score
    WHERE node:Transaction
    RETURN node.id AS TransactionID, score AS graph_pagerank
    """
    
    df = conn.run_query_to_df(query)
    print(f"✅ PageRank: {len(df)} nodes")
    return df


def extract_community_detection(
    conn: Neo4jConnection, 
    project_name: str = "fraud_graph"
) -> pd.DataFrame:
    """
    Phát hiện cộng đồng (Community Detection) bằng thuật toán Louvain.
    
    Louvain tìm các nhóm nodes có liên kết chặt chẽ.
    Giao dịch gian lận thường tập trung trong các cộng đồng nhỏ.
    
    Parameters
    ----------
    conn : Neo4jConnection
    project_name : str
    
    Returns
    -------
    pd.DataFrame
    """
    query = f"""
    CALL gds.louvain.stream('{project_name}')
    YIELD nodeId, communityId
    WITH gds.util.asNode(nodeId) AS node, communityId
    WHERE node:Transaction
    RETURN node.id AS TransactionID, 
           communityId AS graph_community_id
    """
    
    df = conn.run_query_to_df(query)
    
    # Tính kích thước cộng đồng (feature hữu ích)
    community_size = df.groupby("graph_community_id").size().reset_index(name="graph_community_size")
    df = df.merge(community_size, on="graph_community_id", how="left")
    
    print(f"✅ Community Detection: {len(df)} nodes, {df['graph_community_id'].nunique()} communities")
    return df


def extract_betweenness_centrality(
    conn: Neo4jConnection,
    project_name: str = "fraud_graph",
    sampling_size: int = 1000
) -> pd.DataFrame:
    """
    Trích xuất Betweenness Centrality (xấp xỉ bằng sampling).
    
    Betweenness Centrality đo mức độ "cầu nối" của node.
    Node có betweenness cao nằm trên nhiều đường đi ngắn nhất.
    
    LƯU Ý: Betweenness chính xác có O(V×E), quá chậm cho đồ thị lớn.
    Sử dụng samplingSize để tính xấp xỉ (nhanh hơn rất nhiều).
    
    Parameters
    ----------
    conn : Neo4jConnection
    project_name : str
    sampling_size : int
        Số node dùng để ước lượng (mặc định 1000, càng lớn càng chính xác nhưng chậm hơn)
    
    Returns
    -------
    pd.DataFrame
    """
    query = f"""
    CALL gds.betweenness.stream('{project_name}', {{
        samplingSize: {sampling_size},
        samplingSeed: 42
    }})
    YIELD nodeId, score
    WITH gds.util.asNode(nodeId) AS node, score
    WHERE node:Transaction
    RETURN node.id AS TransactionID, score AS graph_betweenness
    """
    
    print(f"⏳ Betweenness Centrality (sampling={sampling_size})...")
    df = conn.run_query_to_df(query)
    print(f"✅ Betweenness Centrality: {len(df)} nodes")
    return df


def extract_clustering_coefficient(conn: Neo4jConnection) -> pd.DataFrame:
    """
    Trích xuất Local Clustering Coefficient.
    
    Clustering coefficient đo mức độ "nhóm" của neighbors.
    Giao dịch hợp lệ thường có clustering coefficient cao
    (neighbors kết nối lẫn nhau), trong khi gian lận thường thấp.
    
    Parameters
    ----------
    conn : Neo4jConnection
    
    Returns
    -------
    pd.DataFrame
    """
    query = """
    CALL gds.localClusteringCoefficient.stream('fraud_graph')
    YIELD nodeId, localClusteringCoefficient
    WITH gds.util.asNode(nodeId) AS node, localClusteringCoefficient
    WHERE node:Transaction
    RETURN node.id AS TransactionID, 
           localClusteringCoefficient AS graph_clustering_coeff
    """
    
    df = conn.run_query_to_df(query)
    print(f"✅ Clustering Coefficient: {len(df)} nodes")
    return df


# ============================================
# 4. TRÍCH XUẤT ĐẶC TRƯNG ĐỒ THỊ KHÔNG CẦN NEO4J
# ============================================

def compute_graph_features_pandas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính toán graph-like features trực tiếp từ pandas DataFrame
    mà KHÔNG cần Neo4j. Phương pháp này nhanh hơn và phù hợp
    khi không có Neo4j.
    
    Ý tưởng: Sử dụng các shared entities (card, email, device) 
    để tính các đặc trưng mô phỏng cấu trúc đồ thị.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame IEEE-CIS (đã merge transaction + identity)
    
    Returns
    -------
    pd.DataFrame
        DataFrame gốc + các graph features mới
    """
    df = df.copy()
    n_before = df.shape[1]
    
    # --- 4.1 Degree features: đếm số giao dịch chia sẻ cùng entity ---
    shared_entities = {
        "card1": "graph_card1_degree",
        "card2": "graph_card2_degree", 
        "addr1": "graph_addr1_degree",
        "addr2": "graph_addr2_degree",
        "P_emaildomain": "graph_p_email_degree",
        "R_emaildomain": "graph_r_email_degree",
    }
    
    # Thêm DeviceInfo nếu có
    if "DeviceInfo" in df.columns:
        shared_entities["DeviceInfo"] = "graph_device_degree"
    
    for entity_col, feature_name in shared_entities.items():
        if entity_col in df.columns:
            degree = df.groupby(entity_col)[entity_col].transform("count")
            df[feature_name] = degree
    
    # --- 4.2 Fraud rate features: tỷ lệ fraud trung bình theo entity ---
    if "isFraud" in df.columns:
        fraud_entities = ["card1", "card2", "addr1", "P_emaildomain"]
        for entity_col in fraud_entities:
            if entity_col in df.columns:
                fraud_rate = df.groupby(entity_col)["isFraud"].transform("mean")
                df[f"graph_{entity_col}_fraud_rate"] = fraud_rate
    
    # --- 4.3 Transaction frequency features ---
    if "card1" in df.columns and "TransactionDT" in df.columns:
        # Số giao dịch trong cùng ngày theo card1
        df["_day"] = df["TransactionDT"] // (24 * 3600)
        daily_txn = df.groupby(["card1", "_day"])["TransactionID"].transform("count")
        df["graph_card1_daily_txn"] = daily_txn
        
        # Khoảng cách thời gian giữa các giao dịch cùng card
        df_sorted = df.sort_values(["card1", "TransactionDT"])
        df["graph_card1_time_diff"] = df_sorted.groupby("card1")["TransactionDT"].diff()
        df["graph_card1_time_diff"].fillna(-1, inplace=True)
        
        df.drop(columns=["_day"], inplace=True)
    
    # --- 4.4 Amount deviation features ---
    for entity_col in ["card1", "addr1", "P_emaildomain"]:
        if entity_col in df.columns:
            entity_mean = df.groupby(entity_col)["TransactionAmt"].transform("mean")
            entity_std = df.groupby(entity_col)["TransactionAmt"].transform("std")
            entity_std = entity_std.fillna(1)
            
            df[f"graph_{entity_col}_amt_zscore"] = (
                (df["TransactionAmt"] - entity_mean) / (entity_std + 1e-8)
            )
    
    # --- 4.5 Unique entity count features ---
    if "card1" in df.columns:
        for other_col in ["addr1", "P_emaildomain"]:
            if other_col in df.columns:
                unique_count = df.groupby("card1")[other_col].transform("nunique")
                df[f"graph_card1_unique_{other_col}"] = unique_count
    
    n_after = df.shape[1]
    print(f"✅ Graph features (pandas): {n_before} → {n_after} features "
          f"(+{n_after - n_before} mới)")
    
    return df


# ============================================
# 5. TỔNG HỢP GRAPH FEATURES TỪ NEO4J
# ============================================

def extract_all_graph_features_neo4j(
    conn: Neo4jConnection,
    project_name: str = "fraud_graph"
) -> pd.DataFrame:
    """
    Trích xuất TẤT CẢ graph features từ Neo4j GDS.
    
    Bao gồm:
    - Degree Centrality
    - PageRank
    - Betweenness Centrality
    - Community Detection (Louvain)
    - Clustering Coefficient
    
    Parameters
    ----------
    conn : Neo4jConnection
    project_name : str
    
    Returns
    -------
    pd.DataFrame
        DataFrame tổng hợp tất cả graph features
    """
    print_separator("Trích xuất Graph Features từ Neo4j")
    
    # Trích xuất từng loại feature
    df_degree = extract_degree_centrality(conn)
    df_pagerank = extract_pagerank(conn, project_name)
    df_community = extract_community_detection(conn, project_name)
    df_betweenness = extract_betweenness_centrality(conn, project_name)
    df_clustering = extract_clustering_coefficient(conn)
    
    # Merge tất cả features
    df_graph = df_degree
    for df_feat in [df_pagerank, df_community, df_betweenness, df_clustering]:
        df_graph = df_graph.merge(df_feat, on="TransactionID", how="left")
    
    # Điền missing values
    graph_cols = [c for c in df_graph.columns if c.startswith("graph_")]
    df_graph[graph_cols] = df_graph[graph_cols].fillna(0)
    
    print(f"\n📊 Tổng hợp: {len(df_graph)} giao dịch × {len(graph_cols)} graph features")
    print(f"   Features: {graph_cols}")
    
    return df_graph


def merge_graph_features(
    df_tabular: pd.DataFrame,
    df_graph: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge graph features với dữ liệu tabular.
    
    Parameters
    ----------
    df_tabular : pd.DataFrame
        Dữ liệu tabular gốc
    df_graph : pd.DataFrame
        Graph features (có cột TransactionID)
    
    Returns
    -------
    pd.DataFrame
        DataFrame kết hợp tabular + graph features
    """
    df_merged = df_tabular.merge(df_graph, on="TransactionID", how="left")
    
    # Điền missing cho transactions không có graph features
    graph_cols = [c for c in df_graph.columns if c.startswith("graph_")]
    df_merged[graph_cols] = df_merged[graph_cols].fillna(0)
    
    print(f"✅ Merge tabular + graph: {df_merged.shape}")
    
    return df_merged


def get_graph_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Lấy danh sách tên các cột graph features.
    
    Parameters
    ----------
    df : pd.DataFrame
    
    Returns
    -------
    List[str]
    """
    return [c for c in df.columns if c.startswith("graph_")]


def get_tabular_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Lấy danh sách tên các cột tabular features (không bao gồm graph).
    
    Parameters
    ----------
    df : pd.DataFrame
    
    Returns
    -------
    List[str]
    """
    exclude = ["TransactionID", "isFraud", "TransactionDT"]
    graph_cols = get_graph_feature_columns(df)
    return [c for c in df.columns 
            if c not in exclude 
            and c not in graph_cols
            and df[c].dtype != "object"]
