// ============================================
// queries.cypher - Truy vấn phân tích đồ thị
// ============================================

// ----- Thống kê tổng quan -----
MATCH (n) RETURN labels(n)[0] AS Label, count(n) AS Count;
MATCH ()-[r]->() RETURN type(r) AS Relationship, count(r) AS Count;

// ----- Phân tích Fraud -----
MATCH (t:Transaction) RETURN t.is_fraud AS Fraud, count(t) AS Count;

// ----- Degree Centrality -----
MATCH (t:Transaction)
OPTIONAL MATCH (t)-[r]-()
RETURN t.id AS TransactionID, count(r) AS degree
ORDER BY degree DESC LIMIT 20;

// ----- Card có nhiều fraud nhất -----
MATCH (t:Transaction)-[:USES_CARD]->(c:Card)
WHERE t.is_fraud = 1
RETURN c.card_id, count(t) AS fraud_count
ORDER BY fraud_count DESC LIMIT 20;

// ----- GDS: Tạo Graph Projection -----
CALL gds.graph.project(
  'fraud_graph',
  ['Transaction', 'Card', 'Email', 'Device'],
  {
    USES_CARD: {orientation: 'UNDIRECTED'},
    USES_EMAIL: {orientation: 'UNDIRECTED'},
    USES_DEVICE: {orientation: 'UNDIRECTED'}
  }
);

// ----- GDS: PageRank -----
CALL gds.pageRank.stream('fraud_graph')
YIELD nodeId, score
WITH gds.util.asNode(nodeId) AS node, score
WHERE node:Transaction
RETURN node.id AS TransactionID, score AS pagerank
ORDER BY score DESC LIMIT 20;

// ----- GDS: Louvain Community Detection -----
CALL gds.louvain.stream('fraud_graph')
YIELD nodeId, communityId
WITH gds.util.asNode(nodeId) AS node, communityId
WHERE node:Transaction
RETURN node.id AS TransactionID, communityId
LIMIT 100;

// ----- GDS: Betweenness Centrality -----
CALL gds.betweenness.stream('fraud_graph')
YIELD nodeId, score
WITH gds.util.asNode(nodeId) AS node, score
WHERE node:Transaction
RETURN node.id AS TransactionID, score AS betweenness
ORDER BY score DESC LIMIT 20;

// ----- Xóa Graph Projection -----
CALL gds.graph.drop('fraud_graph');
