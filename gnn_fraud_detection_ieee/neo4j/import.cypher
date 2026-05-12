// ============================================
// import.cypher - Import dữ liệu IEEE-CIS vào Neo4j
// ============================================
// Khóa luận tốt nghiệp: Phát hiện giao dịch gian lận
// dựa trên mạng Neural đồ thị (GNN)
//
// Database: db_ieee
// Hướng dẫn:
// 1. Chạy `:use db_ieee` trong Neo4j Browser trước
// 2. Copy file CSV vào thư mục import/ của Neo4j
// 3. Chạy từng block lệnh theo thứ tự (TỪNG BLOCK MỘT)
// ============================================

// ----- BƯỚC 1: Tạo Constraints (chạy từng dòng) -----
CREATE CONSTRAINT tx_id IF NOT EXISTS FOR (t:Transaction) REQUIRE t.id IS UNIQUE;

CREATE CONSTRAINT card_id IF NOT EXISTS FOR (c:Card) REQUIRE c.card_id IS UNIQUE;

CREATE CONSTRAINT email_domain IF NOT EXISTS FOR (e:Email) REQUIRE e.domain IS UNIQUE;

CREATE CONSTRAINT device_info IF NOT EXISTS FOR (d:Device) REQUIRE d.device_info IS UNIQUE;

// ----- BƯỚC 2: Import Transaction Nodes -----
// Lưu ý: Chạy riêng block này
LOAD CSV WITH HEADERS FROM 'file:///train_transaction.csv' AS row
CALL {
  WITH row
  CREATE (t:Transaction {
    id: toInteger(row.TransactionID),
    amount: toFloat(row.TransactionAmt),
    dt: toInteger(row.TransactionDT),
    product_cd: row.ProductCD,
    is_fraud: toInteger(row.isFraud),
    card1: row.card1,
    card4: row.card4,
    card6: row.card6,
    addr1: row.addr1,
    p_email: row.P_emaildomain
  })
} IN TRANSACTIONS OF 10000 ROWS;

// ----- BƯỚC 3: Tạo Card Nodes & Relationships -----
MATCH (t:Transaction) WHERE t.card1 IS NOT NULL
CALL {
  WITH t
  MERGE (c:Card {card_id: t.card1 + '_' + COALESCE(t.card4,'') + '_' + COALESCE(t.card6,'')})
  MERGE (t)-[:USES_CARD]->(c)
} IN TRANSACTIONS OF 10000 ROWS;

// ----- BƯỚC 4: Tạo Email Nodes & Relationships -----
MATCH (t:Transaction) WHERE t.p_email IS NOT NULL
CALL {
  WITH t
  MERGE (e:Email {domain: t.p_email})
  MERGE (t)-[:USES_EMAIL]->(e)
} IN TRANSACTIONS OF 10000 ROWS;

// ----- BƯỚC 5: Import Identity & Tạo Device Nodes -----
LOAD CSV WITH HEADERS FROM 'file:///train_identity.csv' AS row
CALL {
  WITH row
  WITH row WHERE row.DeviceInfo IS NOT NULL
  MATCH (t:Transaction {id: toInteger(row.TransactionID)})
  MERGE (d:Device {device_info: row.DeviceInfo})
  MERGE (t)-[:USES_DEVICE]->(d)
} IN TRANSACTIONS OF 10000 ROWS;

// ----- BƯỚC 6: Tạo Indexes bổ sung -----
CREATE INDEX tx_fraud IF NOT EXISTS FOR (t:Transaction) ON (t.is_fraud);

CREATE INDEX tx_amount IF NOT EXISTS FOR (t:Transaction) ON (t.amount);

// ----- BƯỚC 7: Kiểm tra kết quả -----
MATCH (n) RETURN labels(n)[0] AS Label, count(n) AS Count;
