// ------------------------------ 常用展示查询 ------------------------------
// 查看某一指南下的整体超图（这里以 AF 为例）
MATCH p=(h:Hyperedge)-[:TAIL|HEAD]->(v:Variable)
WHERE h.guideline = 'AF'
RETURN p LIMIT 400;

// 查看形成环的规则依赖主干：规则 -> 规则
MATCH p=(a:Hyperedge)-[:DEPENDS_ON]->(b:Hyperedge)
RETURN p LIMIT 500;

// 查看最大强连通分量；inGiant 已在 data/hypergraph.json 中预先算好
MATCH p=(a:Hyperedge)-[:DEPENDS_ON]->(b:Hyperedge)
WHERE a.inGiant AND b.inGiant
RETURN p LIMIT 800;

// 被最多规则读取的变量：也就是规则库里的“共享临床状态”
MATCH (v:Variable)<-[:TAIL]-(h:Hyperedge)
RETURN v.name AS variable, count(h) AS rules
ORDER BY rules DESC LIMIT 25;

// 通过同一个变量发生的跨指南信息流
MATCH (p:Hyperedge)-[:HEAD]->(v:Variable)<-[:TAIL]-(c:Hyperedge)
WHERE p.guideline <> c.guideline
RETURN v.name AS variable, p.guideline AS producer, c.guideline AS consumer,
       count(*) AS links ORDER BY links DESC;

// 尚未消解的规则冲突
MATCH (a:Hyperedge)-[c:CONFLICTS_WITH]->(b:Hyperedge)
WHERE c.resolved = 'false'
RETURN a.id, b.id, c.var LIMIT 100;

// 查看某一条规则的完整证据链
MATCH (h:Hyperedge {id: 'AF-R030-0'})-[:EVIDENCED_BY]->(s:Span)
RETURN h.id, h.population, s.text, s.sourceFile, s.line;

// 查看 fallback 和自动安全出口的数量，统计时必须与抽取规则分开
MATCH (h:Hyperedge)
WHERE h.origin IN ['fallback', 'safety_exit']
RETURN h.origin, count(*) AS n ORDER BY h.origin;
