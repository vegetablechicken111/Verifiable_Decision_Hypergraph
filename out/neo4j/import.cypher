// 可验证决策超图 -> Neo4j 导入脚本
// 注意：这个文件只是脚本，执行它之前不会有任何数据进入 Neo4j。
// 第 1 步：把本目录下所有 CSV 复制到 <NEO4J_HOME>/import/
// 第 2 步：在 Neo4j Browser 中运行本文件，或执行 cypher-shell -f import.cypher

// 先建立唯一约束，保证 id 不重复，后续 MERGE 才能安全地“存在则更新”。
CREATE CONSTRAINT hg_guideline IF NOT EXISTS FOR (n:Guideline) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT hg_section IF NOT EXISTS FOR (n:Section) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT hg_variable IF NOT EXISTS FOR (n:Variable) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT hg_hyperedge IF NOT EXISTS FOR (n:Hyperedge) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT hg_recommendation IF NOT EXISTS FOR (n:Recommendation) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT hg_span IF NOT EXISTS FOR (n:Span) REQUIRE n.id IS UNIQUE;

LOAD CSV WITH HEADERS FROM 'file:///nodes_guidelines.csv' AS r
MERGE (g:Guideline {id: r.guidelineId})
SET g.short = r.short, g.title = r.title, g.hyperedges = toInteger(r.hyperedges);

LOAD CSV WITH HEADERS FROM 'file:///nodes_sections.csv' AS r
MERGE (s:Section {id: r.sectionId})
SET s.title = r.title, s.guideline = r.guidelineId;

LOAD CSV WITH HEADERS FROM 'file:///nodes_variables.csv' AS r
MERGE (v:Variable {id: r.varId})
SET v.name = r.name, v.label = r.label, v.vtype = r.vtype, v.unit = r.unit,
    v.domain = r.domain, v.values = r.values, v.description = r.description;

LOAD CSV WITH HEADERS FROM 'file:///nodes_hyperedges.csv' AS r
MERGE (h:Hyperedge {id: r.edgeId})
SET h.recommendationId = r.recommendationId, h.guideline = r.guideline,
    h.section = r.section, h.cor = r.cor, h.loe = r.loe, h.kind = r.kind,
    h.risk = r.risk, h.origin = r.origin, h.priority = toInteger(r.priority),
    h.temporality = r.temporality, h.population = r.population,
    h.rationale = r.rationale, h.headVar = r.headVar, h.headValue = r.headValue,
    h.citation = r.citation, h.tailSize = toInteger(r.tailSize),
    h.inGiant = toBoolean(r.inGiant);

LOAD CSV WITH HEADERS FROM 'file:///nodes_recommendations.csv' AS r
MERGE (n:Recommendation {id: r.recId})
SET n.guideline = r.guideline, n.section = r.section, n.cor = r.cor,
    n.loe = r.loe, n.text = r.text;

LOAD CSV WITH HEADERS FROM 'file:///nodes_spans.csv' AS r
MERGE (s:Span {id: r.spanId})
SET s.text = r.text, s.sourceFile = r.sourceFile, s.line = toInteger(r.line),
    s.guideline = r.guideline;

LOAD CSV WITH HEADERS FROM 'file:///rel_head.csv' AS r
MATCH (h:Hyperedge {id: r[':START_ID']}), (v:Variable {id: r[':END_ID']})
MERGE (h)-[e:HEAD]->(v) SET e.value = r.value;

LOAD CSV WITH HEADERS FROM 'file:///rel_tail.csv' AS r
MATCH (h:Hyperedge {id: r[':START_ID']}), (v:Variable {id: r[':END_ID']})
// 同一超边对同一变量可能有两个阈值原子（如 eGFR>=15 与 eGFR<=30），
// 不能只用 MERGE (h)-[:TAIL]->(v)，否则第二条会被合并掉。
MERGE (h)-[e:TAIL {op: r.op, value: r.value, negated: r.negated, quote: r.quote}]->(v);

LOAD CSV WITH HEADERS FROM 'file:///rel_depends.csv' AS r
MATCH (a:Hyperedge {id: r[':START_ID']}), (b:Hyperedge {id: r[':END_ID']})
MERGE (a)-[e:DEPENDS_ON]->(b) SET e.via = r.via;

LOAD CSV WITH HEADERS FROM 'file:///rel_conflicts.csv' AS r
MATCH (a:Hyperedge {id: r[':START_ID']}), (b:Hyperedge {id: r[':END_ID']})
MERGE (a)-[e:CONFLICTS_WITH]->(b)
SET e.var = r.var, e.resolved = r.resolved,
    e.a_priority = toInteger(r.a_priority), e.b_priority = toInteger(r.b_priority);

LOAD CSV WITH HEADERS FROM 'file:///rel_from.csv' AS r
MATCH (h:Hyperedge {id: r[':START_ID']}), (n:Recommendation {id: r[':END_ID']})
MERGE (h)-[:FROM]->(n);

LOAD CSV WITH HEADERS FROM 'file:///rel_section.csv' AS r
MATCH (h:Hyperedge {id: r[':START_ID']}), (s:Section {id: r[':END_ID']})
MERGE (h)-[:IN_SECTION]->(s);

LOAD CSV WITH HEADERS FROM 'file:///rel_section_guideline.csv' AS r
MATCH (s:Section {id: r[':START_ID']}), (g:Guideline {id: r[':END_ID']})
MERGE (s)-[:PART_OF]->(g);

LOAD CSV WITH HEADERS FROM 'file:///rel_evidence.csv' AS r
MATCH (h:Hyperedge {id: r[':START_ID']}), (s:Span {id: r[':END_ID']})
// 证据关系也带 var/quote，保留同一 span 支撑多个槽位的情况。
MERGE (h)-[e:EVIDENCED_BY {var: r.var, quote: r.quote}]->(s);
