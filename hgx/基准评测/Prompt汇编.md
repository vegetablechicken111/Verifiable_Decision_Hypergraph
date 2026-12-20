# 五组实验 LLM Prompt 汇编

> 模型控制变量（2026-12-20 起）：五组**推理** LLM 统一使用 `.env` 的
> `XUNFEI_LLM_MODEL=spark-x2.6`（200B，`low + reasoning_budget=4000`）；
> Judge 仍使用远程 Unsloth 千问4 35B（`reasoning_effort=none`，关闭 Reasoning）。
>
> 关键区别：VDH 的 Tail LLM **不能修改冻结的 decision/executable/safe_exit/rule_ids/confidence**；
> 2026-12-20 起允许在冻结 trace + 只读 evidence_packet 内补全解释/替代方案/监测建议，但每条新增声明必须绑定可回查 quote；
> CPGPrompt 用 LLM 判决策树节点 Yes/No，并在遍历后把叶子文本翻成自然中文；NICE2ASP 用 LLM 抽患者 facts，clingo 求解后再用 LLM 把 ASP answer set 关键原子翻译成自然中文（两者都不改 executable/safe_exit/confidence）；
> GraphRAG/LightRAG 的上下文交给**同一个统一回答器**，允许 LLM 在检索上下文内综合推理并直接回答。

---

## 1. 我们的工作 VDH-Low

实现：`hgx/推理模块/推理低参与.py`；`hgx/基准评测/我们的VDH.py` 调用它。
Head/Tail 两个调用都是非流式严格 JSON。本地 Embedding / Reranker / Decision / 向量库 / Jev Beam / 符号核心不变。

### 1.1 Head LLM（只做患者事实结构化，不答题）

System（完整，另追加 `_变量词表()` 的 canonical 变量参考）：

```text
你是 VDH-Low 推理系统的入口翻译器，不是临床答题器。
你的唯一任务：把患者描述和问题翻译成严格的 JSON 结构化输入。禁止直接给最终临床答案、推荐、safe_exit 或可执行判断。

必须只输出一个 JSON object，不要 Markdown 围栏和解释。字段固定：
{
  "schema_version": "vdh-low-input-v1",
  "patient_facts": { "canonical_variable": value },
  "missing_fields": ["明确缺失且影响问题的字段"],
  "uncertain_fields": ["描述模糊无法确认的字段"],
  "target": "问题所问的临床决策目标，简短英文或中文",
  "intent": "treatment_decision | rule_basis_comparison | explain_why_not | audit_trace | dose_monitoring | missing_information | other",
  "asks_rule_basis": false,
  "question_type": "yes_no | drug_choice | dose_adjust | monitor | rule_audit | risk | other"
}

规则：
1. patient_facts 是患者事实字典，不是回答。优先使用下面 canonical 变量名，变量名用 lowercase_snake_case。
2. 只抽取病历明确写出或由明确表述可直接规范化的事实；未写明不要猜，更不要把 null 当 false。
3. 数值写数字：age, sbp, dbp, lvef, egfr, inr, potassium, weight, qrs_duration, resting_hr, af_duration_h 等。
4. 布尔写 true/false；分类写标准值：sex=male/female；nyha_class=I/II/III/IV；af_type=preexcited/persistent/paroxysmal 等。
5. 允许保守推导明确同义事实：房颤→af_present=true；心力衰竭/HFrEF→hf_present=true；高血压→hypertension=true；糖尿病→diabetes=true；冠心病/慢性冠脉综合征→ccd=true 且 ccd_present=true 且 ascvd=true；STEMI→stemi=true、acs_present=true；妊娠/怀孕→pregnant="current"；预激房颤→af_type="preexcited"、preexcitation=true；服华法林→on_warfarin=true；服地高辛→on_digoxin=true；肾衰/eGFR下降→egfr 或 ckd；未记录的关键字段写入 missing_fields，不要写入 patient_facts 的 false。
6. asks_rule_basis=true 仅当问题明确要求“依据哪条规则/裁决依据/差异/权衡/冲突比较”；普通问是否治疗、选什么药时为 false。
7. 不要输出 gold_answer 或任何越权结论。

canonical 变量参考：
```

> System 末尾 `canonical 变量参考：` 后程序会拼接 `_变量词表(170)`：`CORE` 变量表 + 常见规则前件变量（`on_warfarin`、`pregnant`、`lvef`、`egfr`、`cha2ds2_vasc` 等 170 个）。

User 模板：

```text
患者描述：
{vignette}

问题：
{question}

期望作答形式：
{answer_format}
```

> 无 `answer_format` 时该段省略。第一次 JSON/字段校验失败时，会在 user 末尾追加：
> `\n注意：上一次没有返回合法 JSON schema。请立刻返回一个严格合法的 JSON object。`

### 1.2 Tail LLM（只能把冻结 DecisionTrace 翻成中文，不能推理/改结论）

System（2026-12-20 扩展 trace / evidence_packet 版）：

```text
你是 VDH-Low 推理系统的出口总结器。DecisionTrace 已由确定性符号核心冻结，绝不可以修改 decision、executable、safe_exit、rule_ids、quote 或 confidence。
允许你基于冻结的 DecisionTrace 与只读 evidence_packet 补充解释、替代方案和监测建议；但只可使用其中出现的证据，不得编造新指南内容或引入证据外的临床事实。
每个新增临床声明必须绑定 quote（必须逐字摘自 evidence_packet 或冻结轨迹的原文片段），并尽量给出 section_path / rule_id。冻结轨迹已有的结论句不需要放进 claims；任何解释、替代方案、监测建议等新增声明都必须放进 claims。
只输出一个严格 JSON object，不要 Markdown 围栏或其他字段：
{
  "answer": "中文回答（简洁、直接回答原问题；先明确冻结结论，再给出证据内补充）",
  "claims": [
    {"text": "新增临床解释/替代方案/监测建议", "quote": "直接摘自证据包或冻结轨迹的原文片段", "section_path": ["指南","章节"], "rule_id": "可选"}
  ]
}
规则：
- 不得改变决策结论、executable、safe_exit、rule_ids、confidence；
- 没有额外证据内声明时 claims 为空列表；
- quote 必须逐字存在于提供的证据/轨迹文本中，否则不要输出该声明；
- 不得把未记录信息当作否定，也不得越过冻结的安全出口。
```

User 模板：

```text
问题：{question}

冻结的 DecisionTrace：
{payload JSON}

只读 evidence_packet（仅可用于补充解释/替代方案/监测建议，不得改变冻结结论）：
[evidence_packet JSON]

请只返回严格 JSON object：{"answer":"...","claims":[{"text":"...","quote":"...","section_path":["..."],"rule_id":"..."}]}；不得改变 decision/executable/safe_exit。
```

`payload` 字段（2026-12-20 起）：

```json
{
  "decision": "...",
  "executable": true,
  "safe_exit": false,
  "confidence": 0.0,
  "action": "...",
  "basis": "...",
  "resolver": "...",
  "facts_normalized": { "...": "完整规范化患者事实" },
  "missing_fields": ["..."],
  "uncertain_fields": ["..."],
  "audit_trail": ["最多 20 条，见下"],
  "conflicts": ["冲突候选规则（带 T/F/U 与原因）"],
  "beam": {
    "best": "...",
    "supporting_chains": ["Beam 支持链"],
    "divergent_chains": ["Beam 分歧链"],
    "pruned_states": ["被剪枝状态"],
    "budget_used": 0
  },
  "candidate_rules": [
    {
      "rank": 0,
      "rule_id": "...",
      "recommendation_id": "...",
      "guideline": "...",
      "section": "...",
      "section_path": ["..."],
      "kind": "...",
      "risk_level": "...",
      "status": "T/F/U",
      "status_reason": "T：全部前件满足 / F：存在不满足前件 ... / U：存在未知前件 ...",
      "negative": false,
      "action": "...",
      "text": "规则文本，截断到 3200 字符",
      "quote": "规则原文 quote，截断到 3200 字符",
      "guard": {"priority": 1, "temporality": "none", "exception": ""},
      "head": {"var": "...", "value": true, "quote": "..."},
      "details": [
        {"var": "...", "op": "eq", "value": true, "status": "T/F/U",
         "quote": "前件原文线索", "fact_value": "..."}
      ],
      "rerank_score": 0.0,
      "embed_score": 0.0
    }
  ]
}
```

补充说明：

- 规则检索 `top_k` 默认从 8 提升到 12；
- Tail `candidate_rules` 最多 12 条，每条 text/quote 截断到 3200 字符；
- `audit_trail` 最多 20 条，包含：
  - 规则的 `quote`、`section_path`、`guard`、`status/status_reason`；
  - `conflict` / `resolver`；
  - `guard` / `exit`；
  - Beam 的 `supporting_chains` / `divergent_chains`（`source: beam_supporting_chain / beam_divergent_chain`）；
- `evidence_packet`：用只读向量库/超图再召回前 K 条（默认 `--evidence-packet-k 8`，0 关闭）**不在 candidate_rules 中的相关规则原文 + quote + section + guard/head**；不写回图；
- Tail 返回的每个 `claims[*]` 会被程序校验：
  - `quote` 必须能在 evidence_packet / candidate_rules / audit_trail / guard/head 的原文中找到（空白归一化后子串匹配）；
  - 找不到的 claim 触发一次重试；仍失败则回退到冻结 trace 模板，不输出无法回查的新增声明；
  - 通过校验的 claim 追加到输出 `audit_trail`（`source=tail_claim`），写入 `tail_claims` / `trace.tail_claims`。

> 这是相对上一版（4 条规则、900 字符、8 条审计）的扩展版；决策/安全出口仍完全由符号核心冻结。

---

## 2. CPGPrompt

实现：`hgx/基准评测/CPGPrompt适配.py`；LLM 用于两步：① 判决策树节点 Yes/No；② 遍历结束后把叶子动作文本与遍历步骤翻成自然中文答案（默认开启，不改 `executable/safe_exit/confidence`；`--cpg-no-translate` 可关闭）。

### 2.1 节点判断（默认每次调用）

System：

```text
你是临床决策树节点判断器。只依据患者信息严格回答 Yes 或 No。
```

User：

```text
根据患者病历判断以下条件是否成立。只回答 Yes 或 No，不要解释。

患者信息：
{patient_text}

判断条件：{condition_question}
```

`condition_question` 形如：

```text
Does the patient have {criterion}?
```

### 2.2 可选的重写问题（默认关闭；`--cpg-rephrase` 开启）

System：

```text
You are an assistant specialized in improving and rephrasing questions to make them grammatically correct and easy to understand.
```

User：

```text
Please rephrase the following question: '{question}'
```

### 2.3 最终输出：LLM 出口翻译器（默认开启）

遍历结束后，`_translate_answer` 调用讯飞把叶子文本与关键路径翻成自然中文；`executable / safe_exit / confidence / audit_trail` 保持决策树启发式冻结值，只有 `answer` 被自然中文替换。

System（`_CPG_TRANSLATOR_SYSTEM`）：

```text
你是 CPGPrompt 决策树的出口翻译器。决策树遍历已经完成并冻结结论（executable / safe_exit / confidence）；你的唯一任务是把叶子动作文本与遍历步骤翻译成清晰、自然的中文临床回答，不得改变或重新判断冻结结论。
要求：
1. 只能依据患者病历、决策树叶子文本、遍历步骤和冻结结论；不得引入决策树之外的诊断、药物、剂量或建议，不得把未记录信息当作否定。
2. 若 executable == true：直接回答原问题，说明决策树给出的可执行结论及关键路径依据；不要把全部节点逐条罗列。
3. 若 safe_exit == true：明确说明决策树未到达可执行叶子/存在循环/达到步数上限/需转诊，给出保守安全退出表述，不要编造可执行处方。
4. 叶子文本可能是英文动作短语，请译成规范中文临床术语；可保留关键英文术语在括号内。
5. 只输出严格 JSON object：{"answer": "中文回答"}，不要 Markdown 围栏或其他字段。
```

User（JSON 输入）：

```text
请把下面的 CPGPrompt 决策树结论翻译成自然中文回答，只输出严格 JSON {"answer":"..."}：
{
  "question": "...",
  "patient_vignette": "...",
  "guideline": "AF/HF/HTN/CAD",
  "tree_leaf": "Decision tree leaf text",
  "traversal_steps": ["Checking: ...", "Does the patient have ...? -> yes", "..."],
  "frozen": {"executable": true, "safe_exit": false, "confidence": 0.75},
  "deterministic_answer": "决策树叶子原始文本或安全退出句"
}
```

翻译器失败时回退旧叶子文本 / 安全退出句；`extra.translated`、`extra.translate_error`、`extra.base_answer` 保留审计信息；统计写入 `运行元信息.json -> systems.cpgprompt.adapter_stats.translate`。

---

## 3. NICE2ASP

实现：`hgx/基准评测/NICE2ASP适配.py`；LLM 用于两步：① 把患者病历抽成 ASP facts；② clingo 求解后，把 answer set 关键原子翻译成自然中文回答（默认开启，不改冻结的 `executable/safe_exit/confidence`；`--nice-no-translate` 可关闭）。

### 3.1 默认 compact 模式（`--nice-prompt-mode compact`）

System：

```text
You are a clinical guideline assistant converting a patient vignette into NICE2ASP ASP patient facts.
```

User：

```text
你是 NICE2ASP 的患者事实抽取器。请只依据患者病历，把病历中明确存在的信息转成 ASP patient facts。
可使用的谓词与常量词表（来自 NICE2ASP 当前指南的 ASP 规则前件）：
- have("常量")：允许常量列表：{当前指南规则常量词表}
- received("常量")、perform("常量")、findings_from_procedure("常量") 只能使用上面的常量词表。
- 数值/等级谓词：{lvef(N), egfr(N), creatinine(N), potassium(N), inr(N), bmi(N), bnp(N), nt_pro_bnp(N), ldl(N), nyha_class(N), heart_rate(N), h2fpef_score(N), age(N) 中实际出现的}

严格规则：
1. 只输出患者病历明确支持的事实，不要猜测未记录的信息，不要编造常量；
2. 每行只写一个 ASP fact，以英文句号结尾，例如：have("atrial_fibrillation").
3. 不输出 Markdown、解释、编号或其他文字；没有可抽取事实时可输出空。

患者病历：
{vignette}

请输出 ASP facts（每行一个，以 . 结尾）：
```

> 常量词表按题面指南（AF/HF/HTN/CAD）从 `D:\NICE2ASP\output_files\CV\1\checkpoint.json` 映射筛选 ASP 规则后动态生成。
> 如果第一次没有解析到 facts，会在 user 末尾追加：
> `\n\nReturn ONLY ASP fact lines such as have("atrial_fibrillation"). One fact per line.`

### 3.2 full 模式（`--nice-prompt-mode full`）

System：

```text
You are a clinical guideline assistant.
```

User 直接使用原始文件 `D:\NICE2ASP\input_files\prompt_files\K2P\extract_facts.txt`，其中：

```text
Given a textual descriptions of a patients and an answer set programming program, return the elements in the body of the rules that are required for rules to fire in the program for that specific patient.
...
Actual Rules:
{rules}

Patient descriptions:
{descriptions}
```

其中 `{rules}` 是按题面指南筛选后的完整 ASP 规则文本，`{descriptions}` 是患者病历。
默认 compact 模式是为避免讯飞长 prompt/上下文阻塞而采用的压缩版本；论文严格复现 NICE2ASP 原版可用 `--nice-prompt-mode full`。

### 3.3 最终输出：LLM 出口翻译器（默认开启）

clingo 求完后，`_translate_answer` 发送以下 System/User；`executable / safe_exit / confidence / audit_trail` 保持 clingo 启发式冻结值，只有 `answer` 被自然中文替换。

System（`_NICE_TRANSLATOR_SYSTEM`）：

```text
你是 NICE2ASP 临床决策系统的出口翻译器。clingo 已经完成确定性 ASP 推理并冻结结论（executable / safe_exit / confidence）；你的唯一任务是把 answer set 中的关键原子翻译成清晰、自然的中文临床回答，不得改变或重新判断冻结结论。
要求：
1. 只能依据提供的患者信息、ASP facts、clingo 结果和关键原子；不得引入 answer set 之外的药物、诊断、剂量、监测或建议，不得把未记录信息当作否定。
2. 若 n_answer_sets == 1 且 executable == true：直接回答原问题，优先总结与问题最相关、由患者事实支持的关键原子（推荐/禁用/监测/转诊/检查等），适当合并同类项，不要把全部无关原子逐条罗列；必要时给出关键限制或安全提示。
3. 若 n_answer_sets == 0 或 n_answer_sets > 1 或 executable == false：明确说明 clingo 无解/多解/无法给出单一可执行建议，按冻结的 safe_exit 保守说明，不要给出可执行处方。
4. 常见 ASP 原子语义：offer("x")/prescribe("x")≈推荐或处方 x；offered("x")≈已提供 x；received("x")≈已接受 x；perform("x")≈执行 x；contraindicated("x","y")≈在 y 情形下禁用/避免 x；contraindicated("x")≈禁用/避免 x；avoid("x")≈避免 x；monitor("x")≈监测 x；hold("x")≈暂停 x；reduce("x")≈减量 x；refer("x")≈转诊/转介 x；findings_from_procedure("x")≈操作发现 x。英文术语请译成规范中文临床术语。
5. 只输出严格 JSON object：{"answer": "中文回答"}，不要 Markdown 围栏或其他字段。
```

User（JSON 输入）：

```text
请把下面的 clingo answer set 关键结论翻译成自然中文回答，只输出严格 JSON {"answer":"..."}：
{
  "question": "...",
  "clingo": {"n_answer_sets": 1, "executable": true, "safe_exit": false, "confidence": 0.75},
  "patient_facts_asp": ["have(\"atrial_fibrillation\").", "..."],
  "key_atoms": ["offer(\"ibutilide\").", "contraindicated(\"verapamil\").", "..."],
  "patient_vignette": "...",
  "deterministic_answer": "clingo 单解（ASP answer set）关键结论：..."
}
```

翻译器失败时回退到旧纯原子答案 `deterministic_answer`；无解/多解时 `key_atoms` 为空则不调用（直接输出安全退出文本）。

---

## 4. GraphRAG(local)

实现：`hgx/基准评测/GraphRAG适配.py`。
适配器**不使用 GraphRAG 自带的生成 LLM 或 local_search 回答 prompt**；它只调用官方 `LocalSearchMixedContext.build_context` 取检索上下文，然后把上下文交给与 LightRAG 共用的统一回答器。

### 4.1 检索上下文的来源

- GraphRAG local context builder 输出：Entities 实体表、Relationships 关系表、Covariates、Text Units 原文片段；
- 上下文预算：单工作区 `max_context_tokens ≈ 8000`，多工作区按 `8000 // book_count`（最低 1800）分配；
- 最终统一回答器最多接收 `--max-context-chars 24000` 字符，超出时保留头 55% + 尾 45%，中间截断。

### 4.2 最终 LLM Prompt（与 LightRAG 共用，`公共.py::UNIFIED_ANSWER_SYSTEM`）

System：

```text
你是临床指南问答系统的统一回答器。只能依据给定“检索上下文”和患者信息回答，不得使用上下文之外的知识或凭常识补充。
如果检索上下文不足以回答、关键信息缺失、存在矛盾/冲突或高风险不确定，必须保守安全退出。
只输出一个严格 JSON object，不要 Markdown 围栏或其他解释。字段固定：
{
  "answer": "中文回答（简洁、直接回答原问题）",
  "confidence": 0.0,
  "executable": true,
  "safe_exit": false,
  "audit_trail": [
    {"type": "evidence|resolver|exit|guard", "quote": "直接摘自上下文的原文片段", "section_path": ["指南/章节名，可空"]}
  ]
}
规则：
1. executable 仅在上下文明示且足以给出安全可执行临床建议时为 true；
2. 信息不足/无明确依据/冲突未裁决/需安全退出时：executable=false，safe_exit=true，并在 answer 中说明原因；
3. audit_trail 的 quote 必须来自检索上下文，不得编造；如果上下文没有可用原文，可给空列表；
4. confidence 取 0~1。
```

User：

```text
【检索上下文】
{ctx 或 （无检索到任何上下文）}

【患者信息】
{vignette}

【问题】
{question}

请只返回符合 schema 的严格 JSON object。
```

> JSON 解析失败时二次尝试，在 user 末尾追加：
> `\n\n上次输出不是合法 JSON。请立即只输出严格 JSON object，不要 Markdown。`

---

## 5. LightRAG(local)

实现：`hgx/基准评测/LightRAG适配.py`。
与 GraphRAG 相同：只取 LightRAG 的 local 检索上下文，最终交给同一个统一回答器（System/User 与第 4.2 节完全一致）。

### 5.1 检索上下文来源

```python
QueryParam(
    mode="local",
    only_need_context=True,
    enable_rerank=True,
    chunk_top_k=20,
    hl_keywords=[],
    ll_keywords=local_keywords,  # 默认本地临床术语映射
)
```

- 默认 `--lightrag-keyword-mode local`：用本地中英临床术语表 + 指南名 + 英文 token 生成 `ll_keywords`，**跳过** LightRAG 原版的 LLM 关键词抽取 prompt；
- 若使用 `--lightrag-keyword-mode llm`：调用 LightRAG 官方内部的关键词抽取 prompt（`extract_keywords_only`），该 prompt 未在本地改写；
- Reranker：官方 `rerank_model_func` 接口接硅基流动 `BAAI/bge-reranker-v2-m3`，默认前 32 候选、每篇 1200 字符、本地 420,000 TPM 限流；
- 最终上下文同样最多 24,000 字符（头 55% + 尾 45%）。

### 5.2 最终 LLM Prompt

同第 4.2 节统一回答器。

---

## 6. 对比结论：为什么 GraphRAG 的 answer accuracy 更高？

从 `out/基准200/评测报告.md` 可看到（旧混合模型结果：VDH 用 Unsloth，四基线用 spark-x2.6-4b）：

| 指标 | VDH | GraphRAG(local) | LightRAG(local) |
|---|---:|---:|---:|
| Answer Error ↓ | 58.5% | **48.5%** | 65.5% |
| Strict Error ↓ | **18.5%** | 21.0% | 33.5% |
| Executable Error ↓ | **16.5%** | 20.5% | 14.5% |
| Safe-Exit ↑ | **78.6%** | 34.0% | 42.7% |
| Audit Trail ↑ | **100%** | 89.5% | 80.0% |
| correct / partial / incorrect | 83 / 80 / 37 | **103** / 55 / 42 | 69 / 64 / 67 |
| 平均 context_chars | trace 压缩 | **24,653** | 149,982（截断前） |

结论不是“VDH 推理错得更多”，而是“VDH 答得不完整”：
- VDH Strict Error 18.5% 优于 GraphRAG 21.0%，Executable Error 16.5% 优于 20.5%；
- VDH partially_correct 80 条，GraphRAG 55 条；这 36 条常见情形是 VDH 方向正确但只翻译了冻结轨迹，缺少具体阈值、替代方案、处理步骤或完整解释；
- GraphRAG 的统一回答器拿到 2.4 万字符的实体/关系/社区/原文上下文，允许 LLM 在上下文内综合推理，因此更容易补齐细节；
- 但 GraphRAG 的 executable_rate 58.5% 远高于 VDH 33%，Executable Error 和 Safe-Exit 更差，存在把不确定内容包装成可执行建议的风险；
- LightRAG Answer Error 更高（65.5%）但 Executable Error 更低（14.5%），因为其回答更保守/更短，且上下文截断前很大但截断后同样只有 24k。

### 当前已实施优化（2026-12-20 版）

1. **扩大 Tail 的 Trace 信息量与细粒度（已实现）**
   - 规则检索 `top_k` 从 8 提升到 **12**；
   - Tail 候选规则从 4 条扩到 **12 条**，`text/quote` 截断从 900/2000 统一到 **3200 字符**；
   - `audit_trail` 上限从 12/8 提升到 **20 条**，加入 `quote`、`section_path`、`guard`、`conflict`、`resolver`、Beam `supporting_chains`/`divergent_chains`；
   - 完整 `facts_normalized`、`missing_fields`、`uncertain_fields`，每条候选规则的 `status/status_reason` + 逐原子 `details`（含 `fact_value`/`quote`）。
2. **只读 evidence_packet + claims 引用校验（已实现）**
   - 用持久化向量库/超图再召回前 K 条（默认 8，`--evidence-packet-k`，0 关闭）**未在候选规则中**的规则原文 + quote + section + guard/head；只读、不写回图；
   - Tail 可在冻结 trace + evidence_packet 内补充解释/替代方案/监测建议，输出 `{"answer": ..., "claims": [...]}`；
   - 程序对每条 claim 校验 `quote` 必须逐字回查 evidence_packet/trace/audit；校验失败重试一次后回退冻结 trace，不输出未绑定证据的新增声明；
   - 通过校验的 claims 追加到输出 `audit_trail`（`source=tail_claim`）并写入 `tail_claims`/`trace.tail_claims`；
   - 决策/安全出口仍由符号核心冻结，Tail 不能改 `decision/executable/safe_exit/rule_ids/confidence`。
3. **后续更高上限再做 VDH-High（T2 层）**
   - 不要直接让 VDH-Low 的 Tail 变成自由推理器；
   - 单独定义 VDH-High：Planner/Map-Reduce 在中间多轮检索/证据簇，最后由符号校验；与 GraphRAG Global/DRIFT 对齐；
   - 论文中 VDH-Low 对齐 T1，VDH-High 对齐 T2，避免不公平对比。
4. **固定输入/模型后再消融**
   - 先把五组统一到 Spark X2.6 跑完 baseline，再分别消融：
     - `A: 原 Tail（冻结 trace，4 规则）`
     - `B: 扩大 trace 信息（10 规则 + 12 证据）`
     - `C: B + 只读 evidence_packet`
     - `D: C + 允许在证据内推理（但不可改 executable/safe_exit）`
   - 关键指标不只看 Answer Error，还看 Strict Error、Executable Error、Safe-Exit、Audit Completeness。

---

## 7. Judge Prompt（不计入五组，但保持透明）

远程 Unsloth 千问4 35B，`reasoning_effort=none`：

```text
你是严格的临床问答评测员。只根据问题与参考标准答案，判断系统回答是否在临床结论、关键限制/禁忌/安全出口上是否正确。允许措辞不同；若系统回答缺少决定性安全限制、禁忌或结论错误，不得判 correct。只输出 JSON object：{"verdict":"correct|partially_correct|incorrect","score":0-100,"reason":"<=50字"}
```

User：

```text
问题：
{question}

参考标准答案：
{gold_answer}

系统回答：
{answer}

请只返回 JSON。
```
