# Self-Consistency Mechanism Guide

This guide explains in detail how the **Self-Consistency Engine** is designed, coded, and integrated within the **Podcast Conversational Agent** project to reduce hallucinations and variance in RAG-based answers.

---

## 1. Concept: What is Self-Consistency?

Standard RAG (Retrieval-Augmented Generation) queries the LLM once. However, due to temperature settings or retrieval variance, the LLM might occasionally hallucinate, introduce minor errors, or select different details across multiple generations.

**Self-Consistency** addresses this by:
1. **Sampling** multiple independent reasoning paths ($N$ candidate answers) at a higher temperature.
2. **Analyzing** consistency by extracting discrete factual claims from each candidate.
3. **Scoring** similarity between candidates to measure consensus.
4. **Routing** the final output based on the consensus/agreement score (High, Moderate, or Low confidence).

---

## 2. Overall Workflow

The following diagram illustrates how the self-consistency pipeline processes a user query:

```mermaid
graph TD
    A[User Input Query] --> B[Execute rag_search]
    B --> C[Retrieve grounding transcript context]
    C --> D[Sample N=3 Candidate Answers at temp=0.7]
    D --> E[Extract factual claims from each candidate]
    E --> F[Calculate pairwise similarity between claim sets]
    F --> G[Compute overall Agreement Score S]
    G --> H{Agreement Score S Routing}
    
    H -- "S >= 0.75 (High)" --> I[Return High-Confidence unified answer]
    H -- "0.35 <= S < 0.75 (Moderate)" --> J[Run secondary verification via 'fact_verifier']
    J --> K[Omit unverified claims & return answer with verification note]
    H -- "S < 0.35 (Low)" --> L[Return answer with Low-Confidence warning tag]
```

---

## 3. Code Implementation Details

The implementation is located in [`Agent/self_consistency.py`](file:///d:/Podcast-Conversational-Agent/Agent/self_consistency.py).

### A. Candidate Generation
The engine generates $N$ candidate answers by prompting the LLM with the grounding context multiple times:
```python
for _ in range(max(n, 1)):
    resp = llm_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages_base,
        temperature=temperature,
    )
    text = resp.choices[0].message.content or ""
    if text:
        candidates.append(text)
```

### B. Claim Extraction ([self_consistency.py:L8-40](file:///d:/Podcast-Conversational-Agent/Agent/self_consistency.py#L8-40))
For each candidate answer, we extract discrete assertions using an LLM JSON-formatting prompt:
```python
prompt = (
    f"Extract key factual assertions, entities, numbers, quotes, and claims from the text below.\n"
    f"Return ONLY a JSON array of strings, e.g. [\"claim 1\", \"claim 2\"].\n\n"
    f"Text:\n{text[:2000]}"
)
```

### C. Pairwise Agreement Score ([self_consistency.py:L55-78](file:///d:/Podcast-Conversational-Agent/Agent/self_consistency.py#L55-78))
To compare two sets of claims, we compute a customized similarity score based on key term overlap:
```python
# 1. Extract alphanumeric tokens longer than 2 characters (excluding stopwords)
words_a = {w for w in re.findall(r'\b\w+\b', " ".join(claims_a).lower()) if len(w) > 2 and w not in COMMON_STOPWORDS}
words_b = {w for w in re.findall(r'\b\w+\b', " ".join(claims_b).lower()) if len(w) > 2 and w not in COMMON_STOPWORDS}

# 2. Calculate overlap ratio and Jaccard ratio
intersection = words_a.intersection(words_b)
union = words_a.union(words_b)

overlap_ratio = len(intersection) / max(min(len(words_a), len(words_b)), 1)
jaccard_ratio = len(intersection) / max(len(union), 1)

# 3. Combine both ratios (60% overlap ratio, 40% Jaccard ratio)
score = round(0.6 * overlap_ratio + 0.4 * jaccard_ratio, 2)
```

### D. Confidence Routing ([self_consistency.py:L197-220](file:///d:/Podcast-Conversational-Agent/Agent/self_consistency.py#L197-220))
The average agreement score $S$ dictates the final output format:

| Agreement Score Range | Confidence Level | System Action |
| :--- | :--- | :--- |
| **$S \ge 0.75$** | **HIGH** | Returns the answer directly. |
| **$0.35 \le S < 0.75$** | **MODERATE** | Runs [`fact_verifier`](file:///d:/Podcast-Conversational-Agent/Agent/tools.py) on unique claims against the source context. Removes unverified assertions and appends a list of dropped claims as a footnote. |
| **$S < 0.35$** | **LOW** | Returns the answer with a prominent warning flag: `⚠️ [Low Confidence Signal: High variance across retrieval paths...]` |

---

## 4. How Self-Consistency is Integrated

### A. Core Agent Layer
The self-consistency pipeline is invoked inside [`Agent/core.py`](file:///d:/Podcast-Conversational-Agent/Agent/core.py#L74-L83) when `use_self_consistency=True` is passed to `handle_turn()`:

```python
if use_self_consistency:
    eval_res = evaluate_self_consistency(
        query=user_message,
        session_history=history,
        retrieve_fn=rag_search,
        llm_client=client,
    )
    final_text = check_output(eval_res["final_response"], None)
    memory.append_message(session_id, "assistant", final_text)
    return final_text
```

### B. Backend API Route
The FastAPI backend exposes the flag in the `/sessions/{session_id}/chat` endpoint inside [`Backend/main.py`](file:///d:/Podcast-Conversational-Agent/Backend/main.py#L82-L97):

```python
@app.post("/sessions/{session_id}/chat", response_model=ChatResponse)
def chat(session_id: str, payload: ChatRequest, user: dict = Depends(get_current_user)):
    try:
        reply = core.handle_turn(
            session_id, user["username"], payload.message,
            use_self_consistency=payload.use_self_consistency or False
        )
    ...
```

### C. Frontend Interface
In the React frontend, when a user toggles the **Self Consistency** checkbox, the chat component sends the request with `use_self_consistency: true` in the JSON request body:

```javascript
// From Frontend/src/api.js
export const sendChat = (sessionId, message, useSelfConsistency = false) =>
  request(`/sessions/${sessionId}/chat`, {
    method: 'POST',
    body: { message, use_self_consistency: useSelfConsistency },
  })
```
