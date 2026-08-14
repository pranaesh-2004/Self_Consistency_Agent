# Podcast & Research Paper Agent — Use Case Description, Procedure & Workflow Specification

This document provides a comprehensive operational breakdown of the **Podcast & Research Paper Agent**, detailing its core use cases, end-to-end procedural execution steps, and visual workflow diagrams (Mermaid.js).

---

## 1. Use Case Descriptions

### Use Case 1: Grounded Fact Retrieval & Q&A
- **Primary Actor**: End User (via React UI or REST API)
- **Goal**: Retrieve factual insights, recommendations, and quotes from indexed podcast transcripts and research papers without hallucinations.
- **Description**: The user asks a question about podcast episodes or research topics (e.g., *"What GTM advice does Emily Kramer give?"*). The agent retrieves relevant grounding chunks from Qdrant vector storage using Reciprocal Rank Fusion (RRF), formats timestamped citations, and synthesizes a grounded answer.
- **Preconditions**: Qdrant vector database is populated with two-layer embeddings (`episodes` and `chunks`).
- **Postconditions**: User receives an accurate, cited answer with timestamp references (`HH:MM:SS`).

---

### Use Case 2: Self-Consistency Majority-Vote Verification
- **Primary Actor**: End User / Research Analyst
- **Goal**: Eliminate single-path reasoning errors and ensure high-confidence outputs on complex queries.
- **Description**: When `use_self_consistency=True` is enabled, the agent samples $N=3$ candidate reasoning chains at temperature $T=0.7$. It uses a dedicated LLM prompt (`_extract_concise_answer`) to parse the target concise answer out of each chain, performs majority voting (`collections.Counter`), calculates a pairwise Jaccard claim consensus score $S$, and routes the response through High, Moderate, or Low confidence workflows.
- **Preconditions**: User toggles Self-Consistency in the UI or passes `use_self_consistency: true` in the API payload.
- **Postconditions**: User receives a majority-verified answer backed by a consensus score $S$ and vote distribution stats.

---

### Use Case 3: "Ship 30 for 30" Essay Generation
- **Primary Actor**: Content Creator / Newsletter Writer
- **Goal**: Generate a ~1,250-word structured, highly skimmable essay on a topic discussed in the knowledge base.
- **Description**: The user requests an essay or blog post (e.g., *"Write a Ship 30 essay on product positioning"*). The agent selects the `write_ship30_essay` tool, retrieves relevant passages, and loads the `ship30_writer` skill template to produce an essay with strong hooks, bold key takeaways, bulleted lists, and actionable closing summaries.
- **Preconditions**: User prompt contains keywords like `"essay"`, `"blog post"`, or `"Ship 30"`.
- **Postconditions**: A formatted 1,000–1,500 word essay is returned to the user.

---

### Use Case 4: Podcast & Interview Preparation Guide Generation
- **Primary Actor**: Podcast Host / Interviewer
- **Goal**: Generate a structured executive summary, core discussion themes, and deep-dive interview questions for a guest or topic.
- **Description**: The user requests interview prep for a guest (e.g., *"Generate interview prep for Lenny Rachitsky"*). The agent invokes `generate_qa_prep`, queries guest history, and applies the `qa_prep_writer` skill to build a 4-section preparation guide.
- **Preconditions**: User prompt includes `"interview prep"`, `"Q&A prep"`, or `"podcast guide"`.
- **Postconditions**: A structured interview prep guide is generated and delivered.

---

### Use Case 5: Cross-Guest Comparative Analysis
- **Primary Actor**: Researcher / Analyst
- **Goal**: Compare viewpoints, frameworks, or advice between two different guests.
- **Description**: The user asks to compare two guests (e.g., *"Compare Emily Kramer and Carilu Dietrich on growth metrics"*). The agent calls `compare_guests`, retrieves grounding chunks for both individuals, and generates a side-by-side comparative matrix.
- **Preconditions**: Query mentions two indexed guest names.
- **Postconditions**: Structured comparative breakdown delivered.

---

### Use Case 6: Real-Time Read-Only Execution Monitoring
- **Primary Actor**: System Administrator / Observer
- **Goal**: Visually trace agent tool selection, path sampling, majority voting, and consensus scores in real-time.
- **Description**: As the agent executes queries from the React UI, it emits structured JSON events to `reasoning_state.json`. The Streamlit dashboard (`streamlit_app.py` at `http://localhost:8502`) automatically polls the file every 3 seconds, rendering an interactive execution timeline and a live Accuracy vs. Cost curve.
- **Preconditions**: Streamlit dashboard is running on port 8502.
- **Postconditions**: Live visual trace of all internal reasoning steps displayed without user intervention.

---

## 2. End-to-End Operational Procedures

### Procedure 1: System Startup & Initialization
```cmd
1. Open terminal in project root d:\Podcast-Conversational-Agent
2. Run start_all.bat
3. Pre-flight check automatically kills stale processes on ports 8000, 5173, 8502.
4. FastAPI starts on http://localhost:8000
5. React Frontend starts on http://localhost:5173
6. Streamlit Monitor starts on http://localhost:8502
7. Browser automatically opens all 3 service URLs.
```

### Procedure 2: Standard Query Execution Flow
```text
1. User types query in React UI and clicks Send.
2. React frontend sends HTTP POST to /sessions/{session_id}/chat.
3. FastAPI validates JWT token & user ownership via memory.get_owned_session().
4. Agent core applies Rate Limiter (max 20 req/min) & Input Guardrails (jailbreak check).
5. PII scrubbing masks sensitive user patterns.
6. Core loop evaluates query & selects appropriate tool (e.g. rag_search).
7. Tool executes vector retrieval against Qdrant DB.
8. Retrieved chunks wrapped in <UNTRUSTED_DATA_DATA_ONLY> XML tags to prevent injection.
9. Agent synthesizes final answer & runs Output Guardrails (citation groundedness check).
10. Final answer saved to MongoDB session history & returned to user.
```

### Procedure 3: Self-Consistency Majority-Vote Flow
```text
1. User enables Self-Consistency toggle in UI (passes use_self_consistency: true).
2. Agent core delegates turn to evaluate_self_consistency() in Agent/self_consistency.py.
3. Grounding chunks retrieved via rag_search().
4. Agent loops N=3 times, sampling independent candidate reasoning paths at temp=0.7.
5. _extract_concise_answer() passes each reasoning chain to LLM to parse target answer out of chain.
6. collections.Counter counts occurrences of normalized concise answers.
7. Winning answer identified with vote count V.
8. _extract_claims() extracts factual assertions per path; pairwise Jaccard similarity computed.
9. Combined Consensus Score S = 0.5 * (Pairwise Jaccard) + 0.5 * (V / N) calculated.
10. Confidence Routing:
    - S >= 0.75: Return winning majority path answer directly.
    - 0.35 <= S < 0.75: Run fact_verifier() NLI pass against chunks, drop unverified claims, return with note.
    - S < 0.35: Append Low Confidence Warning signal tag.
11. Emits final event to reasoning_state.json for Streamlit monitor auto-refresh.
```

---

## 3. System Workflow Diagrams

### 3.1 Overall System Architecture Workflow

```mermaid
graph TD
    User([End User]) <-->|Interacts with Chat UI| ReactUI["React 19 Frontend<br>(Port 5173)"]
    ReactUI <-->|REST API / Bearer Token| FastAPI["FastAPI Backend<br>(Port 8000)"]
    
    subgraph "Agent Core Engine (Agent/)"
        FastAPI --> RateLimit["Security:<br>Rate Limiter"]
        RateLimit --> InputGuard["Guardrails:<br>Input Sanitizer & Jailbreak Check"]
        InputGuard --> PIIFilter["Security:<br>PII Scrubbing"]
        PIIFilter --> RouteCheck{"Self-Consistency<br>Enabled?"}
        
        RouteCheck -- No --> StandardLoop["Standard Tool Loop<br>(MAX_LOOPS=5)"]
        RouteCheck -- Yes --> SCEngine["Self-Consistency Engine<br>(Agent/self_consistency.py)"]
    end

    subgraph "Knowledge Base & Storage"
        StandardLoop <-->|RRF Vector Search| Qdrant[("Qdrant Vector DB<br>(episodes & chunks)")]
        SCEngine <-->|RRF Vector Search| Qdrant
        StandardLoop <-->|Session History| Mongo[("MongoDB Store<br>(sessions & users)")]
    end

    subgraph "Real-Time Event Monitoring"
        StandardLoop -->|Emit JSON Events| EventBus["Reasoning Event Bus<br>(reasoning_state.json)"]
        SCEngine -->|Emit JSON Events| EventBus
        EventBus <-->|Polls every 3s| Streamlit["Streamlit Live Monitor<br>(Port 8502)"]
    end
```

---

### 3.2 Self-Consistency Majority-Vote Execution Workflow

```mermaid
flowchart TD
    Start([User Query + Grounding Chunks]) --> SamplePaths["Sample N=3 Independent Reasoning Paths<br>(Groq LLM, Temperature=0.7)"]
    
    SamplePaths --> ExtractAnswers["LLM Answer Extraction<br>(_extract_concise_answer)<br>Parses concise target answer out of each chain"]
    
    ExtractAnswers --> MajorityVote["Majority-Vote Aggregation<br>(collections.Counter)<br>Finds winning concise answer & vote count V"]
    
    ExtractAnswers --> ClaimExtract["Factual Claim Extraction<br>(_extract_claims per path)"]
    
    ClaimExtract --> PairwiseJaccard["Compute Pairwise Jaccard Claim Similarity"]
    
    MajorityVote --> CombineScore["Calculate Combined Consensus Score S:<br>S = 0.5 * Jaccard + 0.5 * (V / N)"]
    PairwiseJaccard --> CombineScore
    
    CombineScore --> CheckScore{"Consensus Score S"}
    
    CheckScore -- "S >= 0.75 (High)" --> HighConf["HIGH CONFIDENCE<br>Return winning majority path answer directly"]
    
    CheckScore -- "0.35 <= S < 0.75 (Moderate)" --> ModConf["MODERATE CONFIDENCE<br>Execute secondary NLI pass via fact_verifier()<br>Omit unverified claims & append note"]
    
    CheckScore -- "S < 0.35 (Low)" --> LowConf["LOW CONFIDENCE<br>Append Low Confidence Warning Signal tag"]
    
    HighConf --> EventEmit["Emit Structured Events to reasoning_state.json"]
    ModConf --> EventEmit
    LowConf --> EventEmit
    
    EventEmit --> FinalOutput([Return Response to User & Streamlit Monitor])
```

---

### 3.3 Tool Execution & Prompt Injection Defense Workflow

```mermaid
sequenceDiagram
    autonumber
    participant User as User / Frontend
    participant Core as Agent Core Loop
    participant Guard as Guardrails & Security
    participant Tool as Tool Execution (tools.py)
    participant Qdrant as Qdrant Vector Storage
    participant LLM as Groq LLM API

    User->>Core: Send User Message
    Core->>Guard: check_input(user_message)
    Guard-->>Core: Input Approved
    Core->>LLM: Prompt + Tool Schemas
    LLM-->>Core: Tool Call Request (e.g. rag_search)
    Core->>Tool: Execute rag_search(query)
    Tool->>Qdrant: Hybrid RRF Vector Search (episodes + chunks)
    Qdrant-->>Tool: Raw Transcript Chunks
    Tool-->>Core: Raw Chunks Data
    Core->>Guard: wrap_tool_result(raw_chunks)
    Note over Guard: Wraps chunks in <UNTRUSTED_DATA_DATA_ONLY> XML tags
    Guard-->>Core: XML Wrapped Tool Result
    Core->>LLM: Append Tool Result & Request Final Synthesis
    LLM-->>Core: Draft Assistant Response
    Core->>Guard: check_output(draft_response)
    Note over Guard: Verifies citation groundedness & blocks system prompt leakage
    Guard-->>Core: Final Approved Response
    Core-->>User: Deliver Response
```
