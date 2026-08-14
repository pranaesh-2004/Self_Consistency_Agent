# Podcast & Research Paper Agent — Repomix Codebase & Execution Overview

This document provides a single-file summary of the **Podcast & Research Paper Agent** codebase, including step-by-step execution workflows, terminal outputs, API payload examples, and instructions for bundling with [Repomix](https://github.com/yamadashy/repomix).

---

## 1. Quick Start & Execution Commands

### 1.1 One-Click Launcher (Windows)
Run `start_all.bat` from the root directory:
```cmd
start_all.bat
```
This automatically frees stale ports (`8000`, `5173`, `8502`), launches all services in separate titled windows, and opens the URLs in your default browser.

### 1.2 Running Services Individually

| Component | Command | Local URL |
|-----------|---------|-----------|
| **FastAPI Backend** | `python run.py` | `http://localhost:8000` |
| **API Docs (Swagger)** | — | `http://localhost:8000/docs` |
| **React Frontend** | `cd Frontend && npm run dev` | `http://localhost:5173` |
| **Streamlit Reasoning Monitor** | `myenv\Scripts\streamlit run streamlit_app.py --server.port 8502 --server.headless true` | `http://localhost:8502` |

---

## 2. Generating a Codebase Bundle using Repomix

To package this entire repository into a single AI-ready context file using Repomix:

```bash
# Install Repomix globally (or run via npx)
npx repomix --style markdown --ignore "myenv/**,node_modules/**,Frontend/node_modules/**,.git/**,podcast_qdrant_db/**"
```

This generates `repomix-output.md` in the root directory containing the complete code structure.

---

## 3. Sample Execution & Terminal Outputs

### 3.1 Terminal Output: Self-Consistency Reasoning Pipeline ($N=3$)

When a user submits a query like *"What advice does Emily Kramer give on GTM strategy?"* with `use_self_consistency: true`, the following event trace is printed to `stdout` and logged live to the Streamlit monitor (`streamlit_app.py`):

```text
======================================================================
=== [STEP 1: USER INPUT RECEIVED] ===
   Input Query: 'What advice does Emily Kramer give on GTM strategy?'
======================================================================

=== [STEP 2: ALL AVAILABLE TOOLS IN Agent/tools.py] ===
   1. rag_search - Search the transcript knowledge base for passages relevant to a query...
   2. list_episodes - Browse or search indexed episodes...
   3. compare_guests - Compare insights or advice between two guests...
   4. web_search - Look up external information outside transcript archive...
   5. generate_qa_prep - Generate a structured Podcast & Interview Prep Guide...
   6. search_past_conversations - Search user's past chat history...

=== [STEP 3: SELECTED TOOL FOR THIS PARTICULAR QUERY INPUT] ===
   Selected Tool Name: 'rag_search'
   Tool Function Args: {"query":"What advice does Emily Kramer give on GTM strategy?"}
   Status: EXECUTION COMPLETED (Retrieved 4 grounding chunks)

=== [STEP 4: SELF-CONSISTENCY ENGINE (SAMPLING N=3 CANDIDATE PATHS)] ===
Sampled 3 independent candidate paths (temp=0.7).

=== [STEP 5: PARSED ANSWERS FROM REASONING CHAINS] ===
   Path 1 parsed answer: 'GTM Positioning & Fuel vs Engine Framework'
   Path 2 parsed answer: 'GTM Positioning & Fuel vs Engine Framework'
   Path 3 parsed answer: 'Focus on Positioning and Messaging before scaling'
   Majority Winner: 'GTM Positioning & Fuel vs Engine Framework' with 2/3 votes (Path 1)

=== [STEP 6: AGGREGATION & CLAIM AGREEMENT SCORING] ===
  |- Path 1 generated candidate answer. Extracted 5 factual assertions:
       1. emily kramer advises establishing positioning first
       2. marketing is fuel and product is the engine
       3. avoid launching paid ads before messaging clarity
       4. define target buyer personas early
       5. track lead velocity alongside pipeline conversion
  |- Path 2 generated candidate answer. Extracted 4 factual assertions:
       1. emily kramer highlights fuel vs engine concept
       2. positioning must precede paid growth tactics
       3. clear messaging drives conversion efficiency
       4. start with organic founder-led positioning
  |- Path 3 generated candidate answer. Extracted 4 factual assertions:
       1. focus on positioning and messaging before scaling
       2. founder-led sales is key for initial GTM
       3. content marketing builds early authority
       4. measure customer acquisition cost metrics

   Pairwise Claim Agreement Score: 0.72
   Majority Vote Agreement Score:  0.67
   Combined Consensus Score (S):   0.70

   Confidence Level:    MODERATE (0.35 <= S < 0.75)
   Action: Executing targeted secondary verification pass via 'fact_verifier'...
   Verified 4 claims. Merged verified output returned.

=== [STEP 7: FINAL AGGREGATED & SELECTED ANSWER] ===
Emily Kramer emphasizes that GTM strategy must begin with clear positioning and messaging before attempting to scale paid acquisition channels...
======================================================================
```

---

### 3.2 Sample REST API Request & Response

#### Request: `POST /sessions/{session_id}/chat`
```json
{
  "message": "What advice does Emily Kramer give on GTM strategy?",
  "use_self_consistency": true,
  "n_paths": 3,
  "temperature": 0.7
}
```

#### Response (FastAPI 200 OK):
```json
{
  "session_id": "65cb1a2f9d8e7c0012a4b89e",
  "user_message": "What advice does Emily Kramer give on GTM strategy?",
  "assistant_response": "Emily Kramer emphasizes that a successful GTM strategy starts with clear positioning and messaging before accelerating growth. She uses the 'Fuel vs. Engine' framework: product is the engine, and marketing is the fuel—adding fuel to a broken engine wastes budget.\n\nKey recommendations include:\n1. Lock down founder-led positioning before hiring growth marketers.\n2. Align sales and marketing on precise ICP (Ideal Customer Profile) definitions.\n3. Measure lead velocity alongside bottom-funnel conversion.",
  "self_consistency_stats": {
    "confidence_level": "moderate",
    "agreement_score": 0.70,
    "winning_answer": "GTM Positioning & Fuel vs Engine Framework",
    "win_votes": 2,
    "total_paths": 3
  }
}
```

---

## 4. Key Architecture & File Reference

```
d:\Podcast-Conversational-Agent\
├── Agent\
│   ├── core.py               # Main agent tool-routing loop & handle_turn()
│   ├── self_consistency.py   # Multi-path sampling, LLM answer parsing, majority vote & Jaccard consensus
│   ├── reasoning_log.py      # Shared JSON event-bus for real-time trace logging
│   ├── tools.py              # rag_search, list_episodes, compare_guests, web_search, fact_verifier
│   ├── guardrails.py         # Prompt injection & system leakage filters
│   ├── security.py           # PII redaction & untrusted content XML wrapping
│   └── memory.py             # MongoDB session & message history storage
├── Backend\
│   ├── main.py               # FastAPI routes & CORS setup
│   └── auth.py               # JWT authentication & password hashing
├── Frontend\                 # React 19 + Vite chat interface
├── streamlit_app.py          # Read-only live monitor dashboard & accuracy vs cost plot
└── start_all.bat             # Batch launcher for all 3 microservices
```
