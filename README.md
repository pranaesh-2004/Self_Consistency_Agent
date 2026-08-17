# Podcast & Research Paper Agent

A conversational agent that answers questions about podcast episodes and research papers using
retrieval-augmented generation (RAG) over transcript data, with a Ship 30 for 30
essay-writing skill and a **Self-Consistency Majority-Vote Engine** built in. Features multi-user accounts, persistent chat
sessions, real-time reasoning visualization via a Streamlit monitor dashboard, and a ChatGPT-style React frontend.

## Tech Stack

- **LLM**: Groq API (OpenAI-SDK compatible)
- **Vector DB**: Qdrant Cloud / Local Qdrant
- **Embeddings**: `sentence-transformers` (`BAAI/bge-small-en-v1.5`)
- **Session/user store**: MongoDB
- **Backend**: FastAPI, JWT auth (`python-jose`), `bcrypt`
- **Frontend**: React 19, Vite, Tailwind CSS, React Router, `react-markdown`
- **Reasoning Monitor**: Streamlit (live read-only event tracing & accuracy vs cost analytics)

## Project Structure

```
project-root/
  Agent/            # RAG + agent logic (config, core loop, tools, guardrails, security, memory, self_consistency, reasoning_log, skills)
  Backend/          # FastAPI app (main, auth, users, schemas)
  Frontend/         # React + Vite chat UI
  streamlit_app.py  # Live read-only reasoning trace & accuracy-vs-cost monitor dashboard
  start_all.bat     # One-click launcher for Backend (:8000), React (:5173), and Streamlit (:8502)
  run.py            # Entrypoint -- launches Backend.main:app
  requirements.txt
  .env              # Not committed -- see Environment Variables below
```

---

## Part 1: Building the Knowledge Base (Colab)

The transcript embedding pipeline runs in Google Colab (for free GPU access),
producing a Qdrant vector database that later gets migrated to Qdrant Cloud.

### 1.1 Transcript format

Each episode lives in its own folder under `episodes/`:
```
episodes/
  episode-1/transcript.md
  episode-2/transcript.md
  ...
```
Each `transcript.md` has YAML frontmatter (title, guest, video_id, youtube_url,
description, keywords, etc.) followed by a `## Transcript` section where each
speaker turn is marked `Speaker Name (HH:MM:SS):`, with continuation lines
using just `(HH:MM:SS):`.

### 1.2 Two-layer indexing strategy

- **Layer 1 -- `episodes` collection**: one embedded document per episode,
  built from title + guest + description + keywords. Used for coarse,
  episode-level retrieval.
- **Layer 2 -- `chunks` collection**: transcript turns merged into overlapping
  ~180-word windows (respecting speaker-turn boundaries), each tagged with
  `video_id`, `start_ts`, `speakers`, and a timestamped YouTube link. Used for
  fine-grained passage retrieval.

Retrieval fuses both layers via Reciprocal Rank Fusion (RRF): one branch
searches chunks restricted to the top-matching episodes (precision), another
searches chunks globally with no filter (recall), and the two rankings are
merged.

### 1.3 Running the Colab pipeline

1. Upload/mount your `episodes/` folder into the Colab runtime (e.g. `/content/episodes`).
2. Install dependencies:
   ```python
   !pip install -q qdrant-client sentence-transformers pyyaml tiktoken
   ```
3. Run the notebook cells in order:
   - **Parse transcripts** -- walks `episodes/*/transcript.md`, extracts YAML
     frontmatter + speaker turns.
   - **Chunk turns** -- merges turns into overlapping ~180-word windows.
   - **Load embedding model** -- `BAAI/bge-small-en-v1.5` on GPU if available.
   - **Create local Qdrant collections** -- `episodes` and `chunks`, with
     explicit HNSW config (`m=16, ef_construct=128`).
   - **Embed & upsert** -- embeds both layers and writes them into
     `/content/podcast_qdrant_db` (local/embedded Qdrant mode). This step
     skips and reports any transcript missing required metadata (e.g.
     `video_id`) rather than failing the whole batch.
   - **Retrieval sanity check** -- runs a test query through the fused
     RRF retrieval to confirm results look right before migrating anywhere.

### 1.4 Migrating from Colab to Qdrant Cloud

1. Set up a free Qdrant Cloud cluster at [cloud.qdrant.io](https://cloud.qdrant.io) --
   note the cluster URL and API key.
2. From the same Colab session (or locally, pointing at the downloaded
   `podcast_qdrant_db` folder), run the migration script (`merg.py`):
   - Batches points in small groups (32 at a time) with retries, since
     pushing thousands of vectors in one request tends to time out.
   - Recreates both collections on the cloud cluster with matching vector
     size and HNSW config, then copies every point over.
3. Verify the migration:
   ```python
   from qdrant_client import QdrantClient
   cloud = QdrantClient(url="<QDRANT_URL>", api_key="<QDRANT_API_KEY>")
   print(cloud.get_collections())
   print(cloud.count("episodes"), cloud.count("chunks"))
   ```

**Important**: the embedding model used for querying at runtime
(`BAAI/bge-small-en-v1.5` in `Agent/tools.py`) must match whatever model
embedded the data in Colab -- mismatched models produce vectors in different
spaces and retrieval silently returns nonsense.

---

## Part 2: Self-Consistency & Majority-Vote Reasoning Engine

To eliminate hallucinated claims, single-path logic errors, and variance across RAG retrieval paths, the system incorporates a **Self-Consistency Engine** (`Agent/self_consistency.py`) with live event logging (`Agent/reasoning_log.py`).

### 2.1 How Self-Consistency Works

1. **Multi-Path Sampling ($N$ Paths)**:
   When `use_self_consistency=True` is enabled, the agent samples $N$ independent candidate reasoning chains (typically $N=3$) at a non-zero temperature ($T=0.7$) over the retrieved transcript chunks.
   
2. **LLM-Based Answer Extraction**:
   Instead of taking the naive last line of each chain, `_extract_concise_answer()` passes each reasoning chain to a dedicated LLM prompt to extract the precise target answer (e.g., entity, metric, or concise recommendation).

3. **Majority-Vote Aggregation**:
   The extracted concise answers are normalized and aggregated via majority voting (`collections.Counter`). The path producing the winning majority answer is selected as the baseline response.

4. **Pairwise Claim & Consensus Scoring**:
   - Discrete factual assertions are extracted from each candidate path.
   - Pairwise Jaccard term/entity similarity is calculated across all paths.
   - A combined **Consensus Score ($S$)** is computed:
     $$S = 0.5 \times (\text{Pairwise Claim Agreement}) + 0.5 \times (\text{Majority Vote Ratio})$$

5. **Confidence Routing**:
   - **High Confidence ($S \ge 0.75$)**: The winning majority path response is returned directly.
   - **Moderate Confidence ($0.35 \le S < 0.75$)**: Triggers an NLI secondary verification pass (`fact_verifier`). Drops unverified claims and appends a verification note.
   - **Low Confidence ($S < 0.35$)**: Returns the response with an explicit `⚠️ Low Confidence Signal` warning tag.

### 2.2 Live Reasoning Monitor (Streamlit Dashboard)

The Streamlit dashboard (`streamlit_app.py` at `http://localhost:8502`) is a **read-only live event monitor**. As queries execute via the React UI or FastAPI backend:
- The Agent emits events (`query_received`, `tool_selected`, `path_sampled`, `parsed_answer`, `vote_result`, `agreement_score`, `verification`, `final_answer`) to a shared event bus (`Agent/reasoning_log.py`).
- The dashboard automatically updates every 3 seconds, displaying:
  - **Step-by-step Execution Trace**: Tool calls, grounding previews, and sampled reasoning paths.
  - **Majority-Vote Breakdown**: Visual vote counts per parsed concise answer.
  - **Accuracy vs. Cost Curve**: Real-time plot comparing your session's consensus scores against literature expectation benchmarks as $N$ varies.

---

## Part 3: Environment Setup

Create a `.env` file in the project root:

```env
# LLM
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

# MongoDB
MONGO_URI=mongodb+srv://user:password@cluster.mongodb.net/?retryWrites=true&w=majority
MONGO_DB_NAME=podcast_agent

# Qdrant Cloud
QDRANT_URL=https://xxxxx.cloud.qdrant.io:6333
QDRANT_API_KEY=your_qdrant_api_key

# Auth
JWT_SECRET=<generate with: python -c "import secrets; print(secrets.token_hex(32))">
JWT_EXPIRE_MINUTES=10080
```

Install backend dependencies:
```bash
pip install -r requirements.txt
```

---

## Part 4: Running the Project

### One-Click Launch (Windows)
Run `start_all.bat` from the root directory:
```cmd
start_all.bat
```
This automatically frees stale ports (`8000`, `5173`, `8502`), launches all three services in separate titled windows, and opens their URLs in your browser.

### Manual Launch

1. **Backend**:
   ```bash
   python run.py
   ```
   Launches FastAPI on `http://localhost:8000`. API docs available at `http://localhost:8000/docs`.

2. **Frontend**:
   ```bash
   cd Frontend
   npm install
   npm run dev
   ```
   Open `http://localhost:5173` in your browser.

3. **Streamlit Reasoning Monitor**:
   ```bash
   streamlit run streamlit_app.py --server.port 8502 --server.headless true
   ```
   Open `http://localhost:8502` to watch real-time agent execution.

### First-time use
1. Register an account from the login screen.
2. Click "New conversation."
3. Ask a question about the podcast content or research papers.
4. Toggle **Self-Consistency** in the UI to enable multi-path sampling and majority-vote verification.

---

## API Reference

| Method | Endpoint                        | Auth | Description                          |
|--------|----------------------------------|------|---------------------------------------|
| POST   | `/auth/register`                | No   | Create account, returns JWT           |
| POST   | `/auth/login`                   | No   | Log in (form-encoded), returns JWT    |
| POST   | `/sessions`                     | Yes  | Create a new conversation             |
| GET    | `/sessions`                     | Yes  | List the user's conversations         |
| GET    | `/sessions/{session_id}/messages` | Yes | Get full message history            |
| POST   | `/sessions/{session_id}/chat`   | Yes  | Send a message (supports `use_self_consistency: true`) |
| DELETE | `/sessions/{session_id}`        | Yes  | Delete a conversation                 |

All authenticated endpoints require `Authorization: Bearer <token>`.

---

## Notes & Known Limitations

- Chat responses return synchronously (full reply including tool calls and SC sampling rounds returns in one payload).
- CORS is open (`allow_origins=["*"]`) for local development -- restrict this before production deployment.
- The Ship 30 for 30 essay skill (`Agent/skills/ship30_writer/SKILL.md`) targets ~1250 words but LLM output length naturally varies (~1000-1500).
- The Streamlit dashboard is strictly read-only and designed to monitor queries executed through the React UI or FastAPI REST API.
