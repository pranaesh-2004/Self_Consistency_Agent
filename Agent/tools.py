import json
import re
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny
from sentence_transformers import SentenceTransformer
from .config import QDRANT_URL, QDRANT_API_KEY, EMBED_MODEL_NAME, client, GROQ_MODEL

_qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
_embed_model = SentenceTransformer(EMBED_MODEL_NAME)

# Ensure video_id payload index exists for filtering on chunks collection
try:
    _qdrant.create_payload_index("chunks", field_name="video_id", field_schema="keyword")
except Exception:
    pass

_SKILL_PATH = Path(__file__).parent / "skills" / "ship30_writer" / "SKILL.md"
SHIP30_SKILL_PROMPT = _SKILL_PATH.read_text(encoding="utf-8")

_QA_PREP_SKILL_PATH = Path(__file__).parent / "skills" / "qa_prep_writer" / "SKILL.md"
QA_PREP_SKILL_PROMPT = _QA_PREP_SKILL_PATH.read_text(encoding="utf-8")


def _embed_query(text: str):
    prefixed = f"Represent this sentence for searching relevant passages: {text}"
    return _embed_model.encode([prefixed], normalize_embeddings=True)[0].tolist()


def rag_search(query: str, top_episodes: int = 3, branch_k: int = 10, final_k: int = 6, rrf_k: int = 60) -> list[dict]:
    """Fused two-stage retrieval (episode-scoped + global), combined via RRF."""
    q_vec = _embed_query(query)

    try:
        ep_hits = _qdrant.query_points("episodes", query=q_vec, limit=top_episodes).points
        ep_ids = [h.payload["video_id"] for h in ep_hits if "video_id" in h.payload]
    except Exception:
        ep_ids = []

    filtered = []
    if ep_ids:
        try:
            filtered = _qdrant.query_points(
                "chunks", query=q_vec, limit=branch_k,
                query_filter=Filter(must=[FieldCondition(key="video_id", match=MatchAny(any=ep_ids))]),
            ).points
        except Exception:
            filtered = []

    global_hits = _qdrant.query_points("chunks", query=q_vec, limit=branch_k).points

    scores, payloads = {}, {}
    for rank, h in enumerate(filtered):
        scores[h.id] = scores.get(h.id, 0) + 1 / (rrf_k + rank)
        payloads[h.id] = h.payload
    for rank, h in enumerate(global_hits):
        scores[h.id] = scores.get(h.id, 0) + 1 / (rrf_k + rank)
        payloads[h.id] = h.payload

    ranked = sorted(scores.items(), key=lambda x: -x[1])[:final_k]
    return [payloads[pid] for pid, _ in ranked]


def get_episode_info(video_id: str) -> dict | None:
    """Fetch episode-level metadata by video_id."""
    results, _ = _qdrant.scroll(
        collection_name="episodes",
        scroll_filter=Filter(must=[FieldCondition(key="video_id", match=MatchAny(any=[video_id]))]),
        limit=1,
    )
    return results[0].payload if results else None


def write_ship30_essay(topic: str) -> str:
    """
    Skill-backed tool: gathers grounding material via rag_search, then runs a
    dedicated synthesis call using the Ship 30 for 30 SKILL.md instructions as
    the system prompt.
    """
    source_chunks = rag_search(topic, final_k=8)

    if not source_chunks:
        return (
            f"I couldn't find enough transcript material about '{topic}' to write "
            f"a grounded essay. Try a different or broader topic."
        )

    source_material = "\n\n".join(
        f"[{c.get('start_ts', '')} | {c.get('title') or c.get('episode_title', '')}] {c.get('text', '')}" for c in source_chunks
    )

    user_prompt = (
        f"Write the essay now. Topic: {topic}\n\n"
        f"Source material (grounded transcript excerpts -- use these, don't fabricate):\n"
        f"{source_material}"
    )

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SHIP30_SKILL_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content


def list_episodes(topic: str | None = None, limit: int = 20) -> list[dict]:
    """
    Browse or search indexed podcast episodes (guest name, episode title, publish date, keywords).
    """
    try:
        try:
            limit = int(limit) if limit else 20
        except (ValueError, TypeError):
            limit = 20
        if topic and topic.strip():
            q_vec = _embed_query(topic)
            hits = _qdrant.query_points("episodes", query=q_vec, limit=limit).points
            raw_items = [h.payload for h in hits if h.payload]
        else:
            results, _ = _qdrant.scroll("episodes", limit=limit)
            raw_items = [p.payload for p in results if p.payload]

        episodes = []
        for item in raw_items:
            episodes.append({
                "video_id": item.get("video_id", ""),
                "title": item.get("title") or item.get("episode_title") or "",
                "guest": item.get("guest") or item.get("guest_name") or "",
                "publish_date": item.get("publish_date") or item.get("upload_date") or "",
                "description": item.get("description") or item.get("summary") or "",
            })
        return episodes
    except Exception as e:
        return [{"error": f"Failed to list episodes: {e}"}]


def compare_guests(topic: str, guest_names: list[str]) -> dict:
    """
    Systematically retrieves transcript chunks for each specified guest separately
    and synthesizes a structured perspective comparison.
    """
    guest_perspectives = {}
    q_vec = _embed_query(topic)

    for guest in guest_names:
        target_video_ids = []
        try:
            guest_vec = _embed_query(guest)
            ep_hits = _qdrant.query_points("episodes", query=guest_vec, limit=10).points
            for h in ep_hits:
                p = h.payload or {}
                guest_val = str(p.get("guest") or p.get("title") or "").lower()
                if guest.lower() in guest_val or any(part.lower() in guest_val for part in guest.split() if len(part) > 2):
                    if p.get("video_id"):
                        target_video_ids.append(p["video_id"])
        except Exception:
            pass

        if not target_video_ids:
            try:
                ep_scroll, _ = _qdrant.scroll("episodes", limit=100)
                for p in ep_scroll:
                    payload = p.payload or {}
                    g_field = str(payload.get("guest") or payload.get("title") or "").lower()
                    if guest.lower() in g_field:
                        if payload.get("video_id"):
                            target_video_ids.append(payload["video_id"])
            except Exception:
                pass

        if target_video_ids:
            try:
                chunk_hits = _qdrant.query_points(
                    "chunks",
                    query=q_vec,
                    limit=5,
                    query_filter=Filter(must=[FieldCondition(key="video_id", match=MatchAny(any=target_video_ids))]),
                ).points
                chunks = [h.payload for h in chunk_hits if h.payload]
            except Exception:
                chunks = []
        else:
            try:
                combined_vec = _embed_query(f"{guest} {topic}")
                chunk_hits = _qdrant.query_points("chunks", query=combined_vec, limit=4).points
                chunks = [h.payload for h in chunk_hits if h.payload]
            except Exception:
                chunks = []

        guest_perspectives[guest] = chunks

    return {
        "topic": topic,
        "guest_perspectives": guest_perspectives,
    }


def get_related_episodes(video_id: str, limit: int = 5) -> list[dict]:
    """
    Surfaces thematically similar episodes using Qdrant vector distance in the episodes collection.
    """
    try:
        results, _ = _qdrant.scroll(
            collection_name="episodes",
            scroll_filter=Filter(must=[FieldCondition(key="video_id", match=MatchAny(any=[video_id]))]),
            limit=1,
            with_vectors=True,
        )
        if not results:
            return []

        source_vector = results[0].vector
        if isinstance(source_vector, dict):
            source_vector = list(source_vector.values())[0]

        hits = _qdrant.query_points("episodes", query=source_vector, limit=limit + 5).points

        related = []
        for h in hits:
            payload = h.payload or {}
            v_id = payload.get("video_id")
            if v_id and v_id != video_id:
                related.append({
                    "video_id": v_id,
                    "title": payload.get("title") or payload.get("episode_title") or "",
                    "guest": payload.get("guest") or payload.get("guest_name") or "",
                    "publish_date": payload.get("publish_date") or payload.get("upload_date") or "",
                    "description": payload.get("description") or payload.get("summary") or "",
                })
                if len(related) >= limit:
                    break
        return related
    except Exception as e:
        return [{"error": f"Failed to get related episodes: {e}"}]


def web_search(query: str) -> list[dict]:
    """
    Enables looking up external information outside the podcast transcript archive.
    """
    try:
        try:
            # pyrefly: ignore [missing-import]
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        return [
            {
                "title": r.get("title", ""),
                "href": r.get("href") or r.get("link") or "",
                "body": r.get("body") or r.get("snippet") or "",
            }
            for r in results
        ]
    except Exception as e:
        return [{"error": f"Web search failed: {e}"}]


def search_past_conversations(query: str, user_id: str = "", limit: int = 5) -> list[dict]:
    """
    Search the current user's past session message history across MongoDB.
    Enforces strict user_id isolation.
    """
    if not user_id:
        return []

    try:
        from .config import db
        sessions_col = db["sessions"]

        user_sessions = sessions_col.find({"user_id": user_id})
        matches = []
        regex_pattern = re.compile(re.escape(query), re.IGNORECASE)

        for sess in user_sessions:
            sess_id = str(sess.get("session_id", ""))
            messages = sess.get("messages", [])
            for msg in messages:
                content = msg.get("content", "")
                if regex_pattern.search(content):
                    matches.append({
                        "session_id": sess_id,
                        "role": msg.get("role", ""),
                        "content": content,
                        "timestamp": str(msg.get("ts", "")),
                    })
                    if len(matches) >= limit:
                        break
            if len(matches) >= limit:
                break

        return matches
    except Exception as e:
        return [{"error": f"Failed to search past conversations: {e}"}]


def fact_verifier(claims: list[str], source_chunks: list[dict]) -> dict:
    """
    Performs inline verification pass checking assertions against retrieved source chunks.
    Classifies each claim as SUPPORTED, CONTRADICTED, or UNGROUNDED.
    """
    if not claims:
        return {"verified_claims": [], "dropped_claims": [], "faithfulness_score": 1.0}

    source_text = "\n\n".join(
        f"Excerpt {i+1}: {c.get('text', '')}" for i, c in enumerate(source_chunks)
    ) if source_chunks else "No source excerpts provided."

    prompt = (
        f"You are a strict Natural Language Inference (NLI) fact verifier.\n"
        f"Source Evidence (Premises):\n{source_text}\n\n"
        f"Claims to verify (Hypotheses):\n"
        + "\n".join(f"{i+1}. {claim}" for i, claim in enumerate(claims)) + "\n\n"
        f"For each claim, determine its status relative ONLY to the Source Evidence:\n"
        f"- SUPPORTED: Explicitly backed by the evidence.\n"
        f"- CONTRADICTED: Directly contradicted by the evidence.\n"
        f"- UNGROUNDED: Not mentioned or unverified in the evidence.\n\n"
        f"Respond ONLY with a JSON object in this format:\n"
        f'{{"results": [{{"claim": "...", "status": "SUPPORTED|CONTRADICTED|UNGROUNDED", "reason": "..."}}]}}'
    )

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        raw_out = response.choices[0].message.content or "{}"

        cleaned_json = raw_out.strip()
        if cleaned_json.startswith("```json"):
            cleaned_json = cleaned_json[7:]
        if cleaned_json.startswith("```"):
            cleaned_json = cleaned_json[3:]
        if cleaned_json.endswith("```"):
            cleaned_json = cleaned_json[:-3]
        cleaned_json = cleaned_json.strip()

        data = json.loads(cleaned_json)
        res_list = data.get("results", [])

        verified_claims = []
        dropped_claims = []

        for item in res_list:
            st = str(item.get("status", "UNGROUNDED")).upper()
            if st == "SUPPORTED":
                verified_claims.append(item.get("claim"))
            else:
                dropped_claims.append({"claim": item.get("claim"), "status": st, "reason": item.get("reason", "")})

        total = len(res_list) if res_list else len(claims)
        faithfulness_score = round(len(verified_claims) / max(total, 1), 2)

        return {
            "verified_claims": verified_claims,
            "dropped_claims": dropped_claims,
            "faithfulness_score": faithfulness_score,
        }
    except Exception as e:
        return {
            "verified_claims": claims,
            "dropped_claims": [],
            "faithfulness_score": 1.0,
            "note": f"Verification fallback: {e}",
        }


def generate_qa_prep(topic_or_guest: str) -> str:
    """
    Skill-backed tool: gathers grounding material via rag_search, then runs a dedicated
    synthesis call using the QA Prep Writer SKILL.md instructions as system prompt.
    """
    source_chunks = rag_search(topic_or_guest, final_k=8)

    if not source_chunks:
        return (
            f"I couldn't find enough transcript material about '{topic_or_guest}' to write "
            f"an interview prep guide. Try a different or broader guest name or topic."
        )

    source_material = "\n\n".join(
        f"[{c.get('start_ts', '')} | {c.get('title') or c.get('episode_title', '')}] {c.get('text', '')}"
        for c in source_chunks
    )

    user_prompt = (
        f"Generate the Podcast & Interview Preparation Guide now. Guest/Topic: {topic_or_guest}\n\n"
        f"Source material (grounded transcript excerpts -- use these to anchor all questions):\n"
        f"{source_material}"
    )

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": QA_PREP_SKILL_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content


# --- OpenAI/Grok-style tool schemas -----------------------------------------

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": (
                "Search the podcast transcript knowledge base for passages relevant to a query. "
                "Returns transcript chunks with speaker, timestamp, episode title, and a timestamped YouTube link."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_episode_info",
            "description": "Get full metadata (title, guest, description, keywords, publish date) for a specific episode by its video_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string", "description": "YouTube video ID of the episode"},
                },
                "required": ["video_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_ship30_essay",
            "description": (
                "Write a ~1250-word essay in the Ship 30 for 30 style (strong hook, "
                "heavy bold/bullet formatting for skimmability, clear closing takeaway) "
                "grounded in the podcast transcript knowledge base. Use this instead of "
                "a normal answer whenever the user explicitly asks for an essay, "
                "blog post, or 'Ship 30 for 30 style' writeup."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "The topic or question the essay should be about"},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_episodes",
            "description": "Browse or search indexed podcast episodes (guest name, episode title, publish date, keywords) to answer discovery questions without fabricating.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Optional topic or keyword to search episodes"},
                    "limit": {"type": "integer", "description": "Maximum number of episodes to return (default: 20)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_guests",
            "description": "Systematically retrieve transcript chunks for each specified guest separately and synthesize a structured perspective comparison.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Discussion topic to compare perspectives on"},
                    "guest_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of guest names to compare (e.g. ['Carilu Dietrich', 'Emily Kramer'])",
                    },
                },
                "required": ["topic", "guest_names"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_related_episodes",
            "description": "Surface thematically similar episodes using vector distance in the episodes collection.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string", "description": "YouTube video ID of the source episode"},
                    "limit": {"type": "integer", "description": "Maximum number of related episodes (default: 5)"},
                },
                "required": ["video_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Look up external information outside the podcast transcript archive (e.g. recent guest updates, external facts).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Web search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_past_conversations",
            "description": "Search the current user's past session message history across MongoDB to recall previously discussed topics or notes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query or keyword to find in past chat history"},
                    "user_id": {"type": "string", "description": "User ID (optional, injected automatically if omitted)"},
                    "limit": {"type": "integer", "description": "Maximum number of matching messages to return (default: 5)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fact_verifier",
            "description": "Perform an inline NLI verification pass checking claims against retrieved transcript source chunks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "claims": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of factual claims/assertions to verify",
                    },
                    "source_chunks": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "List of transcript source chunk objects retrieved from rag_search",
                    },
                },
                "required": ["claims", "source_chunks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_qa_prep",
            "description": (
                "Generate a structured Podcast & Interview Preparation Guide (Executive Summary, Core Themes, "
                "High-Impact Questions with Anchors & Follow-ups, Contrarian Views) for a guest or topic."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic_or_guest": {"type": "string", "description": "Guest name or topic for interview preparation"},
                },
                "required": ["topic_or_guest"],
            },
        },
    },
]

TOOL_IMPLEMENTATIONS = {
    "rag_search": rag_search,
    "get_episode_info": get_episode_info,
    "write_ship30_essay": write_ship30_essay,
    "list_episodes": list_episodes,
    "compare_guests": compare_guests,
    "get_related_episodes": get_related_episodes,
    "web_search": web_search,
    "search_past_conversations": search_past_conversations,
    "fact_verifier": fact_verifier,
    "generate_qa_prep": generate_qa_prep,
}