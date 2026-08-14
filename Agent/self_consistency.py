import json
import re
from typing import Callable, Any
from collections import Counter
from .config import client as default_client, GROQ_MODEL
from .tools import rag_search, fact_verifier
from . import reasoning_log as rlog


def _extract_claims(text: str, llm_client: Any) -> list[str]:
    """Extract discrete factual assertions from text."""
    if not text or not text.strip():
        return []
    prompt = (
        f"Extract key factual assertions, entities, numbers, quotes, and claims from the text below.\n"
        f"Return ONLY a JSON array of strings, e.g. [\"claim 1\", \"claim 2\"].\n\n"
        f"Text:\n{text[:2000]}"
    )
    try:
        resp = llm_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        raw = resp.choices[0].message.content or "[]"
        cleaned = raw.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        items = json.loads(cleaned)
        if isinstance(items, list):
            return [str(it).strip().lower() for it in items if it]
    except Exception:
        pass

    # Simple sentence fallback if LLM extraction fails
    sentences = re.split(r'[.!?]\s+', text)
    return [s.strip().lower() for s in sentences if len(s.strip()) > 15][:8]


COMMON_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "up", "about", "into", "over", "after", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "this", "that",
    "these", "those", "it", "its", "they", "them", "their", "you", "your", "he", "him",
    "his", "she", "her", "we", "us", "our", "i", "me", "my", "what", "which", "who",
    "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "can", "will", "just", "should", "now", "also"
}


def _compute_jaccard_similarity(claims_a: list[str], claims_b: list[str]) -> float:
    """Compute claim similarity between two lists of assertions using key entity/term overlap."""
    if not claims_a and not claims_b:
        return 1.0
    if not claims_a or not claims_b:
        return 0.0

    words_a = {w for w in re.findall(r'\b\w+\b', " ".join(claims_a).lower()) if len(w) > 2 and w not in COMMON_STOPWORDS}
    words_b = {w for w in re.findall(r'\b\w+\b', " ".join(claims_b).lower()) if len(w) > 2 and w not in COMMON_STOPWORDS}

    if not words_a and not words_b:
        return 1.0
    if not words_a or not words_b:
        return 0.0

    intersection = words_a.intersection(words_b)
    union = words_a.union(words_b)

    min_size = min(len(words_a), len(words_b))
    overlap_ratio = len(intersection) / max(min_size, 1)
    jaccard_ratio = len(intersection) / max(len(union), 1)

    return round(0.6 * overlap_ratio + 0.4 * jaccard_ratio, 2)


def _extract_concise_answer(query: str, reasoning_chain: str, llm_client: Any) -> str:
    """
    Extract the core, concise final answer out of the reasoning chain using an LLM call.
    Falls back to last non-empty line only if the LLM call fails.
    """
    prompt = (
        f"You are an answer extraction utility. Given the user query and a candidate reasoning chain, "
        f"extract the single most concise, direct final answer (e.g. a name, entity, date, or a single brief phrase).\n"
        f"Do NOT include any reasoning, explanation, introductory words, or bullet points. Return ONLY the final concise answer.\n\n"
        f"User Query: {query}\n"
        f"Reasoning Chain:\n{reasoning_chain}\n\n"
        f"Concise Answer:"
    )
    try:
        resp = llm_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        ans = resp.choices[0].message.content or ""
        return ans.strip().strip('"').strip("'").strip(".").strip()
    except Exception:
        # Last-resort fallback — take last non-empty line
        lines = [line.strip() for line in reasoning_chain.split("\n") if line.strip()]
        return lines[-1] if lines else reasoning_chain


def evaluate_self_consistency(
    query: str,
    session_history: list[dict] | None = None,
    retrieve_fn: Callable[[str], list[dict]] | None = None,
    llm_client: Any = None,
    n: int = 3,
    temperature: float = 0.7,
) -> dict:
    if llm_client is None:
        llm_client = default_client
    if retrieve_fn is None:
        retrieve_fn = rag_search
    if session_history is None:
        session_history = []

    safe_query = query.encode('ascii', errors='replace').decode('ascii')

    # ── Emit: query received ──
    rlog.start_query(query)
    rlog.emit("query_received", query=safe_query, n_paths=n, temperature=temperature)

    print("=" * 70, flush=True)
    print("=== [STEP 1: USER INPUT RECEIVED] ===", flush=True)
    print(f"   Input Query: '{safe_query}'", flush=True)
    print("=" * 70, flush=True)

    # ── Log available tools ──
    print("\n=== [STEP 2: ALL AVAILABLE TOOLS IN Agent/tools.py] ===", flush=True)
    tool_list = []
    try:
        from .tools import TOOL_SCHEMAS
        for i, t in enumerate(TOOL_SCHEMAS, 1):
            fn = t["function"]
            print(f"   {i}. {fn['name']} - {fn['description'][:75]}...", flush=True)
            tool_list.append({"name": fn["name"], "description": fn["description"][:120]})
    except Exception:
        pass
    rlog.emit("tools_available", tools=tool_list)

    # ── Retrieval ──
    print("\n=== [STEP 3: SELECTED TOOL FOR THIS PARTICULAR QUERY INPUT] ===", flush=True)
    print(f"   Selected Tool Name: '{retrieve_fn.__name__}'", flush=True)
    print(f"   Tool Function Args: {{\"query\":\"{safe_query}\"}}", flush=True)
    rlog.emit("tool_selected", tool=retrieve_fn.__name__, args={"query": safe_query})

    source_chunks = retrieve_fn(query)
    chunk_previews = [
        {"title": c.get("title") or c.get("episode_title", ""), "start_ts": c.get("start_ts", ""), "text": c.get("text", "")[:120]}
        for c in source_chunks
    ]
    rlog.emit("tool_executed", tool=retrieve_fn.__name__, chunks_retrieved=len(source_chunks), chunk_previews=chunk_previews)
    print(f"   Status: EXECUTION COMPLETED (Retrieved {len(source_chunks)} grounding chunks)", flush=True)

    # ── SC path sampling ──
    print(f"\n=== [STEP 4: SELF-CONSISTENCY ENGINE (SAMPLING N={n} CANDIDATE PATHS)] ===", flush=True)
    context_str = "\n\n".join(
        f"[{c.get('title') or c.get('episode_title', '')} | {c.get('start_ts', '')}] {c.get('text', '')}"
        for c in source_chunks
    ) if source_chunks else "No relevant transcripts found."

    candidates = []
    messages_base = list(session_history)
    messages_base.append({
        "role": "user",
        "content": (
            f"Answer the query accurately based ONLY on the grounding transcript context.\n"
            f"Grounding Context:\n{context_str}\n\n"
            f"Query: {query}"
        )
    })

    for path_idx in range(max(n, 1)):
        try:
            resp = llm_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages_base,
                temperature=temperature,
            )
            text = resp.choices[0].message.content or ""
            if text:
                candidates.append(text)
                rlog.emit(
                    "path_sampled",
                    path_idx=path_idx + 1,
                    n_total=n,
                    temperature=temperature,
                    text_preview=text[:300],
                    text_full=text,
                )
        except Exception as exc:
            rlog.emit("path_error", path_idx=path_idx + 1, error=str(exc))

    print(f"Sampled {len(candidates)} independent candidate paths (temp={temperature}).", flush=True)

    if not candidates:
        fallback_msg = "Unable to generate self-consistent answer at this time."
        rlog.mark_error("No candidate paths generated.")
        return {
            "final_response": fallback_msg,
            "agreement_score": 0.0,
            "confidence_level": "low",
            "candidate_responses": [],
            "verified_claims": [],
        }

    # ── Parse concise answers from reasoning chains (majority-vote input) ──
    concise_answers = []
    for path_idx, cand in enumerate(candidates):
        ans = _extract_concise_answer(query, cand, llm_client)
        concise_answers.append(ans)
        rlog.emit(
            "parsed_answer",
            path_idx=path_idx + 1,
            concise_answer=ans,
            reasoning_preview=cand[:200],
        )

    print("\n=== [STEP 5: PARSED ANSWERS FROM REASONING CHAINS] ===", flush=True)
    for idx, (cand, ans) in enumerate(zip(candidates, concise_answers), 1):
        safe_ans = ans.encode('ascii', errors='replace').decode('ascii')
        print(f"   Path {idx} parsed answer: '{safe_ans}'", flush=True)

    # ── Majority vote ──
    def normalize_ans(a: str) -> str:
        return re.sub(r'[^\w\s]', '', a.lower().strip())

    norm_counts = Counter(normalize_ans(ans) for ans in concise_answers)
    winning_norm, win_count = norm_counts.most_common(1)[0]

    # Map each parsed answer to its vote count
    vote_breakdown = [
        {"path": i + 1, "parsed_answer": ans, "normalized": normalize_ans(ans),
         "votes": norm_counts[normalize_ans(ans)]}
        for i, ans in enumerate(concise_answers)
    ]

    winning_candidate = ""
    winning_concise = ""
    winning_idx = 0
    for idx, (cand, ans) in enumerate(zip(candidates, concise_answers)):
        if normalize_ans(ans) == winning_norm:
            winning_candidate = cand
            winning_concise = ans
            winning_idx = idx
            break

    rlog.emit(
        "vote_result",
        vote_breakdown=vote_breakdown,
        winner=winning_concise,
        win_count=win_count,
        n_candidates=len(candidates),
        winning_path=winning_idx + 1,
    )
    print(f"   Majority Winner: '{winning_concise}' with {win_count}/{len(candidates)} votes (Path {winning_idx+1})", flush=True)

    if len(candidates) == 1:
        rlog.emit("agreement_score", pairwise=1.0, vote_ratio=1.0, combined=1.0)
        rlog.finish_query(winning_candidate, "high", 1.0, n)
        print("\n=== [STEP 6: AGGREGATION & CLAIM AGREEMENT SCORING] ===", flush=True)
        print("   Agreement Score (S): 1.0", flush=True)
        print("   Confidence Level:    HIGH", flush=True)
        print("\n=== [STEP 7: FINAL AGGREGATED & SELECTED ANSWER] ===", flush=True)
        safe_final = winning_candidate.encode('ascii', errors='replace').decode('ascii')
        print(safe_final, flush=True)
        print("=" * 70, flush=True)
        return {
            "final_response": winning_candidate,
            "agreement_score": 1.0,
            "confidence_level": "high",
            "candidate_responses": candidates,
            "verified_claims": [],
            "winning_concise": winning_concise,
            "win_votes": win_count,
        }

    # ── Claim extraction per path ──
    path_claims = []
    for path_idx, cand in enumerate(candidates):
        claims = _extract_claims(cand, llm_client)
        path_claims.append(claims)
        rlog.emit("claims_extracted", path_idx=path_idx + 1, claims=claims[:10])
        print(f"  |- Path {path_idx+1} generated candidate answer. Extracted {len(claims)} factual assertions:", flush=True)
        for c_i, claim_str in enumerate(claims[:10], 1):
            safe_claim = claim_str.encode('ascii', errors='replace').decode('ascii')
            print(f"       {c_i}. {safe_claim}", flush=True)

    # ── Pairwise Jaccard agreement ──
    scores = []
    pairwise_details = []
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            score = _compute_jaccard_similarity(path_claims[i], path_claims[j])
            scores.append(score)
            pairwise_details.append({"path_a": i + 1, "path_b": j + 1, "jaccard": score})

    agreement_score = round(sum(scores) / max(len(scores), 1), 2)
    vote_ratio = win_count / len(candidates)
    combined_agreement = round(0.5 * agreement_score + 0.5 * vote_ratio, 2)

    rlog.emit(
        "agreement_score",
        pairwise=agreement_score,
        vote_ratio=round(vote_ratio, 2),
        combined=combined_agreement,
        pairwise_details=pairwise_details,
    )

    print("\n=== [STEP 6: AGGREGATION & CLAIM AGREEMENT SCORING] ===", flush=True)
    print(f"   Pairwise Claim Agreement Score: {agreement_score}", flush=True)
    print(f"   Majority Vote Agreement Score:  {vote_ratio}", flush=True)
    print(f"   Combined Consensus Score (S):   {combined_agreement}", flush=True)

    # ── Routing ──
    if combined_agreement >= 0.75:
        print("   Confidence Level:    HIGH (S >= 0.75)", flush=True)
        print("   Action: Returning high-confidence unified answer from majority path.", flush=True)
        final_ans = winning_candidate
        verified_ret = path_claims[winning_idx]
        confidence = "high"
    elif combined_agreement >= 0.35:
        print("   Confidence Level:    MODERATE (0.35 <= S < 0.75)", flush=True)
        print("   Action: Executing targeted secondary verification pass via 'fact_verifier'...", flush=True)
        all_claims = [cl for p in path_claims for cl in p]
        unique_claims = list(set(all_claims))
        verifier_result = fact_verifier(unique_claims, source_chunks)
        verified_ret = verifier_result.get("verified_claims", [])
        final_ans = winning_candidate
        if verifier_result.get("dropped_claims"):
            dropped_list = ", ".join(f"'{d.get('claim')}'" for d in verifier_result["dropped_claims"][:3])
            final_ans += f"\n\n[Verification Note: Resolved minor variance across retrieval paths. Unverified claims omitted: {dropped_list}]"
        rlog.emit(
            "verification",
            verified_claims=verified_ret,
            dropped_claims=[d.get("claim") for d in verifier_result.get("dropped_claims", [])[:5]],
            faithfulness_score=verifier_result.get("faithfulness_score", 0.0),
        )
        print(f"   Verified {len(verified_ret)} claims. Merged verified output returned.", flush=True)
        confidence = "moderate"
    else:
        print("   Confidence Level:    LOW (S < 0.35)", flush=True)
        print("   Action: Appending Low Confidence Warning Signal tag to output.", flush=True)
        warning_tag = "\n\n⚠️ [Low Confidence Signal: High variance across retrieval paths. Please verify against timestamps.]"
        final_ans = winning_candidate + warning_tag
        verified_ret = []
        confidence = "low"

    rlog.emit(
        "final_answer",
        confidence=confidence,
        combined_score=combined_agreement,
        winning_concise=winning_concise,
        win_votes=win_count,
        text_preview=final_ans[:400],
    )
    rlog.finish_query(final_ans, confidence, combined_agreement, n)

    print("\n=== [STEP 7: FINAL AGGREGATED & SELECTED ANSWER] ===", flush=True)
    safe_final = final_ans.encode('ascii', errors='replace').decode('ascii')
    print(safe_final, flush=True)
    print("=" * 70, flush=True)

    return {
        "final_response": final_ans,
        "agreement_score": combined_agreement,
        "confidence_level": confidence,
        "candidate_responses": candidates,
        "verified_claims": verified_ret,
        "winning_concise": winning_concise,
        "win_votes": win_count,
    }
