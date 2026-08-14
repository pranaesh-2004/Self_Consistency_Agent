import sys
import os
import json
import warnings

# Suppress non-critical warnings in test run
warnings.filterwarnings("ignore")

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Agent.tools import (
    list_episodes, compare_guests, get_related_episodes,
    web_search, search_past_conversations, fact_verifier, generate_qa_prep
)
from Agent.self_consistency import evaluate_self_consistency, _compute_jaccard_similarity
from Agent.security import wrap_external_web_data
from Agent import memory, core, config


def run_tests():
    print("=== 1. Testing list_episodes() ===", flush=True)
    episodes = list_episodes(topic="marketing", limit=3)
    print(f"Found {len(episodes)} episodes.", flush=True)
    if episodes:
        safe_ep = str(episodes[0])[:150].encode('ascii', errors='replace').decode('ascii')
        print("Sample episode:", safe_ep, flush=True)
    assert isinstance(episodes, list), "list_episodes should return a list"

    print("\n=== 2. Testing compare_guests() ===", flush=True)
    comp = compare_guests(topic="scaling teams", guest_names=["Emily Kramer", "Chandra Janakiraman"])
    print("Comparison keys:", comp.keys(), flush=True)
    assert "guest_perspectives" in comp, "compare_guests should contain guest_perspectives"

    print("\n=== 3. Testing get_related_episodes() ===", flush=True)
    if episodes and "video_id" in episodes[0]:
        vid = episodes[0]["video_id"]
        related = get_related_episodes(video_id=vid, limit=3)
        print(f"Related episodes for {vid}: {len(related)}", flush=True)
        assert isinstance(related, list), "get_related_episodes should return a list"

    print("\n=== 4. Testing web_search() & wrap_external_web_data() ===", flush=True)
    web_res = web_search("Lenny Rachitsky podcast marketing")
    print(f"Web search results count: {len(web_res)}", flush=True)
    wrapped = wrap_external_web_data(json.dumps(web_res), source="web_search")
    assert "<EXTERNAL_WEB_DATA" in wrapped, "Web search should be wrapped with EXTERNAL_WEB_DATA"

    print("\n=== 5. Testing search_past_conversations() ===", flush=True)
    test_user = "test_user_qa"
    # Clean up previous test runs if any
    memory.sessions.delete_many({"user_id": test_user})

    session = memory.create_session(user_id=test_user, title="Test QA Session")
    sess_id = session["session_id"]
    memory.append_message(sess_id, "user", "I really love discussions about growth metrics.")
    memory.append_message(sess_id, "assistant", "Growth metrics are indeed vital.")

    past = search_past_conversations(query="growth metrics", user_id=test_user, limit=5)
    print(f"Found {len(past)} matching past messages for user '{test_user}'", flush=True)
    assert len(past) > 0, "Should find matching past conversation message"
    session_ids = [p["session_id"] for p in past]
    assert sess_id in session_ids, "Session ID should be in matching results"

    # Test user isolation
    other_user_past = search_past_conversations(query="growth metrics", user_id="other_user_xxx", limit=5)
    assert len(other_user_past) == 0, "User isolation check failed"

    print("\n=== 6. Testing fact_verifier() ===", flush=True)
    sample_claims = ["Emily Kramer worked at Asana.", "Emily Kramer worked at NASA on Mars rovers."]
    sample_chunks = [{"text": "Emily Kramer led and built marketing teams at Asana, Carta, and Ticketfly."}]
    verification = fact_verifier(sample_claims, sample_chunks)
    safe_verif = str(verification).encode('ascii', errors='replace').decode('ascii')
    print("Verification result:", safe_verif, flush=True)
    assert "verified_claims" in verification, "Should contain verified_claims"
    assert "faithfulness_score" in verification, "Should contain faithfulness_score"

    print("\n=== 7. Testing generate_qa_prep() ===", flush=True)
    qa_prep = generate_qa_prep(topic_or_guest="Emily Kramer")
    print("QA Prep length:", len(qa_prep), flush=True)
    safe_preview = qa_prep[:300].encode('ascii', errors='replace').decode('ascii')
    print("QA Prep preview:\n", safe_preview, flush=True)
    assert len(qa_prep) > 100, "QA Prep guide should generate valid markdown"

    print("\n=== 8. Testing Self-Consistency Engine ===", flush=True)
    sim = _compute_jaccard_similarity(["emily kramer worked at asana"], ["emily kramer led marketing at asana"])
    print(f"Sample Jaccard similarity: {sim:.2f}", flush=True)

    self_eval = evaluate_self_consistency(query="What marketing advice does Emily Kramer give?", n=2, temperature=0.7)
    print("Self-consistency evaluation summary:", flush=True)
    print(f"  Agreement Score: {self_eval['agreement_score']}", flush=True)
    print(f"  Confidence Level: {self_eval['confidence_level']}", flush=True)
    assert "final_response" in self_eval, "Should return final_response"

    print("\n=== 9. Testing handle_turn() with new tools ===", flush=True)
    reply = core.handle_turn(sess_id, test_user, "Can you list 2 podcast episodes on marketing?")
    safe_reply = reply[:200].encode('ascii', errors='replace').decode('ascii')
    print("Agent reply preview:\n", safe_reply, flush=True)

    # Clean up test session
    memory.delete_session(sess_id, test_user)

    print("\nALL FEATURE TESTS PASSED SUCCESSFULLY! [OK]", flush=True)


if __name__ == "__main__":
    try:
        run_tests()
    finally:
        try:
            config.mongo_client.close()
        except Exception:
            pass
