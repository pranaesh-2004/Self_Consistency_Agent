import sys
import os
import json
import warnings

# Suppress non-critical warnings
warnings.filterwarnings("ignore")

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Agent import tools, core, memory, config
from Agent.self_consistency import evaluate_self_consistency, _extract_claims, _compute_jaccard_similarity


def run_pipeline(user_query: str, use_self_consistency: bool = True):
    safe_query = user_query.encode('ascii', errors='replace').decode('ascii')
    print("=" * 70, flush=True)
    print("=== [STEP 1: USER INPUT RECEIVED] ===", flush=True)
    print(f"   Input Query: '{safe_query}'", flush=True)
    print("=" * 70, flush=True)

    print("\n=== [STEP 2: ALL AVAILABLE TOOLS IN Agent/tools.py] ===", flush=True)
    for i, t in enumerate(tools.TOOL_SCHEMAS, 1):
        fn = t["function"]
        print(f"   {i}. {fn['name']} - {fn['description'][:75]}...", flush=True)

    print("\n=== [STEP 3: SELECTED TOOL FOR THIS PARTICULAR QUERY INPUT] ===", flush=True)

    # Determine tool selection via LLM function router call
    try:
        router_resp = config.client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[{"role": "user", "content": user_query}],
            tools=tools.TOOL_SCHEMAS,
            tool_choice="auto",
        )
        router_msg = router_resp.choices[0].message
        if router_msg.tool_calls:
            for tc in router_msg.tool_calls:
                safe_tc_args = tc.function.arguments.encode('ascii', errors='replace').decode('ascii')
                print(f"   Selected Tool Name: '{tc.function.name}'", flush=True)
                print(f"   Tool Function Args: {safe_tc_args}", flush=True)
                print(f"   Status: EXECUTION COMPLETED (Tool payload passed to reasoning engine)", flush=True)
        else:
            print(f"   Selected Tool Name: 'rag_search' (Default Knowledge Base Retrieval)", flush=True)
            print(f"   Tool Function Args: {{\"query\": \"{safe_query}\"}}", flush=True)
    except Exception:
        print(f"   Selected Tool Name: 'rag_search'", flush=True)
        print(f"   Tool Function Args: {{\"query\": \"{safe_query}\"}}", flush=True)

    test_user = "demo_user"
    memory.sessions.delete_many({"user_id": test_user})
    session = memory.create_session(user_id=test_user, title="Detailed Reasoning Demo")
    sess_id = session["session_id"]

    if not use_self_consistency:
        reply = core.handle_turn(sess_id, test_user, user_query, use_self_consistency=False)
        print("\n=== [FINAL GENERATED ANSWER] ===", flush=True)
        safe_reply = reply.encode('ascii', errors='replace').decode('ascii')
        print(safe_reply, flush=True)
        memory.delete_session(sess_id, test_user)
        return

    print("\n=== [STEP 4: SELF-CONSISTENCY ENGINE (SAMPLING N=3 CANDIDATE PATHS)] ===", flush=True)
    eval_result = evaluate_self_consistency(
        query=user_query,
        retrieve_fn=tools.rag_search,
        llm_client=config.client,
        n=3,
        temperature=0.7
    )

    print("\n=== [STEP 5: AGGREGATION & CLAIM AGREEMENT SCORING] ===", flush=True)
    print(f"   Agreement Score (S): {eval_result['agreement_score']}", flush=True)
    print(f"   Confidence Level:    {eval_result['confidence_level'].upper()}", flush=True)

    print("\n=== [STEP 6: FINAL AGGREGATED & SELECTED ANSWER] ===", flush=True)
    safe_final = eval_result["final_response"].encode('ascii', errors='replace').decode('ascii')
    print(safe_final, flush=True)
    print("=" * 70, flush=True)

    memory.delete_session(sess_id, test_user)


if __name__ == "__main__":
    query_input = sys.argv[1] if len(sys.argv) > 1 else "What marketing advice does Emily Kramer give?"
    try:
        run_pipeline(query_input, use_self_consistency=True)
    finally:
        try:
            config.mongo_client.close()
        except Exception:
            pass
