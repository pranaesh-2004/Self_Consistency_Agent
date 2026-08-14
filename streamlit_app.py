"""
Podcast RAG Agent — Live Reasoning Monitor (Read-Only Dashboard)

This Streamlit app is NOT for user interaction.
Users send queries via the React frontend → FastAPI → Agent.
The Agent emits structured events to reasoning_state.json.
This dashboard polls that file and renders a live trace.

Run with:
    myenv\\Scripts\\streamlit run streamlit_app.py --server.port 8501 --server.headless true
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🔍 Agent Reasoning Monitor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styles ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }

.hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 60%, #312E81 100%);
    border-radius: 14px; padding: 22px 32px; margin-bottom: 20px;
    color: white; text-align: center;
    box-shadow: 0 8px 32px rgba(79,70,229,.4);
}
.hero h1 { font-size: 1.9rem; font-weight: 800; margin: 0 0 4px 0; letter-spacing: -.4px; }
.hero p  { font-size: .9rem; opacity: .8; margin: 0; }

/* ── status badge ── */
.badge { display:inline-block; border-radius:999px; padding:4px 16px;
         font-size:.78rem; font-weight:700; letter-spacing:.5px; }
.badge-idle      { background:#1E293B; color:#94A3B8; }
.badge-reasoning { background:#1D4ED8; color:#BFDBFE; animation: pulse 1.2s infinite; }
.badge-done      { background:#065F46; color:#6EE7B7; }
.badge-error     { background:#7F1D1D; color:#FCA5A5; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.6} }

/* ── step timeline ── */
.step { display:flex; gap:14px; align-items:flex-start; margin-bottom:14px; }
.step-icon { width:34px; height:34px; border-radius:50%; display:flex;
             align-items:center; justify-content:center;
             font-size:1rem; flex-shrink:0; }
.step-body { flex:1; background:#1E293B; border:1px solid #334155;
             border-radius:10px; padding:10px 14px; }
.step-title { font-weight:700; font-size:.85rem; color:#E2E8F0; margin-bottom:4px; }
.step-meta  { font-size:.75rem; color:#64748B; margin-bottom:6px; }
.step-text  { font-size:.82rem; color:#CBD5E1; line-height:1.5; }
.step-code  { font-family:'Cascadia Code','Fira Code',monospace; font-size:.78rem;
              background:#0F172A; border:1px solid #1E3A5F; border-radius:6px;
              padding:8px 12px; color:#22D3EE; white-space:pre-wrap;
              word-break:break-word; margin-top:6px; }
.step-claims{ font-size:.78rem; color:#A5B4FC; }

/* icon colours per event type */
.icon-query    { background:#4F46E5; color:white; }
.icon-tool     { background:#0369A1; color:white; }
.icon-path     { background:#7C3AED; color:white; }
.icon-answer   { background:#B45309; color:white; }
.icon-vote     { background:#065F46; color:white; }
.icon-score    { background:#0F766E; color:white; }
.icon-verify   { background:#6D28D9; color:white; }
.icon-final    { background:#15803D; color:white; }
.icon-error    { background:#9F1239; color:white; }
.icon-tools    { background:#374151; color:white; }

/* ── SC path cards ── */
.path-grid { display:flex; gap:12px; flex-wrap:wrap; margin:8px 0; }
.path-card { flex:1; min-width:220px; background:#0F172A;
             border:1px solid #334155; border-radius:10px; padding:12px 14px; }
.path-card .ph { font-size:.78rem; font-weight:700; color:#818CF8; margin-bottom:6px; }
.path-card .pa { font-size:.82rem; color:#34D399; font-weight:600; margin-bottom:4px; }
.path-card .pp { font-size:.76rem; color:#94A3B8; line-height:1.4; }

/* ── vote bar ── */
.vote-bar-wrap { margin:6px 0; }
.vote-bar-label { font-size:.78rem; color:#E2E8F0; margin-bottom:2px; }
.vote-bar-track { background:#0F172A; border-radius:4px; height:14px; overflow:hidden; }
.vote-bar-fill  { height:100%; border-radius:4px; transition:width .4s; }
.vote-win  { background:linear-gradient(90deg,#4F46E5,#7C3AED); }
.vote-loss { background:#1E3A5F; }

/* ── stat cards ── */
.stat-row { display:flex; gap:12px; flex-wrap:wrap; margin:8px 0 14px 0; }
.stat-card { flex:1; min-width:110px; background:#1E293B;
             border:1px solid #334155; border-radius:10px;
             padding:12px 14px; text-align:center; }
.stat-val  { font-size:1.5rem; font-weight:700; color:#818CF8; }
.stat-lbl  { font-size:.68rem; color:#94A3B8; text-transform:uppercase;
             letter-spacing:.5px; margin-top:2px; }

/* confidence pills */
.pill-high     { background:#065F46; color:#6EE7B7; border-radius:999px; padding:2px 12px; font-weight:700; font-size:.82rem; }
.pill-moderate { background:#78350F; color:#FCD34D; border-radius:999px; padding:2px 12px; font-weight:700; font-size:.82rem; }
.pill-low      { background:#7F1D1D; color:#FCA5A5; border-radius:999px; padding:2px 12px; font-weight:700; font-size:.82rem; }
.pill-standard { background:#1E3A5F; color:#BAE6FD; border-radius:999px; padding:2px 12px; font-weight:700; font-size:.82rem; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_state() -> dict:
    from Agent.reasoning_log import read_state
    return read_state()


ICON_MAP = {
    "query_received":  ("🔎", "icon-query"),
    "tools_available": ("🛠️", "icon-tools"),
    "tool_selected":   ("⚡", "icon-tool"),
    "tool_executed":   ("📦", "icon-tool"),
    "path_sampled":    ("🧠", "icon-path"),
    "parsed_answer":   ("🎯", "icon-answer"),
    "vote_result":     ("🗳️", "icon-vote"),
    "claims_extracted":("📋", "icon-verify"),
    "agreement_score": ("📐", "icon-score"),
    "verification":    ("✅", "icon-verify"),
    "final_answer":    ("🏁", "icon-final"),
    "error":           ("❌", "icon-error"),
    "path_error":      ("⚠️", "icon-error"),
}

STEP_TITLES = {
    "query_received":   "Query Received",
    "tools_available":  "Available Tools",
    "tool_selected":    "Tool Selected by LLM",
    "tool_executed":    "Tool Executed — Result",
    "path_sampled":     "SC Path Sampled",
    "parsed_answer":    "Concise Answer Parsed from Reasoning Chain",
    "vote_result":      "Majority-Vote Aggregation",
    "claims_extracted": "Factual Claims Extracted",
    "agreement_score":  "Pairwise + Vote Agreement Scoring",
    "verification":     "NLI Fact Verification Pass",
    "final_answer":     "Final Answer Committed",
    "error":            "Pipeline Error",
    "path_error":       "Path Sampling Error",
}


def pill(conf: str) -> str:
    cls = {"high": "pill-high", "moderate": "pill-moderate",
           "low": "pill-low", "standard": "pill-standard"}.get(conf, "pill-low")
    return f'<span class="{cls}">{conf.upper()}</span>'


def render_step(step: dict) -> str:
    et = step.get("type", "")
    icon, icon_cls = ICON_MAP.get(et, ("•", "icon-tools"))
    title = STEP_TITLES.get(et, et.replace("_", " ").title())
    ts = step.get("ts", "")[-8:][:8]  # HH:MM:SS from ISO

    body_parts = []

    if et == "query_received":
        q = step.get("query", "")
        mode = step.get("mode", "")
        n = step.get("n_paths", "")
        temp = step.get("temperature", "")
        body_parts.append(f'<div class="step-code">{q}</div>')
        if mode:
            body_parts.append(f'<span style="color:#94A3B8;font-size:.75rem;">Mode: <b>{mode}</b>'
                              + (f' | N={n} | temp={temp}' if n else '') + '</span>')

    elif et == "tools_available":
        tools = step.get("tools", [])
        rows = "".join(
            f'<div style="color:#94A3B8;font-size:.76rem;padding:2px 0;">'
            f'<b style="color:#818CF8;">{t["name"]}</b> — {t["description"][:80]}…</div>'
            for t in tools
        )
        body_parts.append(rows or "<em>none</em>")

    elif et == "tool_selected":
        tool = step.get("tool", "")
        args = step.get("args", {})
        body_parts.append(
            f'<span style="color:#38BDF8;font-weight:700;">{tool}</span>'
            f'<div class="step-code">{args}</div>'
        )

    elif et == "tool_executed":
        tool = step.get("tool", "")
        err = step.get("error")
        if err:
            body_parts.append(f'<span style="color:#F87171;">Error: {err}</span>')
        else:
            rc = step.get("result_count")
            preview = step.get("chunk_previews") or step.get("result_preview", "")
            cnt_str = f'{rc} results' if rc is not None else ""
            chunks = step.get("chunk_previews", [])
            body_parts.append(f'<b style="color:#34D399;">{tool}</b> returned {cnt_str}')
            if chunks:
                chunk_html = "".join(
                    f'<div style="border-left:2px solid #334155;padding-left:8px;margin-top:4px;">'
                    f'<span style="color:#818CF8;font-size:.73rem;">{c["title"]} @ {c["start_ts"]}</span><br>'
                    f'<span style="font-size:.76rem;color:#94A3B8;">{c["text"][:100]}…</span></div>'
                    for c in chunks[:4]
                )
                body_parts.append(chunk_html)

    elif et == "path_sampled":
        pidx = step.get("path_idx", "")
        ntot = step.get("n_total", "")
        preview = step.get("text_preview", "")
        body_parts.append(
            f'<span style="color:#A78BFA;font-weight:700;">Path {pidx} of {ntot}</span>'
            f'<div class="step-code">{preview}{"…" if len(preview)==300 else ""}</div>'
        )

    elif et == "parsed_answer":
        pidx = step.get("path_idx", "")
        ans = step.get("concise_answer", "")
        preview = step.get("reasoning_preview", "")
        body_parts.append(
            f'<span style="color:#94A3B8;font-size:.76rem;">Path {pidx} reasoning excerpt:</span>'
            f'<div class="step-code" style="color:#94A3B8;">{preview}…</div>'
            f'<div style="margin-top:8px;">'
            f'<span style="color:#94A3B8;font-size:.76rem;">→ Parsed concise answer:</span> '
            f'<span style="color:#34D399;font-weight:700;font-size:.9rem;">"{ans}"</span></div>'
        )

    elif et == "vote_result":
        breakdown = step.get("vote_breakdown", [])
        winner = step.get("winner", "")
        win_count = step.get("win_count", 0)
        n_cands = step.get("n_candidates", 1)
        winning_path = step.get("winning_path", 1)

        vote_rows = ""
        for vb in breakdown:
            pa = vb.get("parsed_answer", "")
            votes = vb.get("votes", 0)
            path = vb.get("path", "")
            pct = int(votes / max(n_cands, 1) * 100)
            is_win = (pa == winner)
            bar_cls = "vote-win" if is_win else "vote-loss"
            vote_rows += (
                f'<div class="vote-bar-wrap">'
                f'<div class="vote-bar-label">'
                f'Path {path}: <b style="color:{"#34D399" if is_win else "#94A3B8"}">"{pa}"</b>'
                f' — {votes}/{n_cands} votes</div>'
                f'<div class="vote-bar-track">'
                f'<div class="vote-bar-fill {bar_cls}" style="width:{pct}%"></div></div></div>'
            )

        body_parts.append(vote_rows)
        body_parts.append(
            f'<div style="margin-top:8px;">'
            f'<span style="color:#94A3B8;font-size:.76rem;">Winning answer (from Path {winning_path}):</span> '
            f'<span style="color:#F472B6;font-weight:700;font-size:.92rem;">"{winner}"</span>'
            f' <span style="color:#94A3B8;font-size:.76rem;">{win_count}/{n_cands} paths</span></div>'
        )

    elif et == "claims_extracted":
        pidx = step.get("path_idx", "")
        claims = step.get("claims", [])
        cl_html = "".join(f'<div class="step-claims">• {c}</div>' for c in claims[:8])
        body_parts.append(
            f'<span style="color:#A78BFA;font-size:.76rem;">Path {pidx} — {len(claims)} claims</span>'
            + cl_html
        )

    elif et == "agreement_score":
        pw = step.get("pairwise", 0)
        vr = step.get("vote_ratio", 0)
        co = step.get("combined", 0)
        details = step.get("pairwise_details", [])
        pairs_html = " &nbsp;|&nbsp; ".join(
            f'<span style="color:#94A3B8;">P{d["path_a"]}↔P{d["path_b"]}: '
            f'<b style="color:#818CF8;">{d["jaccard"]:.2f}</b></span>'
            for d in details
        )
        bar_w = int(co * 100)
        body_parts.append(f"""
        <div class="stat-row" style="margin:4px 0 8px 0;">
          <div class="stat-card"><div class="stat-val">{pw:.2f}</div><div class="stat-lbl">Pairwise Jaccard</div></div>
          <div class="stat-card"><div class="stat-val">{vr:.2f}</div><div class="stat-lbl">Vote Ratio</div></div>
          <div class="stat-card"><div class="stat-val">{co:.2f}</div><div class="stat-lbl">Combined Score S</div></div>
        </div>
        <div style="font-size:.75rem;color:#94A3B8;margin-bottom:4px;">Pairwise breakdown: {pairs_html or "N/A"}</div>
        <div style="background:#0F172A;border-radius:4px;height:16px;overflow:hidden;margin-top:6px;">
          <div style="width:{bar_w}%;height:100%;background:linear-gradient(90deg,#4F46E5,#7C3AED);border-radius:4px;transition:width .4s;"></div>
        </div>
        """)

    elif et == "verification":
        verified = step.get("verified_claims", [])
        dropped = step.get("dropped_claims", [])
        fs = step.get("faithfulness_score", 0.0)
        v_html = "".join(f'<div style="color:#34D399;font-size:.76rem;">✓ {c}</div>' for c in verified[:5])
        d_html = "".join(f'<div style="color:#F87171;font-size:.76rem;">✗ {c}</div>' for c in dropped[:3])
        body_parts.append(
            f'<span style="color:#94A3B8;font-size:.76rem;">Faithfulness score: <b style="color:#818CF8;">{fs:.2f}</b></span>'
            + v_html + d_html
        )

    elif et == "final_answer":
        conf = step.get("confidence", "")
        score = step.get("combined_score")
        text = step.get("text_preview", "")
        win = step.get("winning_concise", "")
        score_str = f"{score:.2f}" if score is not None else "—"
        body_parts.append(
            f'{pill(conf)} &nbsp; Score: <b>{score_str}</b>'
            + (f' &nbsp; Majority answer: <b style="color:#34D399;">"{win}"</b>' if win else "")
            + f'<div class="step-code" style="color:#E2E8F0;margin-top:6px;">{text}{"…" if len(text)==400 else ""}</div>'
        )

    elif et in ("error", "path_error"):
        body_parts.append(f'<span style="color:#F87171;">{step.get("message") or step.get("error","")}</span>')

    body_html = "\n".join(body_parts) or f'<span style="color:#64748B;font-size:.78rem;">{step}</span>'

    return f"""
    <div class="step">
      <div class="step-icon {icon_cls}">{icon}</div>
      <div class="step-body">
        <div class="step-title">{title}</div>
        <div class="step-meta">Step {step.get("step","?")} &nbsp;·&nbsp; {ts} UTC</div>
        <div class="step-text">{body_html}</div>
      </div>
    </div>
    """


def make_curve(sc_runs: list[dict], latest_score: float | None, latest_n: int) -> plt.Figure:
    """Accuracy vs Cost curve — always plotted from SC run history."""
    ns   = [1,    2,    3,    4,    5,    6,    7   ]
    accs = [0.60, 0.72, 0.81, 0.86, 0.89, 0.91, 0.93]

    fig, ax = plt.subplots(figsize=(7, 4.0))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    # Expected baseline
    ax.plot(ns, accs, marker="o", markersize=5, linewidth=2,
            color="#818CF8", label="Expected SC curve (literature)", alpha=0.8)

    # Actual run history
    if sc_runs:
        xs = [r["n"] for r in sc_runs]
        ys = [r["score"] for r in sc_runs]
        ax.scatter(xs, ys, color="#38BDF8", s=55, zorder=4, alpha=0.8, label="Past queries")

    # Latest point
    if latest_score is not None and latest_score > 0:
        ax.scatter([latest_n], [latest_score], color="#F472B6", s=140, zorder=5,
                   label=f"Latest (N={latest_n}, S={latest_score:.2f})")
        ax.annotate(f"S={latest_score:.2f}",
                    (latest_n, latest_score),
                    textcoords="offset points", xytext=(7, 6),
                    color="#F472B6", fontsize=9, fontweight="bold")

    ax.set_title("Accuracy vs. Cost — Self-Consistency Sampling", color="#E2E8F0",
                 fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Cost  (N paths sampled per query)", color="#94A3B8", fontsize=9)
    ax.set_ylabel("Combined Consensus Score S\n(pairwise Jaccard + vote ratio)", color="#94A3B8", fontsize=9)
    ax.tick_params(colors="#94A3B8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.set_xlim(0.5, 7.5)
    ax.set_ylim(0.35, 1.05)
    ax.grid(True, linestyle="--", color="#1E3A5F", alpha=0.6)
    ax.legend(fontsize=8, facecolor="#1E293B", labelcolor="#E2E8F0",
              edgecolor="#334155", framealpha=0.9)
    plt.tight_layout()
    return fig


# ── Sidebar controls ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Agent Monitor")
    st.markdown("""
    <div style="background:#1E293B;border:1px solid #334155;border-radius:10px;padding:12px 14px;font-size:.82rem;color:#94A3B8;line-height:1.6;">
    <b style="color:#E2E8F0;">This is a read-only dashboard.</b><br>
    Send queries from the <b style="color:#818CF8;">React frontend</b>.<br><br>
    The agent writes reasoning events here in real-time as it:<br>
    • Selects &amp; executes tools<br>
    • Samples N reasoning paths<br>
    • Parses concise answers<br>
    • Runs majority-vote aggregation<br>
    • Verifies claims (NLI pass)<br>
    • Commits final answer
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    auto_refresh = st.toggle("🔄 Auto-Refresh (3 s)", value=True)
    refresh_interval = st.slider("Refresh interval (s)", 1, 10, 3, key="refresh_s")

    if st.button("🧹 Clear State File", use_container_width=True):
        from Agent.reasoning_log import clear_state
        clear_state()
        st.rerun()

    st.markdown("---")
    st.markdown("**Quick start:**")
    st.code("python run.py", language="bash")
    st.code("cd Frontend && npm run dev", language="bash")

# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🔍 Podcast & Research Paper Agent — Live Reasoning Monitor</h1>
  <p>Read-only · Auto-refreshing · Shows every reasoning step, tool call, SC path, vote, and final answer in real-time</p>
</div>
""", unsafe_allow_html=True)

# ── Load state ────────────────────────────────────────────────────────────────
state = load_state()
status   = state.get("status", "idle")
query    = state.get("query", "")
steps    = state.get("steps", [])
sc_runs  = state.get("sc_runs", [])

# ── Status bar ────────────────────────────────────────────────────────────────
badge_cls = {"idle": "badge-idle", "reasoning": "badge-reasoning",
             "done": "badge-done", "error": "badge-error"}.get(status, "badge-idle")
status_icons = {"idle": "⏸ IDLE", "reasoning": "⚡ REASONING…", "done": "✅ DONE", "error": "❌ ERROR"}

st.markdown(f"""
<div style="display:flex;align-items:center;gap:16px;margin-bottom:18px;">
  <span class="badge {badge_cls}">{status_icons.get(status, status.upper())}</span>
  <span style="color:#E2E8F0;font-size:.95rem;font-weight:600;">{query or "Waiting for query from React frontend…"}</span>
</div>
""", unsafe_allow_html=True)

# ── Summary stat cards (shown after a run) ────────────────────────────────────
final_step   = next((s for s in reversed(steps) if s["type"] == "final_answer"), None)
score_step   = next((s for s in reversed(steps) if s["type"] == "agreement_score"), None)
vote_step    = next((s for s in reversed(steps) if s["type"] == "vote_result"), None)
tool_steps   = [s for s in steps if s["type"] == "tool_selected"]
path_steps   = [s for s in steps if s["type"] == "path_sampled"]

if final_step or score_step:
    combined = score_step.get("combined", 0.0) if score_step else 0.0
    conf = final_step.get("confidence", "—") if final_step else "—"
    win_ans = (vote_step or {}).get("winner", "—")
    win_cnt = (vote_step or {}).get("win_count", "—")
    n_cands = (vote_step or {}).get("n_candidates", "—")

    st.markdown(f"""
    <div class="stat-row">
      <div class="stat-card"><div class="stat-val">{combined:.2f}</div><div class="stat-lbl">Consensus S</div></div>
      <div class="stat-card"><div class="stat-val">{pill(conf)}</div><div class="stat-lbl">Confidence</div></div>
      <div class="stat-card"><div class="stat-val">{len(path_steps)}</div><div class="stat-lbl">SC Paths Sampled</div></div>
      <div class="stat-card"><div class="stat-val">{len(tool_steps)}</div><div class="stat-lbl">Tools Called</div></div>
      <div class="stat-card"><div class="stat-val" style="font-size:1rem;word-break:break-all;">{win_ans[:20] if isinstance(win_ans,str) else win_ans}</div><div class="stat-lbl">Majority Answer</div></div>
      <div class="stat-card"><div class="stat-val">{win_cnt}/{n_cands}</div><div class="stat-lbl">Vote Majority</div></div>
    </div>
    """, unsafe_allow_html=True)

# ── Main area: two columns ────────────────────────────────────────────────────
col_trace, col_curve = st.columns([3, 2], gap="large")

with col_trace:
    st.markdown("### 🧠 Step-by-Step Reasoning Trace")
    if not steps:
        st.markdown("""
        <div style="text-align:center;padding:60px 0;color:#475569;">
          <div style="font-size:3rem;">⏳</div>
          <div style="font-size:1rem;font-weight:600;margin-top:8px;">Waiting for the next query…</div>
          <div style="font-size:.85rem;margin-top:4px;">Ask something from the React frontend at <code>localhost:5173</code></div>
        </div>""", unsafe_allow_html=True)
    else:
        html = "\n".join(render_step(s) for s in steps)
        st.markdown(html, unsafe_allow_html=True)

with col_curve:
    st.markdown("### 📈 Accuracy vs. Cost Curve")

    latest_score = score_step.get("combined") if score_step else None
    latest_n     = len(path_steps) or (sc_runs[-1]["n"] if sc_runs else 3)
    fig = make_curve(sc_runs, latest_score, latest_n)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # Run history table
    if sc_runs:
        st.markdown("#### Session Run History")
        rows = [{"#": i+1, "Query": r["query"][:40]+"…" if len(r["query"])>40 else r["query"],
                 "N": r["n"], "Score": f"{r['score']:.2f}", "Confidence": r["confidence"].upper()}
                for i, r in enumerate(reversed(sc_runs[-20:]))]
        st.dataframe(rows, use_container_width=True, hide_index=True)

    # Interpretation legend
    st.markdown("""
    <div style="background:#0F172A;border:1px solid #1E3A5F;border-radius:10px;padding:12px 14px;font-size:.78rem;color:#64748B;margin-top:8px;">
    <b style="color:#818CF8;">How to read the curve</b><br><br>
    <b style="color:#818CF8;">Indigo line</b> — Expected consensus accuracy<br>
    <b style="color:#38BDF8;">Blue dots</b> — Your past queries this session<br>
    <b style="color:#F472B6;">Pink dot</b> — Latest query result<br>
    <b>X-axis</b> — Cost: each N is one extra LLM call<br>
    <b>Y-axis</b> — Combined score = 50% pairwise Jaccard + 50% vote ratio<br><br>
    Sweet spot: N=3 gives ~81% consensus at 3× base cost.
    </div>
    """, unsafe_allow_html=True)

# ── Auto-refresh ──────────────────────────────────────────────────────────────
if auto_refresh and status in ("idle", "reasoning"):
    time.sleep(refresh_interval)
    st.rerun()
elif auto_refresh and status == "reasoning":
    time.sleep(1)
    st.rerun()
