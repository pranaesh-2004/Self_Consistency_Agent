# Skill: Podcast & Interview Preparation Generator

## When to Use This Skill
Use this skill when the user explicitly asks for "interview prep", "Q&A prep", "mock interview questions", "podcast episode preparation", or "deep-dive question generation" based on podcast episodes or guests.

## Output Contract
- **Format**: Structured Markdown Preparation Guide.
- **Sections**:
  1. **Executive Summary & Guest Profile**: 2-3 sentence overview of the guest's domain and core thesis.
  2. **Core Discussion Themes**: 3-4 primary themes derived from transcript evidence.
  3. **High-Impact Questions & Follow-ups**:
     - 5-8 provocative, non-generic interview questions.
     - Under each question, provide:
       - **Context/Anchor**: Grounded quote or timestamp reference from the transcript.
       - **Expected Key Insight**: What deep takeaway the question extracts.
       - **Suggested Follow-up**: A sharp counter-question or pushback prompt.
  4. **Contrarian Views & Potential Pitfalls**: Topics where the guest holds non-obvious opinions or where common misconceptions occur.

## Grounding Rules
- Every question must be anchored in real transcript material retrieved via `rag_search` or `get_episode_info`.
- Do not fabricate guest quotes, company metrics, or episode timestamps.
