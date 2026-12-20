"""Deterministic, context-grounded policy answering for Part D."""

import re
from src.rag import retrieve, PROCESSED_DIR

MIN_SCORE = 0.15


def build_prompt(query, chunks, history=None):
    """Build a structured prompt with policy evidence and answer constraints."""
    context_parts = []

    if history:
        for item in history:
            context_parts.append(f"[MEMORY]\n{item}")

    for chunk in chunks:
        source = chunk.get("policy_id") or "MEMORY"
        context_parts.append(f"[{source}]\n{chunk['text']}")

    context = "\n\n".join(context_parts) if context_parts else "No evidence available."

    return f"""Goal:
Answer the user's question using the supplied policy evidence.

Context:
{context}

Constraint:
- Answer only using the supplied context.
- Do not invent rules, amounts, timelines, or exceptions.
- Cite the relevant policy ID in square brackets.
- If the context does not contain the answer, state that no policy was found.
- Keep the answer under 80 words.

Format:
Answer: <concise answer>
Source: [Pxx]

Example 1:
Question: My UPI refund was approved. How long will it take?
Context: [P02] UPI refunds take 2-3 business days after approval.
Answer: An approved UPI refund takes 2-3 business days. [P02]

Example 2:
Question: What is the capital of Australia?
Context: No relevant policy evidence.
Answer: No policy found for this question.

User question:
{query}
"""


def mock_llm(prompt):
    """Extract a deterministic answer from the first policy context."""
    context_match = re.search(
        r"Context:\s*\n(.*?)\n\nConstraint:",
        prompt,
        flags=re.DOTALL
    )

    if not context_match:
        return "No policy found for this question."

    context = context_match.group(1)

    policy_match = re.search(
        r"\[(P\d{2}|MEMORY)\]\s*\n(.*)",
        context,
        flags=re.DOTALL
    )

    if not policy_match:
        return "No policy found for this question."

    policy_id = policy_match.group(1)
    evidence = policy_match.group(2)

    # Remove Markdown headings and empty lines.
    lines = [
        line.strip()
        for line in evidence.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    evidence = " ".join(lines)

    if not evidence:
        return "No policy found for this question."

    sentences = re.split(r"(?<=[.!?])\s+", evidence)
    answer_text = sentences[0].strip()

    if not answer_text:
        return "No policy found for this question."

    return f"{answer_text} [{policy_id}]"


def answer(query, min_score=None):
    """Retrieve policy evidence and answer when its similarity passes threshold."""
    threshold = MIN_SCORE if min_score is None else min_score

    results = retrieve(
        query,
        k=3,
        store=PROCESSED_DIR / "section_chunk_store.jsonl"
    )

    if not results or results[0]["score"] < threshold:
        return {
            "answer": "No policy found for this question.",
            "top_score": results[0]["score"] if results else None,
            "source": None,
            "retrieved": results
        }

    selected = results[:1]
    prompt = build_prompt(query, selected)
    response = mock_llm(prompt)

    return {
        "answer": response,
        "top_score": results[0]["score"],
        "source": results[0].get("policy_id"),
        "retrieved": results
    }
