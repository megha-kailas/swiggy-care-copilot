
import re

from src.tools import (
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy,
)
from src.llm import build_prompt, mock_llm


ORDER_PATTERN = re.compile(r"\bORD\d{6}\b", re.IGNORECASE)

MALFORMED_ORDER_PATTERN = re.compile(
    r"\bORD(?=[A-Z0-9]*\d)[A-Z0-9]+\b",
    re.IGNORECASE
)


def _is_delay_question(message):
    """Identify late-delivery and compensation-related questions."""
    keywords = [
        "late", "delay", "delayed", "compensation",
        "compensate", "delivery time", "very late",
        "after waiting"
    ]
    return any(word in message.lower() for word in keywords)


def _is_policy_question(message):
    """Identify questions that require policy retrieval."""
    keywords = [
        "refund", "upi", "payment", "promo", "coupon",
        "code", "mobile number", "registered number",
        "gold", "free delivery", "cancellation", "cancel",
        "cod", "cash on delivery", "app", "freeze",
        "freezing", "crash", "escalation", "complaint",
        "policy", "timeline"
    ]
    return any(word in message.lower() for word in keywords)


def _is_memory_question(message):
    """Identify questions about previous conversation details."""
    keywords = [
        "remember", "remind me", "my name", "which order",
        "what did i ask", "what did i say", "earlier",
        "previously", "last time"
    ]
    return any(word in message.lower() for word in keywords)


def _memory_chunks(session, message):
    """Build evidence from key facts and recalled conversation turns."""
    chunks = []
    recalled = []

    facts = getattr(session, "key_facts", {})
    fact_text = []

    if facts.get("customer_name"):
        fact_text.append(f"Customer name: {facts['customer_name']}.")

    if facts.get("city"):
        fact_text.append(f"Customer city: {facts['city']}.")

    if facts.get("last_order_id"):
        fact_text.append(
            f"Most recently mentioned order ID: {facts['last_order_id']}."
        )

    if fact_text:
        chunks.append({
            "chunk_id": "MEMORY_FACTS",
            "policy_id": "MEMORY",
            "text": " ".join(fact_text),
            "score": 1.0
        })

    try:
        recalled = session.recall(message, k=2)
    except (AttributeError, TypeError):
        recalled = []

    for item in recalled:
        chunks.append({
            "chunk_id": f"MEMORY_TURN_{item.get('turn', 0)}",
            "policy_id": "MEMORY",
            "text": (
                f"Previous conversation turn {item.get('turn')}: "
                f"{item.get('text', '')}"
            ),
            "score": item.get("score", 0.0)
        })

    return chunks, recalled


def _tool_evidence(tool_name, result):
    """Convert tool results into readable prompt evidence."""
    if not isinstance(result, dict) or "error" in result:
        return None

    if tool_name == "get_order_details":
        text = (
            f"Order {result.get('order_id')} was placed in "
            f"{result.get('city')}. Payment mode: "
            f"{result.get('payment_mode')}. Promised delivery time: "
            f"{result.get('promised_delivery_min')} minutes. "
            f"Actual delivery time: "
            f"{result.get('actual_delivery_min')} minutes. "
            f"Delivery delay: {result.get('delay_min')} minutes. "
            f"Order value: INR {result.get('order_value_inr')}. "
            f"Membership: {result.get('membership_level')}."
        )
        return {
            "chunk_id": "ORDER_DETAILS",
            "policy_id": "MEMORY",
            "text": text,
            "score": 1.0
        }

    if tool_name == "check_delay_compensation":
        text = (
            f"Under policy P01, order {result.get('order_id')} "
            f"was delayed by {result.get('delay_min')} minutes "
            f"and qualifies for INR "
            f"{result.get('compensation_inr')} compensation."
        )
        return {
            "chunk_id": "COMPENSATION_RESULT",
            "policy_id": result.get("policy_id", "P01"),
            "text": text,
            "score": 1.0
        }

    if tool_name == "predict_refund_risk":
        text = (
            f"Refund risk probability: {result.get('probability')}. "
            f"Risk threshold: {result.get('threshold')}. "
            f"High refund risk: {result.get('high_refund_risk')}."
        )
        return {
            "chunk_id": "REFUND_RISK",
            "policy_id": "MEMORY",
            "text": text,
            "score": 1.0
        }

    return None


def run_agent(message, session):
    """Run the Perceive, Reason, Act, and Observe stages."""
    trace = []

    def record(thought, action, action_input, observation):
        trace.append({
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "observation": observation
        })

    # 1. PERCEIVE
    if not isinstance(message, str) or not message.strip():
        answer = "Please enter a message so I can help you."
        record(
            "The message is empty.",
            "refuse",
            {},
            "No tools called."
        )
        return {"answer": answer, "trace": trace}

    message = message.strip()

    order_ids = ORDER_PATTERN.findall(message)
    order_id = order_ids[0].upper() if order_ids else None

    malformed_match = MALFORMED_ORDER_PATTERN.search(message)

    if malformed_match and not re.fullmatch(
        r"ORD\d{6}",
        malformed_match.group(0),
        re.IGNORECASE
    ):
        answer = (
            "That order ID doesn't appear to be valid. "
            "Please provide an ID in the format ORD followed by six digits."
        )
        record(
            "The order ID format is invalid.",
            "refuse",
            {"order_id": malformed_match.group(0)},
            "Rejected without calling tools."
        )
        session.add_turn(message, answer)
        return {"answer": answer, "trace": trace}

    # 2. REASON
    remembered_order = session.key_facts.get("last_order_id")

    delay_question = _is_delay_question(message)
    policy_question = _is_policy_question(message)
    memory_question = _is_memory_question(message)

    effective_order_id = order_id

    if (
        effective_order_id is None
        and remembered_order
        and delay_question
    ):
        effective_order_id = remembered_order

    actions = []

    if effective_order_id:
        actions.append("get_order_details")

        if delay_question:
            actions.append("check_delay_compensation")

        if order_id:
            actions.append("predict_refund_risk")

    if policy_question:
        actions.append("search_policy")

    if not actions and not memory_question:
        answer = (
            "Could you share a little more detail about your order "
            "or the policy question?"
        )
        record(
            "No order or policy intent was identified.",
            "clarify",
            {},
            "No tools called."
        )
        session.add_turn(message, answer)
        return {"answer": answer, "trace": trace}

    record(
        "Select tools using the order ID, policy intent, and memory intent.",
        "plan",
        {
            "order_id": effective_order_id,
            "actions": actions,
            "memory_question": memory_question
        },
        "Routing plan created."
    )

    # 3. ACT
    observations = []
    policy_chunks = []
    order_error = False

    for action in actions:
        if action == "get_order_details":
            result = get_order_details(effective_order_id)

        elif action == "check_delay_compensation":
            result = check_delay_compensation(effective_order_id)

        elif action == "predict_refund_risk":
            result = predict_refund_risk(effective_order_id)

        elif action == "search_policy":
            result = search_policy(message)
            if "error" not in result:
                policy_chunks = result.get("results", [])

        else:
            result = {"error": "Unknown tool."}

        observations.append({
            "tool": action,
            "result": result
        })

        record(
            f"Execute {action} to obtain evidence.",
            action,
            (
                {"order_id": effective_order_id}
                if action != "search_policy"
                else {"query": message}
            ),
            result
        )

        if action == "get_order_details" and "error" in result:
            order_error = True
            break

    # 4. OBSERVE
    recalled = []

    if order_error:
        answer = (
            "I couldn't find that order. Please check the order ID "
            "and share the correct six-digit order number."
        )

    else:
        memory_chunks, recalled = _memory_chunks(session, message)

        tool_chunks = []

        for item in observations:
            evidence = _tool_evidence(
                item["tool"],
                item["result"]
            )
            if evidence:
                tool_chunks.append(evidence)

        if policy_chunks:
            chunks = policy_chunks + tool_chunks + memory_chunks

        elif delay_question:
            compensation_chunks = [
                c for c in tool_chunks if c["policy_id"] == "P01"
            ]
            other_chunks = [
                c for c in tool_chunks if c["policy_id"] != "P01"
            ]
            chunks = compensation_chunks + other_chunks + memory_chunks

        elif memory_question:
            chunks = memory_chunks + tool_chunks

        else:
            chunks = tool_chunks + memory_chunks

        if chunks:
            prompt = build_prompt(
                query=message,
                chunks=chunks,
                history=session.history_for_prompt()
            )
            answer = mock_llm(prompt)
        else:
            answer = "No policy found for this question."

        # Give explicit answers to direct memory questions.
        if memory_question:
            lower = message.lower()
            facts = session.key_facts

            if "name" in lower or "which order" in lower:
                name = facts.get("customer_name")
                remembered_id = facts.get("last_order_id")

                if name and remembered_id:
                    answer = (
                        f"Your name is {name}, and the order you "
                        f"complained about was {remembered_id}. [MEMORY]"
                    )
                elif name:
                    answer = f"Your name is {name}. [MEMORY]"
                elif remembered_id:
                    answer = (
                        f"The order you mentioned was "
                        f"{remembered_id}. [MEMORY]"
                    )

            elif "what did i ask" in lower or "earlier" in lower:
                if recalled:
                    best = recalled[0]
                    answer = (
                        f"In turn {best['turn']}, you said: "
                        f"'{best['text']}' "
                        f"(similarity {best['score']:.4f}). [MEMORY]"
                    )

        # Explicit compensation response avoids truncation by mock_llm.
        if delay_question:
            compensation_result = next(
                (
                    item["result"]
                    for item in observations
                    if item["tool"] == "check_delay_compensation"
                    and "error" not in item["result"]
                ),
                None
            )

            if compensation_result:
                delay = compensation_result["delay_min"]
                amount = compensation_result["compensation_inr"]
                order = compensation_result["order_id"]

                answer = (
                    f"Order {order} was delayed by {delay} minutes. "
                    f"You qualify for INR {amount} compensation "
                    f"under policy P01."
                )

    record(
        "Generate the response using retrieved policy, tool, and memory evidence.",
        "observe",
        {"evidence_count": len(policy_chunks) + len(observations)},
        {
            "answer": answer,
            "recalled_turns": [
                {
                    "turn": item["turn"],
                    "score": item["score"]
                }
                for item in recalled
            ]
        }
    )

    session.add_turn(message, answer)

    return {
        "answer": answer,
        "trace": trace
    }
