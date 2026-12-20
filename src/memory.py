"""Conversation and vector memory for the Swiggy Care Copilot agent."""

import re

from src.text import sentence_embeddings
from src.rag import cosine_sim


MAX_CONTEXT_TOKENS = 150


class Memory:
    """Store conversation history, key facts, and searchable user turns."""

    def __init__(self):
        self.buffer = []
        self.key_facts = {}
        self.vector_memory = []
        self.turn_number = 0

    @staticmethod
    def _token_count(text):
        """Approximate token count using whitespace-separated words."""
        return len(str(text).split())

    @staticmethod
    def _format_entry(item):
        """Render a history entry with its role and turn number."""
        return (
            f"{item['role'].upper()} (turn {item['turn']}): "
            f"{item['text']}"
        )

    def update_key_facts(self, user_text):
        """Extract customer name, city, and most recent order ID."""
        text = str(user_text)

        name_match = re.search(
            r"\b(?:I am|My name is)\s+([A-Z][a-z]+)\b",
            text,
            flags=re.IGNORECASE
        )
        if name_match:
            self.key_facts["customer_name"] = name_match.group(1)

        city_match = re.search(
            r"\bfrom\s+([A-Z][a-z]+)\b",
            text,
            flags=re.IGNORECASE
        )
        if city_match:
            self.key_facts["city"] = city_match.group(1)

        order_match = re.search(r"\bORD\d+\b", text, flags=re.IGNORECASE)
        if order_match:
            self.key_facts["last_order_id"] = order_match.group(0).upper()

    def add_turn(self, user_text, assistant_text):
        """Store both conversation messages and embed the user turn."""
        self.turn_number += 1
        self.update_key_facts(user_text)

        self.buffer.append({
            "role": "user",
            "text": str(user_text),
            "turn": self.turn_number
        })

        self.buffer.append({
            "role": "assistant",
            "text": str(assistant_text),
            "turn": self.turn_number
        })

        vector = sentence_embeddings([str(user_text)])[0]

        self.vector_memory.append({
            "turn": self.turn_number,
            "text": str(user_text),
            "vector": vector
        })

    def history_for_prompt(self):
        """
        Return the newest rendered history entries within 150 tokens.

        Token counting includes role and turn labels. Older entries remain
        stored in the full conversation buffer and vector memory.
        """
        selected = []
        token_total = 0

        for item in reversed(self.buffer):
            rendered = self._format_entry(item)
            entry_tokens = self._token_count(rendered)

            if token_total + entry_tokens > MAX_CONTEXT_TOKENS:
                break

            selected.append(rendered)
            token_total += entry_tokens

        selected.reverse()
        return selected

    def buffer_token_count(self):
        """Return the actual token count of the rendered prompt history."""
        return sum(
            self._token_count(entry)
            for entry in self.history_for_prompt()
        )

    def recall(self, query, k=2):
        """Return the top-k semantically similar user turns."""
        if not query or not str(query).strip():
            return []

        if k <= 0:
            raise ValueError("k must be positive.")

        if not self.vector_memory:
            return []

        query_vector = sentence_embeddings([str(query)])[0]
        results = []

        for item in self.vector_memory:
            score = cosine_sim(query_vector, item["vector"])

            results.append({
                "turn": item["turn"],
                "text": item["text"],
                "score": float(score)
            })

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:min(k, len(results))]
