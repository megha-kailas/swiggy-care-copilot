# Part E: Tool-Using Care Agent and Memory Evaluation

## 1. Implementation Overview

The care agent follows four stages:

1. **Perceive:** Reads the user message, extracts order IDs, and identifies the intent.
2. **Reason:** Validates the order ID and selects tools based on order, delay, policy, and memory intent.
3. **Act:** Executes the selected Python tools and records their outputs.
4. **Observe:** Combines tool evidence, retrieved policy chunks, and memory context to produce a response.

Each trace entry records thought, action, action input, and observation.

## 2. Implemented Tools

| Tool | Purpose |
|---|---|
| get_order_details | Retrieves order information from cleaned order data |
| check_delay_compensation | Applies policy P01 compensation thresholds |
| predict_refund_risk | Predicts refund risk using model v2 |
| search_policy | Retrieves the top three relevant policy chunks |

All tools return structured dictionaries. Malformed and unknown order IDs return errors instead of causing application failures.

## 3. Compensation Logic

Policy P01 is applied as follows:

| Delivery delay | Compensation |
|---|---:|
| 60 minutes or more | INR 100 |
| 30–59 minutes | INR 50 |
| Less than 30 minutes | INR 0 |

## 4. Conversation and Memory Design

The Memory class maintains:

- A conversation buffer containing user and assistant messages.
- Key facts containing customer name, city, and most recent order ID.
- Vector memory containing sentence embeddings of user turns.
- Semantic recall using cosine similarity.
- A bounded prompt history of at most 150 whitespace-separated tokens.

The full conversation and vector memory are retained. Only older entries are excluded from the prompt-history view when the token budget is exceeded.

The 12-turn scripted conversation successfully demonstrated:
- Turn 1: Stored customer name Aarav and city Pune.
- Turn 2: Identified order ORD000266.
- Turn 3: Recalled the order and returned INR 100 compensation for a 104-minute delay.
- Turns 4–10: Answered policy questions using retrieved policy evidence.
- Turn 11: Recalled Aarav and ORD000266 using key facts.
- Turn 12: Retrieved the earlier mobile-number question from turn 6 using vector memory, with similarity 0.5735.

### Memory-window evaluation

| Measure | Result |
|---|---:|
| Full conversation entries | 24 |
| Vector memory entries | 12 |
| Prompt-history tokens | 147 |
| Maximum allowed tokens | 150 |
| Oldest turn retained in prompt view | Turn 8 |
| Key facts retained | Yes |
| Earlier turn 6 recalled | Yes |

The bounded history was also connected to build_prompt(), so the recent conversation is supplied to the response-generation prompt.

## 5. Scenario Evaluation

Eight independent scenarios were executed using fresh Memory sessions.

| Scenario | Order ID | Expected delay | Expected compensation | Result |
|---|---|---:|---:|---|
| S1 | ORD000266 | 104 | INR 100 | Pass |
| S2 | ORD000047 | 58 | INR 50 | Pass |
| S3 | ORD000009 | 30 | INR 50 | Pass |
| S4 | ORD000001 | 29 | INR 0 | Pass |
| S5 | ORD000002 | 8 | INR 0 | Pass |
| S6 | ORD999999 | Not found | Not applicable | Pass |
| S7 | ORD00026 | Invalid format | Not applicable | Pass |
| S8 | No order ID | Not applicable | Policy P02 retrieved | Pass |

### Tool-routing observations

- S1–S5 called get_order_details, check_delay_compensation, and predict_refund_risk.
- S6 called get_order_details exactly once and politely refused the unknown order.
- S7 rejected the malformed order ID without calling tools.
- S8 called search_policy and retrieved P02 among the top three results.

**Overall scenario result: 8/8 passed.**

## 6. Limitations

- The project uses synthetic order and ticket data.
- The language model response component is a deterministic mock implementation, not a live generative LLM.
- Semantic retrieval can return a related but incorrect policy for ambiguous questions.
- Vector recall uses semantic similarity and may retrieve related rather than exact historical turns.
- The memory implementation is in-process and does not persist sessions across application restarts.
- The agent should be treated as a support assistant; high-impact refund decisions require human review.

## 7. Conclusion

The Part E implementation demonstrates structured tool execution, policy-grounded responses, order-based compensation calculations, refund-risk prediction, conversation memory, key-fact extraction, and semantic recall. All eight required scenario tests passed, and the 12-turn conversation demonstrated successful memory retrieval within the 150-token prompt-history budget.
