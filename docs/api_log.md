# API Request and Response Log

## Start command

```bash
cd /content/swiggy-care-copilot
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The API was tested locally using HTTP requests.

## Health check

```json
{
  "status": "healthy",
  "model_version": "v2"
}
```

## POST endpoint test records

The following are the captured request/response pairs. Response times are measured in milliseconds.

### Test 1: `POST /predict-risk` — invalid

- HTTP status: **422**
- Response time: **9.054 ms**

**Request**

```json
{
  "customer_id": ""
}
```

**Response**

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_date"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_hour"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "cuisine_category"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "membership_level"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "weather"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "delivery_distance_km"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "promised_eta_min"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "actual_delivery_min"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "restaurant_rating"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_age"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_tenure_days"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "orders_last_90d"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "avg_order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": ""
      }
    }
  ]
}
```

### Test 2: `POST /predict-risk` — valid

- HTTP status: **200**
- Response time: **81.564 ms**

**Request**

```json
{
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766
}
```

**Response**

```json
{
  "customer_id": "C0878",
  "refund_risk_probability": 0.22666297852993011,
  "risk_threshold": 0.2,
  "predicted_risky": true,
  "model_version": "v2"
}
```

### Test 3: `POST /predict-risk` — invalid_extra

- HTTP status: **422**
- Response time: **6.093 ms**

**Request**

```json
{
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "extra_field": "not_allowed"
}
```

**Response**

```json
{
  "detail": [
    {
      "type": "extra_forbidden",
      "loc": [
        "body",
        "extra_field"
      ],
      "msg": "Extra inputs are not permitted",
      "input": "not_allowed"
    }
  ]
}
```

### Test 4: `POST /triage` — valid

- HTTP status: **200**
- Response time: **40.739 ms**

**Request**

```json
{
  "ticket_text": "My order has not arrived and it is late"
}
```

**Response**

```json
{
  "category": "late_delivery",
  "confidence": 0.9122777930758076
}
```

### Test 5: `POST /triage` — invalid

- HTTP status: **422**
- Response time: **12.108 ms**

**Request**

```json
{
  "ticket_text": "x"
}
```

**Response**

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "String should have at least 3 characters",
      "input": "x",
      "ctx": {
        "min_length": 3
      }
    }
  ]
}
```

### Test 6: `POST /triage` — valid_2

- HTTP status: **200**
- Response time: **30.934 ms**

**Request**

```json
{
  "ticket_text": "The food arrived cold and stale"
}
```

**Response**

```json
{
  "category": "food_quality",
  "confidence": 0.9157062212723562
}
```

### Test 7: `POST /ask` — valid

- HTTP status: **200**
- Response time: **4674.482 ms**

**Request**

```json
{
  "message": "What is the refund timeline for UPI?",
  "session_id": "api-test-1"
}
```

**Response**

```json
{
  "session_id": "api-test-1",
  "answer": "Approved refunds go back to the original payment method. [P02]",
  "trace": [
    {
      "thought": "Select tools using the order ID, policy intent, and memory intent.",
      "action": "plan",
      "action_input": {
        "order_id": null,
        "actions": [
          "search_policy"
        ],
        "memory_question": false
      },
      "observation": "Routing plan created."
    },
    {
      "thought": "Execute search_policy to obtain evidence.",
      "action": "search_policy",
      "action_input": {
        "query": "What is the refund timeline for UPI?"
      },
      "observation": {
        "query": "What is the refund timeline for UPI?",
        "results": [
          {
            "chunk_id": "P02",
            "policy_id": "P02",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are\ninstant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7\nbusiness days. Refund timelines start when the refund is approved, not when the\norder was placed.",
            "score": 0.5735536710346909
          },
          {
            "chunk_id": "P12",
            "policy_id": "P12",
            "text": "## P12 - Escalation\nA ticket that stays unresolved for 48 hours is escalated to a senior care\nexecutive, who must respond within 24 hours. Orders flagged as high refund risk\nare reviewed by a human before any automatic rejection.",
            "score": 0.3564987199883303
          },
          {
            "chunk_id": "P03",
            "policy_id": "P03",
            "text": "## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will\neither refund the value of the affected item or arrange a replacement delivery,\nwhichever the customer prefers.",
            "score": 0.2939966596211664
          }
        ]
      }
    },
    {
      "thought": "Generate the response using retrieved policy, tool, and memory evidence.",
      "action": "observe",
      "action_input": {
        "evidence_count": 4
      },
      "observation": {
        "answer": "Approved refunds go back to the original payment method. [P02]",
        "recalled_turns": []
      }
    }
  ]
}
```

### Test 8: `POST /ask` — invalid

- HTTP status: **422**
- Response time: **4.945 ms**

**Request**

```json
{
  "message": "",
  "session_id": "api-test-2"
}
```

**Response**

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

### Test 9: `POST /ask` — valid_2

- HTTP status: **200**
- Response time: **2901.649 ms**

**Request**

```json
{
  "message": "Can I use two promo codes together?",
  "session_id": "api-test-1"
}
```

**Response**

```json
{
  "session_id": "api-test-1",
  "answer": "USER (turn 1): What is the refund timeline for UPI? [MEMORY]",
  "trace": [
    {
      "thought": "Select tools using the order ID, policy intent, and memory intent.",
      "action": "plan",
      "action_input": {
        "order_id": null,
        "actions": [
          "search_policy"
        ],
        "memory_question": false
      },
      "observation": "Routing plan created."
    },
    {
      "thought": "Execute search_policy to obtain evidence.",
      "action": "search_policy",
      "action_input": {
        "query": "Can I use two promo codes together?"
      },
      "observation": {
        "query": "Can I use two promo codes together?",
        "results": [
          {
            "chunk_id": "P08",
            "policy_id": "P08",
            "text": "## P08 - Promo Codes and Discounts\nOnly one promo code can be applied to an order. Expired or minimum-value-not-met\ncodes are rejected at checkout. Discounts are not combinable with wallet cashback\noffers.",
            "score": 0.6187835291418944
          },
          {
            "chunk_id": "P06",
            "policy_id": "P06",
            "text": "## P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000\nINR must be paid online. Customers with repeated refused deliveries may lose the\ncash option.",
            "score": 0.25639371481737905
          },
          {
            "chunk_id": "P09",
            "policy_id": "P09",
            "text": "## P09 - Account and Mobile Number Changes\nThe registered mobile number can be changed from the account settings after\nverifying a one-time password sent to the existing number. Accounts locked after\nrepeated failed sign-in attempts are unlocked after identity verification.",
            "score": 0.23118481224362492
          }
        ]
      }
    },
    {
      "thought": "Generate the response using retrieved policy, tool, and memory evidence.",
      "action": "observe",
      "action_input": {
        "evidence_count": 4
      },
      "observation": {
        "answer": "USER (turn 1): What is the refund timeline for UPI? [MEMORY]",
        "recalled_turns": [
          {
            "turn": 1,
            "score": 0.03193458840934265
          }
        ]
      }
    }
  ]
}
```

## Post-fix policy-answer verification

After correcting context ordering in `src/llm.py`, the promo-code question was submitted again to `/ask`.

- HTTP status: **200**
- Question: `Can I use two promo codes together?`
- Session: `final-policy-test`
- Returned answer: `Only one promo code can be applied to an order. [P08]`
- Result: **Passed** — the answer used the relevant policy evidence instead of returning an unrelated conversation-memory entry.
- Response time: Not recorded for this post-fix verification.

## Observations

- Invalid request payloads were rejected with HTTP 422.
- Valid risk prediction and ticket triage requests returned HTTP 200.
- The risk endpoint returned the model version and configured threshold.
- The policy-answer endpoint returned a policy citation.
- An earlier `/ask` test exposed a memory-priority issue. The prompt ordering was corrected and the promo-code question passed the post-fix test.



## Post-fix API verification

### POST /ask — promo-code policy question

- Request: `{"session_id":"post-fix-test","message":"Can I use two promo codes together?"}`
- HTTP status: `200`
- Response answer: `Only one promo code can be applied to an order. [P08]`
- Result: PASS
- This retest verifies that policy evidence takes priority over unrelated conversation memory.

### Batch versus real-time prediction performance

Single-order and batch prediction probabilities matched exactly in the 20-order consistency check (maximum absolute difference: 0.0).

Execution timing measurements for repeated single-order inference and the full 4,000-order batch were not captured in the available test output. No timing values are reported rather than estimating them.

### API use cases

1. `/predict-risk`: prioritise potentially refund-prone orders for customer-care review.
2. `/triage`: classify incoming support tickets and route them to the appropriate support category.
3. `/ask`: answer customer questions using retrieved policy information and conversation context.

The API validation includes successful and invalid requests. Invalid payloads are rejected with HTTP 422 responses.
