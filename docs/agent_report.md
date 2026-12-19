# Swiggy Care Agent Report (Part E)

## 1. Agent Rule Table (`src/agent.py`)

`run_agent(message, session)` follows the **Perceive → Reason → Act → Observe** loop and records every step in `trace` with keys `thought`, `action`, `action_input`, and `observation`.

| Condition | Validation / Action | Tools Called |
|---|---|---|
| Empty or whitespace-only message | Polite refusal | None (`[]`) |
| Malformed order ID (e.g., `ORD00026`, not `^ORD\d{6}$`) | Polite refusal | None (`[]`) |
| Key-facts memory query (`remind me`, `what is my name`, `which order`) | Read `session.key_facts` via `.get()` | None (internal `read_key_facts` trace) |
| Earlier-turn recall query (`what did I ask earlier`, `earlier about`) | Search `session.recall(query, k=2)` | None (internal `vector_recall` trace) |
| Well-formed order ID (explicit, or remembered for late/compensation query) | Lookup first; if not found, refuse immediately | `get_order_details` only if not found; otherwise `get_order_details`, `check_delay_compensation`, `predict_refund_risk` |
| Policy / general query with no order ID | Semantic retrieval over `P01`–`P12` | `search_policy` |

---

## 2. Validation Behaviour (Three Refusal Cases)

1. **Empty / whitespace-only message:** Refused politely with **no tool called** (`tools_called = []`).
2. **Malformed order ID (`ORD00026`):** Refused politely with **no tool called** (`tools_called = []`): *"Sorry, 'ORD00026' is not a valid order ID. Order IDs must start with ORD followed by exactly 6 digits (for example, ORD000266)."*
3. **Unknown well-formed order ID (`ORD999999`):** Called **`get_order_details` exactly once**, received the not-found error, called **no other tool**, and returned: *"Sorry, I could not find order ORD999999 in our records. Please double-check the order ID."*

---

## 3. Eight Single-Message Scenario Evaluation

| # | Message | Tools Called | Delay (min) | Compensation (INR) | Policy / Result | Matches Expected? |
|---:|---|---|---:|---:|---|---|
| 1 | `ORD000266 was delivered so late, what do I get?` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 104 | 100 | `P01` (`66.81%`, high risk) | Yes |
| 2 | `Order ORD000047 arrived late` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 58 | 50 | `P01` (`34.08%`, high risk) | Yes |
| 3 | `ORD000009 reached after a long wait` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 30 | 50 | `P01` (`25.50%`, high risk) | Yes |
| 4 | `ORD000001 was a bit late` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 29 | 0 | `P01` (`21.34%`, high risk) | Yes |
| 5 | `ORD000002 was fine, just checking the status` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 8 | 0 | `P01` (`7.52%`, standard risk) | Yes |
| 6 | `ORD999999 never reached me` | `get_order_details` | — | — | Not found; polite refusal | Yes |
| 7 | `Where is ORD00026?` | `[]` (none) | — | — | Malformed ID rejected | Yes |
| 8 | `How long does a card refund take?` | `search_policy` | — | — | `P02` (5 to 7 business days for card) | Yes |

---

## 4. 12-Turn Scripted Session Transcript

* `MAX_CONTEXT_TOKENS = 150` (approximated by whitespace-separated words).
* **Key-facts component** supplied **Turn 3** (`last_order_id = ORD000266`) and **Turn 11** (`name = Aarav`, `city = Pune`, `last_order_id = ORD000266`).
* **Vector-memory component** supplied **Turn 12** (recalled **turn 6**, cosine similarity `0.5552`).

* **Turn 1:** `Hi, I am Aarav from Pune.`
  * Tools: `['search_policy']` | `buf_tokens=7` | `dropped=False`
  * AI: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
* **Turn 2:** `My order ORD000266 was very late.`
  * Tools: `['get_order_details', 'check_delay_compensation', 'predict_refund_risk']` | `buf_tokens=49` | `dropped=False`
  * AI: Order ORD000266 (promised 30 min, actual 134 min) had a delay of 104 min. Compensation under P01: INR 100. Refund risk: 66.81% (high_risk=True). [P01]
* **Turn 3:** `Will I get any compensation for it?`
  * Tools: `['get_order_details', 'check_delay_compensation', 'predict_refund_risk']` | `buf_tokens=82` | `dropped=False`
  * AI: Order ORD000266 (promised 30 min, actual 134 min) had a delay of 104 min. Compensation under P01: INR 100. Refund risk: 66.81% (high_risk=True). [P01]
  * *Memory source:* **Key facts** (`last_order_id = ORD000266`).
* **Turn 4:** `Also what is the refund timeline for UPI?`
  * Tools: `['search_policy']` | `buf_tokens=116` | `dropped=False`
  * AI: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
* **Turn 5:** `Can I use two promo codes next time?`
  * Tools: `['search_policy']` | `buf_tokens=129` | `dropped=True`
  * AI: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
* **Turn 6:** `How do I change my registered mobile number?`
  * Tools: `['search_policy']` | `buf_tokens=134` | `dropped=True`
  * AI: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
* **Turn 7:** `Do Gold members get free delivery?`
  * Tools: `['search_policy']` | `buf_tokens=143` | `dropped=True`
  * AI: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
* **Turn 8:** `The app freezes on the cart page.`
  * Tools: `['search_policy']` | `buf_tokens=129` | `dropped=True`
  * AI: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
* **Turn 9:** `What is the cancellation fee after the restaurant accepts?`
  * Tools: `['search_policy']` | `buf_tokens=137` | `dropped=True`
  * AI: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
* **Turn 10:** `Is Cash on Delivery allowed for a 2500 rupee order?`
  * Tools: `['search_policy']` | `buf_tokens=148` | `dropped=True`
  * AI: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
* **Turn 11:** `Remind me which order I complained about and what is my name?`
  * Tools: `[]` | `buf_tokens=145` | `dropped=True`
  * AI: Customer name: Aarav; city: Pune; last order complained about: ORD000266. [MEMORY]
  * *Memory source:* **Key facts** (preserved even after older turns were dropped from the buffer view).
* **Turn 12:** `What did I ask earlier about changing my number?`
  * Tools: `[]` | `buf_tokens=132` | `dropped=True`
  * AI: Earlier in turn 6 (similarity 0.5552), you asked: "How do I change my registered mobile number?" [MEMORY]
  * *Memory source:* **Vector memory** (`recall`, recalled **turn 6**, similarity **`0.5552`**).

---

## 5. Single Agent vs. Several Agents

A **single agent** is the right architecture here because all four tools (`get_order_details`, `check_delay_compensation`, `predict_refund_risk`, `search_policy`) are fast, deterministic, read-only local functions operating over a shared session state (`Memory`). Keeping one Perceived–Reason–Act–Observe loop avoids inter-agent latency, keeps the execution trace simple to audit, and makes input validation easy to enforce in one place.

I would split into **multiple agents** if the system expanded to handle real payment reversals, live restaurant/rider coordination, or high-volume parallel workflows with distinct permissions. In that multi-agent design, a **Router Agent** would classify the ticket and pass the sanitized request plus `order_id` to either an **Order & Refund Agent** (responsible for DB lookups, compensation calculation, and refund-risk scoring, handing back structured INR decisions) or a **Policy Support Agent** (responsible for RAG citations over the handbook). A **Supervisor / Escalation Agent** would then review high-risk decisions before replying to the customer.