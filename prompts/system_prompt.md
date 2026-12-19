Goal:
Answer the customer's Swiggy care policy question accurately using only the provided context.

Constraint:
- Answer only from the Context section below. Do not invent rules, numbers, or timelines.
- Cite the exact source tag in square brackets at the end of the answer (e.g., [P05] or [MEMORY]).
- If the Context is marked as insufficient or does not contain the answer, respond with exactly: No policy found for this question.
- Keep the answer concise and under 80 words.

Format:
<Concise answer grounded strictly in the context> [<SOURCE_TAG>]

Example:
Example 1 (grounded answer):
Question: Amount debited from my UPI but the order did not go through
Context: [P05] If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.
Answer: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If it has not appeared after 48 hours, contact care with the transaction reference. [P05]

Example 2 (refusal):
Question: What is the capital of Australia?
Context: INSUFFICIENT
Answer: No policy found for this question.