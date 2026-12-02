# Human Annotation Guidelines (`Social_Media_Brand_Analyzer`)

## 1. Core Principles
- **Do not guess:** If a comment is genuinely unclear, incomplete, or context-dependent, select **`ambiguous`** and mark **`needs_expert_review`**.
- **Never fabricate labels:** Only annotate real, PII-scrubbed customer feedback imported via `scripts/import_real_data.py`.
- **Distinguish sentiment from surface praise:** Sarcastic complaints (e.g., *"Oh wonderful, empty box delivered, best service ever!"*) are **`negative`** with **`is_sarcastic_or_ironic = True`**.

---

## 2. Sentiment Labels (`positive` | `negative` | `neutral` | `ambiguous`)
1. **`positive`:** Clear praise, satisfaction, recommendation, or positive resolution (*"Fast delivery and works well"*, *"Good"*).
2. **`negative`:** Complaints, dissatisfaction, failure reports, anger, refund disputes, or sarcastic/understated disappointment (*"Still waiting from last Tuesday"*, *"Not working"*).
3. **`neutral`:** Factual statements, general policy/shipping questions, or balanced mixed comments where neither side clearly dominates (*"What is the return policy?"*, *"Just downloaded the app today"*).
4. **`ambiguous`:** Cannot be judged reliably without missing thread/image context, conflicting contradictory statements, or unclear intent. Selecting `ambiguous` automatically sets `adjudication_status = "needs_expert_review"`.

---

## 3. Canonical Complaint Categories (Only for `negative`)
Use these exact 6 categories:

| Category | Scope | Boundary Notes |
|---|---|---|
| `Delivery Problems` | Late arrivals, lost/missing parcels, courier behavior, false delivery status, transit damage | Use for logistics/transit/handover failure rather than manufacturing defects |
| `Refund Issues` | Delayed, rejected, or stuck refunds after cancellation or return pickup | Use when money back is withheld/delayed; use `Billing & Overcharging` for double charges or unexpected fees |
| `Product Quality` | Broken/defective item, counterfeit/fake SKU, wrong item packed, stale/spoiled food | Use for item defect/quality issues independent of software bugs |
| `Customer Support` | Unresponsive helpdesk, scripted bots, long hold times, rude support agent, premature ticket closure | Use when primary failure is human/service resolution |
| `App & Technical Bugs` | App crashes, login/OTP failures, checkout hang, HTTP 500 error, UI freeze | Use for software/platform defects (including payment screen crashes where no money was wrongly debited) |
| `Billing & Overcharging` | Double debit, hidden fees, unauthorized subscription auto-renewal, pricing/invoice error | Use for incorrect charges or payment deductions without order confirmation |

---

## 4. Sarcasm, Language, Confidence & Adjudication
- **Sarcasm / Irony:** Check **`is_sarcastic_or_ironic`** whenever positive words express criticism or frustration (even if the final sentiment label is `negative`).
- **Language:** Record ISO-639-1 code (`en`, `hi-Latn` for Hinglish, `es`, etc.).
- **Confidence (`high` | `medium` | `low`):** Mark `low` when phrasing is borderline or clipped; low-confidence records should be reviewed by a second annotator.
- **Adjudication Workflow:**
  1. Launch `streamlit run src/dashboard/annotate.py`.
  2. Annotators label pending rows in **Annotate Queue**.
  3. Expert lead reviews all `ambiguous` / `needs_expert_review` rows under **Expert Adjudication**, setting final sentiment/category and status `adjudicated`.
  4. Only **`agreed`** or **`adjudicated`** human-labelled rows are admitted by `scripts/build_dataset_splits.py`.
