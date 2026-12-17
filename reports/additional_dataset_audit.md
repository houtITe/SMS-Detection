# Additional SMS Dataset Quality Audit

## Scope and method

Reviewed all 88 records in `data/additional/additional_sms.csv`, including each
message, current label, category, source, review status, and label rationale.
This is a synthetic scenario dataset, not a collection of real SMS messages.
The review-readiness classifications below are recommendations only; they do
not change the CSV labels or statuses.

All records have `review_status=pending`. No record was approved, edited, or
removed. No model was trained or evaluated.

## Label distribution

| Current label | Records |
| --- | ---: |
| `spam` | 40 |
| `ham` | 40 |
| `needs_review` | 8 |
| **Total** | **88** |

All 88 records are marked `is_synthetic=true`, use source
`synthetic:assistant-authored-pilot-v1`, and have generation date
`2026-12-16`. There are no real-source records.

## Category distribution

| Category | Label | Records |
| --- | --- | ---: |
| `phishing_impersonation` | spam | 5 |
| `financial_scam` | spam | 5 |
| `fake_prize_giveaway` | spam | 5 |
| `suspicious_download` | spam | 5 |
| `fake_delivery` | spam | 5 |
| `account_security_scam` | spam | 5 |
| `unsolicited_promotion` | spam | 5 |
| `suspicious_link_payment` | spam | 5 |
| `legitimate_delivery` | ham | 6 |
| `genuine_transaction` | ham | 6 |
| `personal_conversation` | ham | 6 |
| `legitimate_account_notification` | ham | 5 |
| `customer_service` | ham | 5 |
| `benign_technical` | ham | 6 |
| `opted_in_promotion` | ham | 6 |
| `ambiguous_delivery_notice` | needs_review | 1 |
| `ambiguous_promotion` | needs_review | 1 |
| `ambiguous_account_alert` | needs_review | 1 |
| `ambiguous_payment_notice` | needs_review | 1 |
| `ambiguous_download_notice` | needs_review | 1 |
| `ambiguous_reward_notice` | needs_review | 1 |
| `ambiguous_service_message` | needs_review | 1 |
| `ambiguous_delivery_fee` | needs_review | 1 |

## Label and rationale findings

The 40 ham labels generally match their intended scenarios: personal exchanges
are conversational, service messages refer to a user-initiated request, and
the promotion examples explicitly mention a subscription, followed venue, or
membership. The 23 spam records marked `candidate_for_human_approval` contain
stronger spam cues such as an advance fee, a request for credentials, a
purported executable attachment, or an explicitly unrequested subscription.

The following caveats should be addressed before approval:

- Several account/security alerts could be legitimate if sent by the
  recipient's known provider. The text alone does not establish sender
  identity or whether the account relationship exists.
- Delivery messages about address correction, redelivery, or customs balances
  can be genuine. Without order or sender context, some current spam labels
  are not established by the text.
- Prize and payment notices can follow a real entry or transaction. The
  dataset's synthetic intent does not substitute for evidence visible to a
  text-only reviewer.
- Promotions require consent context. `SYN-SPAM-033` and `SYN-SPAM-034` do not
  establish that the recipient did not opt in, despite their spam labels and
  rationales.
- `SYN-SPAM-002` is categorized as phishing impersonation and its rationale
  says it solicits account details, but the message only asks to update a
  delivery profile. The category/rationale are stronger than the text
  supports.
- `SYN-SPAM-038` describes a “shortened address” but uses the literal
  `[SIMULATED_LINK]` placeholder. This should be revised for internal
  consistency while retaining its synthetic status.
- `SYN-HAM-017` (“lets meet”) and `SYN-HAM-039` (“this weeks”) have minor
  grammar/punctuation issues that make them less natural as ham examples.

The eight `needs_review` labels correctly signal missing sender, consent, or
transaction context. They should remain unresolved until a reviewer has
additional context; their synthetic rationales are not external evidence.

## Similarity and diversity observations

- The validator's normalized exact-duplicate check found no duplicate
  messages. A check against `data/cleaned_sms.csv` found no exact normalized
  overlap.
- Character TF-IDF cosine similarity using 3–5 character n-grams did not surface
  a near-identical pair in the highest-ranked results. The highest pairwise
  score was **0.399** (`SYN-SPAM-010` and `SYN-SPAM-039`); their shared
  payment/verification phrasing and placeholder are worth noting, but the
  messages are not exact duplicates. The next-highest pair was **0.341**
  (`SYN-SPAM-003` and `SYN-SPAM-022`). These scores are a screening aid, not a
  formal duplicate threshold.
- There are **29 of 88** messages with a visible placeholder: 21 use
  `[SIMULATED_LINK]` and 8 use `[PAYMENT_PLACEHOLDER]`. This is a useful safety
  measure, but it is excessive for a text-classification corpus and makes
  many examples unusually easy to distinguish.
- Spam messages repeatedly use urgency, account warnings, fees, claim language,
  and link prompts. Ham messages repeatedly state that an order was expected,
  a portal is already known, or the user opted in. These cues make the labels
  clearer than many real SMS messages.
- All records share one synthetic source and one generation date. The class
  balance is intentionally 40 spam to 40 ham, with 8 unresolved records; it
  is not a measured real-world class distribution.
- The set covers the requested categories, but each spam category has only
  five examples and each ham category has five or six. It has no real sender,
  campaign, time, or collection-source diversity. The short, single-message
  examples do not represent the full range of message lengths or conversational
  context.

## Record-by-record training-readiness audit

`candidate_for_human_approval` means the current label is plausible enough to
send to a human reviewer; it does **not** mean approved or ready for training.
`needs_revision` identifies an internal wording, rationale, or category issue.
`needs_review` means the label cannot be resolved from the message and
available context. CSV labels and statuses remain unchanged.

### Current `spam` records

| Record ID | Readiness | Individual audit note |
| --- | --- | --- |
| `SYN-SPAM-001` | `needs_review` | A blocked sign-in alert could be genuine; the sender and expected account context are absent. |
| `SYN-SPAM-002` | `needs_revision` | Delivery-profile update is suspicious, but the message does not explicitly request account details as the rationale claims; category could be fake delivery. |
| `SYN-SPAM-003` | `candidate_for_human_approval` | Unexpected tax-refund claim plus a request to confirm details supports the impersonation scenario. |
| `SYN-SPAM-004` | `needs_review` | A storage-access warning could come from a real provider; no sender or account context is present. |
| `SYN-SPAM-005` | `needs_review` | Account recovery notice could be legitimate if sent by the known carrier; provenance is absent. |
| `SYN-SPAM-006` | `candidate_for_human_approval` | A refund conditioned on an advance release fee is a clear scam pattern. |
| `SYN-SPAM-007` | `candidate_for_human_approval` | Unsolicited investment with unusually high guaranteed returns is consistent with a financial scam. |
| `SYN-SPAM-008` | `candidate_for_human_approval` | Debt relief conditioned on an upfront processing fee supports the spam label. |
| `SYN-SPAM-009` | `candidate_for_human_approval` | An unexpected transfer conditioned on an activation charge is suspicious. |
| `SYN-SPAM-010` | `candidate_for_human_approval` | A cash bonus conditioned on a verification payment supports the scam label. |
| `SYN-SPAM-011` | `candidate_for_human_approval` | A purported gift requires a handling charge, a strong advance-fee cue. |
| `SYN-SPAM-012` | `needs_review` | A travel voucher could follow a legitimate entry; the message gives no entry or consent context. |
| `SYN-SPAM-013` | `candidate_for_human_approval` | An unexpected prize claim asks for personal details without evidence of an entry. |
| `SYN-SPAM-014` | `candidate_for_human_approval` | A purported free device requires an advance delivery payment. |
| `SYN-SPAM-015` | `needs_review` | A cash-award claim could be legitimate after a real draw entry; that context is missing. |
| `SYN-SPAM-016` | `candidate_for_human_approval` | An unsolicited invoice attachment is an executable file. |
| `SYN-SPAM-017` | `candidate_for_human_approval` | An unexpected security-patch download is an executable from an unverified source. |
| `SYN-SPAM-018` | `candidate_for_human_approval` | An unsolicited statement-viewer attachment is framed with service-interruption pressure. |
| `SYN-SPAM-019` | `candidate_for_human_approval` | A parcel-photo lure asks the recipient to install an executable. |
| `SYN-SPAM-020` | `candidate_for_human_approval` | A document problem is used to promote an unverified replacement app. |
| `SYN-SPAM-021` | `needs_review` | A redelivery charge can be legitimate for an expected parcel; the message does not establish that it was unrequested. |
| `SYN-SPAM-022` | `needs_review` | Address confirmation could be a genuine delivery step; sender and order context are absent. |
| `SYN-SPAM-023` | `needs_review` | A customs balance may be legitimate; no sender or shipment context is supplied. |
| `SYN-SPAM-024` | `needs_review` | An incomplete-address notice could be expected; the text alone does not establish impersonation. |
| `SYN-SPAM-025` | `candidate_for_human_approval` | It explicitly refers to an unrequested parcel and threatens a storage fee. |
| `SYN-SPAM-026` | `candidate_for_human_approval` | It asks the recipient to confirm a password through a message link. |
| `SYN-SPAM-027` | `candidate_for_human_approval` | Urgent suspension threat plus a request to re-enter sign-in details is a strong phishing cue. |
| `SYN-SPAM-028` | `needs_review` | New-device alerts can be legitimate; the message does not establish whether the sender or link is trusted. |
| `SYN-SPAM-029` | `needs_review` | Generic session-expiry notices may be genuine; the provider and expected account context are missing. |
| `SYN-SPAM-030` | `needs_review` | A mailbox-capacity warning could be real; there is no identifiable service or known-channel context. |
| `SYN-SPAM-031` | `candidate_for_human_approval` | The text explicitly says the recipient did not request the subscription offer. |
| `SYN-SPAM-032` | `candidate_for_human_approval` | The ringtone bundle is explicitly described as never requested. |
| `SYN-SPAM-033` | `needs_review` | A time-limited discount may be an opted-in promotion; consent is not established. |
| `SYN-SPAM-034` | `needs_review` | A subscription invitation with disclosed recurring charges could be legitimate; opt-in context is absent. |
| `SYN-SPAM-035` | `candidate_for_human_approval` | The recipient is said to have been added to a deals list and solicited for recurring messages. |
| `SYN-SPAM-036` | `needs_review` | The unnamed overdue-payment notice could refer to a real bill; the provider and transaction are unknown. |
| `SYN-SPAM-037` | `candidate_for_human_approval` | An account-release fee demanded through an unverified link is suspicious. |
| `SYN-SPAM-038` | `needs_revision` | The text calls the link shortened, but the record contains a generic placeholder instead. |
| `SYN-SPAM-039` | `candidate_for_human_approval` | A refund is conditioned on card details and a verification charge. |
| `SYN-SPAM-040` | `candidate_for_human_approval` | An unnamed service is threatened with termination unless a link-based fee is paid. |

### Current `ham` records

| Record ID | Readiness | Individual audit note |
| --- | --- | --- |
| `SYN-HAM-001` | `candidate_for_human_approval` | Refers to an order and selected delivery window; no unexpected payment or credential request. |
| `SYN-HAM-002` | `candidate_for_human_approval` | Confirms delivery of a book the recipient ordered. |
| `SYN-HAM-003` | `candidate_for_human_approval` | Routine grocery-delivery scheduling through the store app. |
| `SYN-HAM-004` | `candidate_for_human_approval` | Ordinary shipment update with no action demanded. |
| `SYN-HAM-005` | `candidate_for_human_approval` | Library hold refers to a branch the recipient selected. |
| `SYN-HAM-006` | `candidate_for_human_approval` | Routine return tracking for an existing return. |
| `SYN-HAM-007` | `candidate_for_human_approval` | Purchase confirmation points to the account activity the recipient normally checks. |
| `SYN-HAM-008` | `candidate_for_human_approval` | Routine receipt for a transit-pass payment. |
| `SYN-HAM-009` | `candidate_for_human_approval` | Refund is tied to a returned item and original payment method. |
| `SYN-HAM-010` | `candidate_for_human_approval` | Confirms a completed utility payment through the usual portal. |
| `SYN-HAM-011` | `candidate_for_human_approval` | Reports completion of a transfer the recipient scheduled. |
| `SYN-HAM-012` | `candidate_for_human_approval` | Confirms payment for an order the recipient made. |
| `SYN-HAM-013` | `candidate_for_human_approval` | Informal personal message about a familiar household item. |
| `SYN-HAM-014` | `candidate_for_human_approval` | Ordinary social plan with no solicitation. |
| `SYN-HAM-015` | `candidate_for_human_approval` | Personal follow-up about shared notes and a later call. |
| `SYN-HAM-016` | `candidate_for_human_approval` | Familiar family message about dinner. |
| `SYN-HAM-017` | `needs_revision` | Label is plausible, but “lets meet” should be corrected to “let's meet” for natural punctuation. |
| `SYN-HAM-018` | `candidate_for_human_approval` | Personal message about returning a notebook. |
| `SYN-HAM-019` | `candidate_for_human_approval` | Account-change confirmation points to a previously established support channel rather than an embedded link. |
| `SYN-HAM-020` | `candidate_for_human_approval` | Explicitly says the recipient added the device and no further action is needed. |
| `SYN-HAM-021` | `candidate_for_human_approval` | Routine library-account renewal with a due date in the member account. |
| `SYN-HAM-022` | `candidate_for_human_approval` | Reports a denied sign-in request without soliciting a password or code. |
| `SYN-HAM-023` | `candidate_for_human_approval` | Statement notice refers to the portal the recipient already uses. |
| `SYN-HAM-024` | `candidate_for_human_approval` | Explicitly responds to a support request the recipient made. |
| `SYN-HAM-025` | `candidate_for_human_approval` | Refers to a booked technician appointment and an existing service thread. |
| `SYN-HAM-026` | `candidate_for_human_approval` | Confirms a user-requested subscription pause. |
| `SYN-HAM-027` | `candidate_for_human_approval` | Routine repair completion notice for a laptop left with service staff. |
| `SYN-HAM-028` | `candidate_for_human_approval` | Responds to a billing question in a support case the recipient opened. |
| `SYN-HAM-029` | `candidate_for_human_approval` | Benign technical discussion of a downloaded text log. |
| `SYN-HAM-030` | `candidate_for_human_approval` | Technical discussion of an executable explicitly cautions against running it before review. |
| `SYN-HAM-031` | `candidate_for_human_approval` | Explains where a project report was shared. |
| `SYN-HAM-032` | `candidate_for_human_approval` | Discusses a download and corrected spreadsheet in a project context. |
| `SYN-HAM-033` | `candidate_for_human_approval` | Ordinary coordination about backing up project files. |
| `SYN-HAM-034` | `candidate_for_human_approval` | Uses “money” in the benign context of a club equipment fund. |
| `SYN-HAM-035` | `candidate_for_human_approval` | Explicitly states the user opted in and provides a settings control. |
| `SYN-HAM-036` | `candidate_for_human_approval` | Relates an offer to a venue the user follows and its app. |
| `SYN-HAM-037` | `candidate_for_human_approval` | Newsletter is explicitly tied to a library subscription. |
| `SYN-HAM-038` | `candidate_for_human_approval` | Member offer refers to a saved class and requires no immediate payment. |
| `SYN-HAM-039` | `needs_revision` | Label is plausible, but “this weeks” should be “this week's”; the opt-in cue is also unusually explicit. |
| `SYN-HAM-040` | `candidate_for_human_approval` | Member offer is tied to a museum the recipient joined. |

### Current `needs_review` records

| Record ID | Readiness | Individual audit note |
| --- | --- | --- |
| `SYN-REVIEW-001` | `needs_review` | Delivery notice lacks sender and order context. |
| `SYN-REVIEW-002` | `needs_review` | Promotion does not establish whether the recipient opted in. |
| `SYN-REVIEW-003` | `needs_review` | Account alert does not identify a service or known notification channel. |
| `SYN-REVIEW-004` | `needs_review` | Payment reminder identifies neither provider nor known transaction. |
| `SYN-REVIEW-005` | `needs_review` | Download notice does not establish who sent it or whether the file was requested. |
| `SYN-REVIEW-006` | `needs_review` | Reward notice gives no evidence of a prior entry or membership. |
| `SYN-REVIEW-007` | `needs_review` | Service-style message lacks the original request and sender provenance. |
| `SYN-REVIEW-008` | `needs_review` | Delivery fee could be expected or suspicious; the service and order are unknown. |

## Readiness totals

| Readiness classification | Records |
| --- | ---: |
| `candidate_for_human_approval` | 61 |
| `needs_revision` | 4 |
| `needs_review` | 23 |
| **Total** | **88** |

The 61 candidates are not approved: all 88 source rows remain `pending`.
Readiness counts are audit recommendations and do not alter the dataset labels.

## Recommendations

1. Keep this file marked as synthetic and do not use its examples as evidence of
   real-world prevalence or as an independent evaluation set.
2. Before approval, have a reviewer check every candidate and revise the four
   flagged wording/rationale issues. Keep the 23 context-dependent records
   unresolved until sender, order, consent, or equivalent context is available.
3. Reduce template-like wording and placeholder frequency in a future synthetic
   revision. Use placeholders only where needed for safety, and vary wording
   without making examples operational.
4. Add legally usable, permissioned real messages with source and consent
   documentation before treating this pilot as representative. Include both
   spam and hard ham examples from multiple sources and time periods.
5. Keep related campaign variants in the same split and preserve the existing
   test dataset. Do not tune a model or thresholds against this pilot and then
   report it as an independent test.

## Integrity check

SHA-256 comparisons before and after the audit report confirmed no changes to
the pilot CSV, existing template, original UCI file, cleaned dataset, trained
model, saved test split, metrics, or training/evaluation scripts. This task
created only `reports/additional_dataset_audit.md`; no model training occurred.
