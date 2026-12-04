# State and Memory Design (W8 Part 1)

Status: decided before any orchestration code. Implemented in later tickets ([06] state store, [12]-[14] graph).

## 1. Decision

**Shared state store, not message passing.**

Every application gets one **case record**. The four agents never call each other and never receive another agent's raw output as their input. Each agent reads the slice of the case record it needs, and the pipeline writes the agent's output back into that record. The case record is the only thing that carries information from one stage to the next.

| Layer | What it is | Role |
|---|---|---|
| `CaseState` (Pydantic model) | The one schema for the case record | Defines every field, who writes it and its status |
| LangGraph state + Postgres checkpointer | In-flight copy of `CaseState` with a snapshot after every node | Resume after a crash or timeout, replay |
| `cases` table (Postgres, JSONB section per agent) | Durable business record, written after each agent finishes | Audit trail, API reads, human reviewer's view |

These are one pattern, not three: `CaseState` is the contract, the checkpointer and the `cases` row are two persistence views of it.

## 2. Rationale

1. **A human referral needs full context.** The pipeline's third outcome is "refer to a human underwriter". That person needs the normalized application, every vendor finding, the score breakdown and why the pipeline stopped. With a shared record this is a read. With message passing it has to be reassembled from logs.
2. **Failure handling is the heaviest rubric item (17 pts).** When risk scoring times out, intake and enrichment results must survive so a retry or a human can continue from there. Shared state keeps partial results by construction. With message passing, the output of agent 2 is gone once agent 3 fails unless we add storage, which turns it into shared state anyway.
3. **Audit and reproducibility.** Insurance decisions must be explainable later (what data, what version of the scorecard, what the model said). One versioned record per case gives that.
4. **Later agents need earlier context.** Recommendation needs intake issues, enrichment data gaps and risk factors, not just the risk score. A pure chain would force every agent to forward everything, making each contract grow.
5. **Tracing stays independent.** The trace (agent, input, output, duration, tokens) is a separate record of what happened. State answers "what do we know about this case"; trace answers "what did each step do and cost". Keeping them separate means a bad trace never corrupts the case.

### Alternative rejected: message passing

Each agent's output becomes the next agent's input, with no store.

- Pros: simplest to build, no persistence, agents fully decoupled.
- Cons: partial results are lost on failure, no audit trail, a human reviewer lacks context, later agents cannot see earlier outputs without every agent forwarding them, and resuming means starting over (paying the LLM cost again).
- Rejected because failure handling and human referral are core requirements of this system, and both depend on durable shared context.

### Costs of the chosen pattern (accepted)

- Agents can accidentally depend on fields they should not see. Mitigation: each agent function takes only its typed inputs (section 4), so it is checked by tests and types, not by convention.
- Concurrent writers could clash. Mitigation: one writer per section, nodes run sequentially, `cases.version` is bumped on every write (optimistic locking).
- Added framework surface (LangGraph, checkpointer). Mitigation: agents stay plain async functions with no LangGraph imports; the graph lives in one file, `pipeline/graph.py`.

## 3. The case record (`CaseState`)

| Section | Written by | Contents |
|---|---|---|
| `case_id`, `application_id`, `created_at`, `version` | pipeline | Identity of this run, the application it belongs to, and the optimistic-lock counter |
| `supersedes_case_id`, `superseded_by_case_id`, `is_current` | pipeline | Link between runs of the same application (section 3a) |
| `raw_application` | API/CLI at submission | Application exactly as received (structured JSON + free text) |
| `intake` | `intake_agent` | `NormalizedApplication`, `completeness`, `issues[]` |
| `enrichment` | `enrichment_agent` | `EnrichedProfile` with per-source provenance, `data_gaps[]` |
| `risk` | `risk_scoring_agent` | `RiskAssessment`: score 0-1000, tier, factor contributions, referral triggers |
| `decision` | `recommendation_agent` | `Decision` in {APPROVE, DENY, REFER_HUMAN}, reasons, conditions, adverse-action codes |
| `status` | pipeline | See below |
| `escalation_reason` | pipeline | Set only when status is `ESCALATED` |
| `fallback_models` | pipeline | Fallback models that answered any LLM call of this case; empty when the primary answered everything (section 6, [20]) |

Rules:

- **One writer per section.** Only the node for that agent writes its section. Nothing else may edit it.
- **Append, never overwrite across stages.** A later stage never alters an earlier section; corrections are new fields in the later section.
- **Partial results are preserved** on failure. Escalation adds `escalation_reason` and keeps everything written so far.
- Vendor payloads are stored raw in `provider_responses` (referenced from `enrichment` provenance), as a carrier would keep them for audit.

### Status lifecycle

```
RECEIVED -> INTAKE_DONE -> ENRICHED -> SCORED -> DECIDED
    any stage, after retries are exhausted or a hard stop  ->  ESCALATED
```

`DECIDED` means the recommendation is one of APPROVE, DENY, REFER_HUMAN. `ESCALATED` means the pipeline itself could not finish and a human must review; no recommendation is issued in that case. These are different things: REFER_HUMAN is a decision, ESCALATED is a failure outcome.

- **REFER_HUMAN** example: all four agents ran, and a coastal home with a 22-year-old roof, two prior claims and a middling score is too risky to approve and not clear enough to deny. A `Decision` is written; status is `DECIDED`.
- **ESCALATED** example: the risk scoring call times out on every retry. Intake and enrichment results are kept, there is no score and no `Decision`, and `escalation_reason` explains why.

## 3a. Cases and applications (re-requests)

An application can be underwritten more than once, so `application_id` and `case_id` are different things.

- `application_id` identifies what the applicant submitted and never changes.
- Each underwriting run is a **new case** with its own `case_id`. A re-request (an escalated case re-run after a fix, a corrected application, a renewal) creates a new case; it never edits the old one.
- The new case sets `supersedes_case_id` to the previous case. The previous case gets `superseded_by_case_id` and `is_current = false`. Nothing else on the old case changes, because it is the audit record of what was decided and why.
- At most one case per application is current. A partial unique index on `application_id` where `is_current` enforces it.
- Each case stores its own `raw_application`, so every run keeps the exact input it saw.
- **Resume is not a re-request.** Continuing the same run after a crash uses the checkpointer and keeps the same `case_id`. A new case is created only when the inputs or vendor data may have changed and the old result must stay reproducible.

### Ownership and roles (web UI)

Each case records `submitted_by`, the login that created it (`cases.submitted_by`, nullable; cases created before the UI have none and are visible to underwriters only). Rules:

- An applicant reads only cases they submitted. Another user's case returns 404, not 403, so its existence is not confirmed.
- Because a submit supersedes the application's current case, an applicant cannot submit an `application_id` whose current case belongs to someone else (409).
- Applicants receive a separate response model (status, message, generic denial reason), never `CaseState`. Underwriters receive the full record and the trace, read-only.
- Auth is demo-grade by design: see the README.

## 4. What each agent reads and produces

Each agent is a plain async function `X_agent(inputs) -> Output` with one LLM call for its reasoning step. The graph node reads the slice below from the case record, calls the function, and writes the output.

| Agent | Reads from the case record | Produces (written to) | LLM reasoning step | Non-LLM parts |
|---|---|---|---|---|
| `intake_agent` | `raw_application` | `intake`: `NormalizedApplication`, `completeness`, `issues[]` | Normalize the address, extract and validate fields, flag missing or inconsistent data | Schema validation of the output |
| `enrichment_agent` | `intake.NormalizedApplication` | `enrichment`: `EnrichedProfile`, `data_gaps[]` | Reconcile self-reported data against vendor data (roof age, undisclosed claims) | Concurrent vendor calls via provider clients |
| `risk_scoring_agent` | `intake.NormalizedApplication`, `enrichment.EnrichedProfile` | `risk`: `RiskAssessment` | Explain the factors; may propose a bounded, flagged adjustment | Score from the versioned scorecard (`config/scorecard.yaml`) |
| `recommendation_agent` | `intake.issues`, `enrichment.data_gaps`, `risk.RiskAssessment` | `decision`: `Decision` | Draft decision, rationale and conditions | Deterministic guardrail may override (no approval above cutoff or with unresolved hard stops) |

Enrichment does not read `raw_application`, and risk scoring does not read vendor payloads directly. Each agent sees only the typed objects above.

Scorecard hard stops (VACANT occupancy, flood zones V/VE, ISO PPC class 10) are scored like any factor and also raise a referral trigger. An unresolved hard stop blocks APPROVE, so the outcome is REFER_HUMAN: an underwriter can attach conditions or route the risk to another market, which a flat automated decline would not allow. Changing a hard-stop list bumps the scorecard version.

## 5. Tracing and the case record

Tracing is a separate concern from state (section 2, point 5). For every agent call we record: agent name, input received, output produced, start time and duration, and token usage. Traces go to LangSmith and to a local `trace_spans` table keyed by `case_id`. The two are linked by `case_id` only, and cost and latency analysis reads `trace_spans`.

**What a span holds.** One span per agent step attempt: `case_id`, agent name, input, output, start time, duration, input and output tokens, `status` (`ok` or `error`), `attempt` and `error`. Spans also record `model` (the model that answered) and `fallback` (true when the fallback model answered). A retry is a new span with the next `attempt`. A failed attempt keeps the tokens it spent, even when the model answered but the output failed validation, so cost per case is not under-reported.

**Decision: inputs and outputs are stored in full; error text is truncated.** The lab requires the trace to show what each agent received and produced, so applicant data appears in `trace_spans.input` and `output`, and in LangSmith when it is enabled. We accept this because the synthetic applications contain no real personal data, and `trace_spans` sits in the same database as the case record, with the same access. Exception messages are different: validation and provider errors can quote the offending payload, and nothing needs them in full, so `error` is cut to 500 characters.

**LangSmith is opt-in.** It sends nothing unless `LANGSMITH_TRACING` is set, and CI and the unit and integration tests leave it off. A LangSmith or sink failure is logged and never fails a step: a bad trace must not corrupt or block the case (section 2, point 5).

**Before real applicant data.** Storing full inputs and outputs, and exporting them to LangSmith, would need redaction of personal fields, a retention period for `trace_spans`, and a data-processing agreement with LangSmith. This design does not include them.

## 6. Failure and resume

- The checkpointer snapshots state after every node, so a crash restarts from the last completed stage, not from scratch.
- Retry-then-escalate (added last, ticket [17]) works on this record: retry the failing node, and if retries are exhausted set `status = ESCALATED` with `escalation_reason`, keeping completed sections for the human reviewer.
- A case never ends `DECIDED` without a valid `decision`, so there is no silent incomplete or wrong recommendation.
- **How it works ([17]).** Each agent node runs up to 3 attempts with exponential backoff (0.5s, then 1s). Only errors known to be transient are retried: timeouts, rate limits, 5xx and malformed model output (`LLMError.retryable`). Anything else, including an unexpected exception, escalates after one attempt. Each attempt is its own span with the next `attempt` number. When a node cannot succeed it returns `status = ESCALATED` and an `escalation_reason`; a conditional edge then routes to the `escalate_to_human` node (also traced) and the run ends. Nothing escapes `run_pipeline`, completed sections are kept, and no `Decision` is written.
- **Retry cost.** A retry reruns the whole node body, including vendor fetches and LLM calls that had already succeeded in the failed attempt, so a node that fails late can cost up to 3x its tokens and latency. We accept this for simplicity and auditability; each attempt is its own span with its own tokens, so cost reports count the full spend. Retrying only the failing call is a possible later optimisation.
- **Case row.** The graph returns the final case and the caller persists it: `run_cases` calls `CaseRepository.save_case`, so the `cases` row ends `ESCALATED` with its reason and kept sections, or `DECIDED`. The API ([18]) does the same after `run_pipeline`.
- **API failures ([18]).** `POST /applications` creates the case first, so a failure afterwards (the graph, or the save) would leave a new current case with no outcome and the previous case already superseded. The handler therefore flags that case `ESCALATED` with `escalation_reason = "pipeline error: ..."`, saves it and returns it with 201, like any other escalation. If even that save fails, it returns 503 and the detail names the `case_id` so the client can look it up. A case that already finished is returned as is.
- **CLI re-runs ([18]).** `run_cases` skips an application whose current case is `DECIDED` or `ESCALATED` unless `--rerun` is given, and still compares the stored outcome with the expected one, so a skip cannot hide a wrong result. A current case that never finished is run again.
- **Known limitation: no idempotency.** `POST /applications` runs the pipeline inside the request and every call creates a new case. A client that times out and retries starts a second run that supersedes the first, and the first run's later save is rejected because its case is no longer current. The flagging save is rejected for the same reason, so that request gets a 503 naming its `case_id`, and the superseded case stays in its last saved status as an audit record. An idempotency key, or a 202 with background execution, would fix this and is out of scope for the lab.
- **LLM fallback ([20]).** When Foundry is down, a second adapter (OpenAI) behind the same `LLMClient` port keeps cases flowing; no agent code changes. The choices:
  - **What triggers failover.** `FallbackLLMClient` fails over only on `LLMTransientError` (which includes timeouts), meaning the provider is unavailable. Schema, truncation, auth and bad-request errors are about our prompt or schema, so they propagate unchanged and are never retried on the other vendor. If the secondary also fails, its error is raised and the retry-then-escalate policy above applies unchanged. Failover is not a retry: it happens inside one LLM call and does not consume an attempt.
  - **Circuit breaker.** After 3 consecutive primary outages the primary is skipped for 60s, so a long outage does not add a full Foundry timeout to every call. After the cooldown one probe call goes to the primary (half-open); success closes the breaker and failure re-opens it. The timer is re-armed when the probe starts, so concurrent calls do not all probe. The breaker lives in memory, per process: each process learns about an outage on its own.
  - **Visible, not forced.** A decision made on the fallback is not turned into a referral, because the outcome is the model's honest answer. It is made visible instead. `TextResult` and `StructuredResult` carry `fallback: bool` (the `LLMClient` Protocol is unchanged), each span records `model` and `fallback`, and `CaseState.fallback_models` lists the fallback models that answered, so an underwriter sees "decided on fallback model X".
  - **One model per span.** A span stores the last model that answered and `fallback` is true if any call in it used the fallback. All four agents make one LLM call per attempt, so cost reports price each span by its own model exactly. An agent that made several calls could mix models inside one span, and its tokens would be priced at the last model's rate.
  - **Storage.** Migration 0003 adds `trace_spans.model`, `trace_spans.fallback` and `cases.fallback_models`. Older spans have no model and `fallback = false`.
  - **Configuration.** The fallback is on only when `UW_OPENAI_API_KEY` is set and `UW_FALLBACK_ENABLED` is not false. A key without `UW_FALLBACK_MODEL` fails at startup instead of silently running without a fallback. No default model or price is guessed.
  - **Data protection.** Whenever the fallback answers, the applicant data in the prompt goes to a second vendor. This adds to the redaction and agreement requirements in section 5.
- **Resume rule.** `run_pipeline` resumes a thread that has pending nodes and returns the stored case for a finished one, so completed LLM calls are never repeated. A finished `case_id` does not rerun when the caller sends changed data; amending an application would be a new case version (section 3a).

## 7. Build order this design implies

1. Agents as standalone functions with unit tests on hardcoded input (no state store, no LangGraph).
2. State store and `CaseState` ([06]).
3. Graph with two nodes (intake, enrichment) and tracing on.
4. Add risk scoring, then recommendation, one at a time.
5. Failure handling last.
