# Cost and latency analysis (Part 4)

Source: the three captured traces in `docs/traces/` (approve, refer, deny), priced with
`config/pricing.yaml` (`claude-opus-5-5-fast`, USD 8 per 1M input tokens, USD 40 per 1M output
tokens). Reproduce with `uv run python scripts/report_cost.py`.

## Per-case result

| Application | Input tok | Output tok | Latency (s) | Cost (USD) |
|---|---:|---:|---:|---:|
| APP-CLEAN-APPROVE | 7,240 | 1,686 | 6.3 | 0.1254 |
| APP-OLD-ROOF | 7,418 | 2,571 | 9.2 | 0.1622 |
| APP-SEVERE-MULTI-HAZARD | 7,887 | 2,991 | 10.3 | 0.1827 |
| **Mean** | 7,515 | 2,416 | 8.6 | 0.1568 |

Cost is `(input × 8 + output × 40) / 1,000,000`. Latency is the sum of span durations, which equals
end-to-end time because the graph runs the four agents strictly one after another. Every step
succeeded on attempt 1, so no retries are included. A retry would add its own tokens and time.

## Where the time and money go (mean of the three cases)

| Agent | Latency (s) | Share of latency | Cost (USD) | Share of cost |
|---|---:|---:|---:|---:|
| intake_agent | 2.46 | 29% | 0.0538 | 34% |
| enrichment_agent | 0.87 | 10% | 0.0198 | 13% |
| risk_scoring_agent | 2.98 | 35% | 0.0452 | 29% |
| recommendation_agent | 2.30 | 27% | 0.0380 | 24% |

- Output tokens cost 5x input tokens, so output drives both cost and time. Outputs are 24% of
  tokens but 62% of cost (2,416 × 40 = USD 0.097 of USD 0.157).
- Intake is the most expensive step (largest input, about 3,100 tokens, plus the longest output on
  the harder cases). Risk scoring is the slowest (3.0 s mean), because it writes the most reasoning.
- Cost and latency rise together with case complexity: the deny case costs 46% more and takes 63%
  longer than the clean approve, because the model writes more when there are more hazards to explain.

## Conclusion

**Not acceptable for a synchronous real-time use case. Clearly acceptable for an overnight batch.**

**Real-time (an applicant or agent waiting on a screen).** Latency is 6.3 to 10.3 s per case, mean
8.6 s. A user waiting on a form expects an answer in about 2 to 3 s, and responsiveness research
puts the point where people lose focus at about 10 s. Every one of our cases is far beyond the 2 to
3 s target and the worst is over 10 s. Four sequential LLM calls make this structural: even
the fastest single step (enrichment, 0.87 s) uses a third of that budget. The cost itself (about
USD 0.16 per application) is not the problem. Latency is.

It could still serve a real-time flow that shows progress and returns "decision within a minute"
(asynchronous request, then notification). A blocking "instant quote" is not supported by these
numbers.

**Overnight batch.** The same numbers are comfortable:

- Cost: at USD 0.157 per application, 10,000 applications cost about USD 1,570.
- Time: run one at a time, 10,000 cases take 8.6 s × 10,000 = 86,000 s, about 24 hours. That
  misses an overnight window on its own. With 4 parallel workers it takes about 6 hours, and with
  10 workers about 2.4 hours, which fits an 8-hour window. Cases are independent (each has its own
  `case_id` and state), so this parallelism is safe by design. The real limit is the Foundry
  deployment's rate limit, which should be checked before choosing the worker count.
- Latency per case does not matter in a batch, only throughput and total cost.

## Recommendation

Use this pipeline as an **overnight batch / queued workflow**, with the three outcomes (approve,
refer, deny) written back to the case record and referred cases routed to a human underwriter.
If real-time is needed later, the levers, in order of expected gain, are:

1. Risk scoring (35% of latency): shorten its output (the deterministic scorecard in
   `scorecard.py` computes the score; the model needs only a brief rationale).
2. Intake (34% of cost): trim the prompt or move field extraction for already structured input to
   plain code, so the LLM only handles the free-text notes.
3. Run independent work in parallel and use a smaller model for intake and enrichment.

Even with all three, a 3-second target would need a redesign, not tuning.

## Limits of this analysis

- It rests on three cases, one run each. Latency varies run to run with network and model load, so
  treat the figures as typical, not guaranteed. Cost is more stable because token counts vary less.
- Prices are from `config/pricing.yaml` (supplied by the project owner), not estimated here.
- Mock vendor calls run in-process, so real provider latency would add to the enrichment step.
- Re-run `scripts/report_cost.py` after the final `make live-traces` run; the figures above must
  match the traces used for the report PDF.
