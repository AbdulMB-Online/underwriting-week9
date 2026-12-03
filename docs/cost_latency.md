# Cost and latency analysis (Part 4)

Source: the three captured traces in `docs/traces/` (approve, refer, deny), priced with
`config/pricing.yaml` (`claude-opus-5-5-fast`, USD 8 per 1M input tokens, USD 40 per 1M output
tokens). Reproduce with `uv run python scripts/report_cost.py`.

## Per-case result

| Application | Input tok | Output tok | Latency (s) | Cost (USD) |
|---|---:|---:|---:|---:|
| APP-CLEAN-APPROVE | 7,238 | 1,724 | 6.7 | 0.1269 |
| APP-OLD-ROOF | 7,410 | 2,621 | 9.4 | 0.1641 |
| APP-SEVERE-MULTI-HAZARD | 7,870 | 2,786 | 9.6 | 0.1744 |
| **Mean** | 7,506 | 2,377 | 8.6 | 0.1551 |

Cost is `(input × 8 + output × 40) / 1,000,000`. Latency is the sum of span durations, which equals
end-to-end time because the graph runs the four agents strictly one after another. Every step
succeeded on attempt 1, so no retries are included. A retry would add its own tokens and time.

## Where the time and money go (mean of the three cases)

| Agent | Latency (s) | Share of latency | Cost (USD) | Share of cost |
|---|---:|---:|---:|---:|
| intake_agent | 2.35 | 27% | 0.0528 | 34% |
| enrichment_agent | 0.84 | 10% | 0.0196 | 13% |
| risk_scoring_agent | 3.09 | 36% | 0.0446 | 29% |
| recommendation_agent | 2.31 | 27% | 0.0382 | 25% |

- Output tokens cost 5x input tokens, so output drives both cost and time. Outputs are 24% of
  tokens but 61% of cost (2,377 × 40 = USD 0.095 of USD 0.155).
- Intake is the most expensive step (largest input, about 3,100 tokens, plus the longest output on
  the harder cases). Risk scoring is the slowest (3.1 s mean), because it writes the most reasoning.
- Cost and latency rise together with case complexity: the deny case costs 37% more and takes 44%
  longer than the clean approve, because the model writes more when there are more hazards to explain.

## Conclusion

**Not acceptable for a synchronous real-time use case. Clearly acceptable for an overnight batch.**

**Real-time (an applicant or agent waiting on a screen).** Latency is 6.7 to 9.6 s per case, mean
8.6 s. A user waiting on a form expects an answer in about 2 to 3 s, and responsiveness research
puts the point where people lose focus at about 10 s. Every one of our cases is far beyond the 2 to
3 s target and the worst is within 0.4 s of 10 s. Four sequential LLM calls make this structural: even
the fastest single step (enrichment, 0.84 s) uses a third of that budget. The cost itself (about
USD 0.16 per application) is not the problem. Latency is.

It could still serve a real-time flow that shows progress and returns "decision within a minute"
(asynchronous request, then notification). A blocking "instant quote" is not supported by these
numbers.

**Overnight batch.** The same numbers are comfortable:

- Cost: at USD 0.155 per application, 10,000 applications cost about USD 1,550.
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

1. Risk scoring (36% of latency): shorten its output (the deterministic scorecard in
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
