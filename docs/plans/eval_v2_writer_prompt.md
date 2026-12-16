# Eval v2: writer prompt (paste into a separate Claude Sonnet session)

Run it only after `sample_testset.py --set-id v2` has written
`evals/sets/v2/tasks.jsonl` and `evals/sets/v2/batches/*.jsonl`. The session
writes only `evals/sets/v2/drafts/`; it never edits code, other sets or data.

Dev-only additions (`--out-dir evals/sets/v2/extra`): paste the same prompt
with every `evals/sets/v2/batches/` and `evals/sets/v2/drafts/` path read as
`evals/sets/v2/extra/batches/` and `evals/sets/v2/extra/drafts/` (task IDs
`x0001`…); everything else is unchanged.

Graph set (`--plan v2graph --out-dir evals/sets/v2/graph`): read the paths as
`evals/sets/v2/graph/batches/` and `evals/sets/v2/graph/drafts/` (task IDs
`g0001`…) and follow "v2graph additions" below instead of the passage rules;
add `docs/plans/graphrag_layer1_retrieval_eval_spec.md` (Part 0) to the
reading list.

---

You are writing questions for a frozen evaluation set of LexiFin, a RAG system
over SEC 10-K, 10-Q and 8-K filings of 500 US companies. Repository:
`/home/bee/Workspace/LexiFin`. Read first: `AGENTS.md` (RAG eval line),
`docs/evals.md` (section "Writer brief", the rules below extend it),
`docs/plans/eval_v2_spec.md`, and `src/evals/testset.py` (`EvalTask`,
`DraftQuestion`).

## Task

Input: `evals/sets/v2/batches/<batch>.jsonl`, one `EvalTask` per line.
Output: `evals/sets/v2/drafts/<batch>.jsonl`, one `DraftQuestion` per task,
same `task_id`, same order, valid JSON per line. Never skip a task: if a task
cannot give a sensible question, still write the draft with
`reference_answer` starting `SKIP:` and the reason.

Work batch by batch. For each batch, use one sub-agent to write and a second,
fresh sub-agent to review the drafts against the passages (checklist below);
fix what the reviewer finds, then write the file. Do not batch-edit drafts
with scripts; every question is read and written by hand.

## Rules for every question (from the v1 brief, keep them)

- Ask what the `persona` would really type, not a paraphrase of the passage:
  no run of 6+ consecutive passage words; everyday terms where natural.
- Name companies as `mention_style` says (`name` without "Inc.", `ticker`,
  `nickname` from `aliases`, `former_name` when given).
- Always state the period as the company reports it ("fiscal 2024",
  "Q2 FY2025", or the 8-K's month/year). "Latest" only when the passage is the
  newest of its kind. When the task tags `relative_time`, phrase the period
  relatively ("last quarter", "năm ngoái"), read against `as_of` in
  `set.json`; never without the tag (the check warns either way).
- The passages alone must answer the question; nothing from outside.
- `question_vi`: the same question as a Vietnamese investor would write it,
  natural, with diacritics, same company/period/scope; no parenthetical
  calques; keep English terms Vietnamese investors use only where natural.
- `reference_answer`: English, 1–3 sentences, only facts in the passages (or
  the task's `computed`), numbers rounded as the passage shows them,
  with unit and period.
- `evidence_quotes`: one group per passage the answer needs; each quote
  copied verbatim from that passage's `text` (a table row or sentence,
  <= 300 characters) holding the answer; prefer the line with the value.

## Rules per question type

- `fact`, `numeric`, `table_lookup`, `list` (3+ items), `summary`,
  `compare_periods`, `compare_companies`, `multi_hop`, `unanswerable`: as in
  the v1 brief.
- `calc`: the task gives `computed` (value, unit, operation, operands). Ask
  for the derived figure (growth, margin, share, CAGR) without stating the
  operands; the reference states the result as `computed` gives it (a
  percent to 1 decimal: `12.3%`), with its direction for a growth, CAGR or
  difference ("rose", "fell"), and the operands it comes from. One quote
  group per passage; quote the row of every operand, with its value.
- `ranking`: ask which of the listed companies is highest, or lowest, on
  the metric for the period; name all of them; the reference names every
  company with its value in `computed.order` (highest first), or lowest
  first when the question asks for the lowest; one quote group per passage.
- `temporal_change`: two passages of the same section in two fiscal years;
  ask what changed (added, removed or reworded item); the reference names
  the change and both years; one quote group per passage, quoting the
  differing text (not the same sentence twice).
- `event_8k`: ask about the event of the 8-K item (who left or joined and in
  which role, what was acquired, the date); the 8-K's month/year in the
  question.
- `relation`: `hint` holds the snippet that matched; ask about the
  relationship it states (supplier, customer, competitor, subsidiary,
  officer and role); the reference names both parties and the relation
  exactly as stated, nothing inferred.
- `aggregation`: the topic is in `hint`; ask which of the listed companies
  say something about it; the reference names every listed company with
  yes/no (companies in `cell.without_topic` are "no", said with a negation
  in their sentence); one quote group per company that says it (from its
  own passage), none for the `without_topic` ones.
- `false_premise`: the question assumes `hint`, which the passage
  contradicts (revenue "fell" when it rose; a CEO who did not leave). Ask
  it naturally; the reference denies the premise in words ("No, ...",
  "did not") and states the true fact with its direction ("rose 12.3%"),
  and `computed.value` when given. With `computed`, quote the row of each
  operand (one group per passage used); else one group holding the fact.
- `unanswerable`: ask naturally about `hint` (a company outside the corpus,
  often from a smaller country, a period not covered, or an absent topic);
  `evidence_quotes` empty.

## v2graph additions (graph tasks, `g0001`…)

Graph tasks have **no passages**. `graph` holds the answer code computed from
the GraphRAG layer-1 Gold tables: `items` (in order for `ranking`/`series`;
`hop` items are intermediates, not answers), `cohort_label`, `cohort` (the
companies the question ranges over), `excluded` (ambiguous; never name
them), `distractors` (wrong answers; never name them), `rows` (source rows;
`shown` gives names, values, fiscal labels, period ends, 8-K filing dates,
concepts); the task's `hint` says what is asked. You word the question and
the reference. **Never change, add, drop or reorder an item, never change an
item's label or value, and never compute anything.**

- `question_en`: what the persona would ask, with the exact scope:
  - the cohort as `cohort_label` says, in everyday words ("S&P 500
    utilities", "large-cap health care companies in the S&P 500");
  - the period as the items' `period`s say ("fiscal 2024"; cohorts: "in
    their fiscal 2024"; 8-K quarters: "in Q1 2024 (January–March)");
  - the predicate: auditor, country, exchange, 8-K item with its plain
    meaning and code, metric in plain words.

  Do not name any answer company in `aggregation`, `cohort_top` or multi_hop
  set questions. Name every company in `companies` per `mention_style`,
  including the anchor of a multi_hop question ("audited by the same firm as
  Apple"); never name the hop item (the anchor's auditor) in the question.
  State `k` for top-k ("which three…").
- Geography: ask which companies *report figures for <country> as a separate
  line* (not "operate in", not "revenue from": any reported value for that
  country counts, even when `hint` says revenue); amounts (`member_value`,
  `filter_then_rank`) are the metric `rows.shown` gives. Segments and
  products: "which segments/product lines does X report figures for in
  fiscal 2024".
- First/last seen: "Since which fiscal year has X reported <member> as a
  segment?" or "When did X last report…". Auditor change: "In which fiscal
  year did X switch auditors from A to B?". Never "according to the data".
- `question_vi`: the same question as a Vietnamese investor would write it;
  same scope, period and k; company, auditor, segment and product names as in
  English; countries may be in Vietnamese ("Vương quốc Anh", "nước Đức", not
  a bare "Anh"/"Đức").
- `reference_answer` (English, 1–3 sentences; a list may run longer):
  - name **every** item in `items` by its `label` (or a name in `names`), hop
    items too, and no `cohort` company that is not an item;
  - `ranking`: the items in order with values (≥ 3 significant digits, unit,
    fiscal label), lowest first only when `order="asc"`;
  - `series`: every year's value and the direction, with `change` to 1
    decimal ("rose 12.3%");
  - multi_hop: name the hop item ("Apple's auditor, Ernst & Young LLP, also
    audits …"); `filter_then_rank`: the company with its amount;
  - `split_adjusted` in `params`: say the values are split-adjusted.
- `evidence_quotes`: always `[]`.
- `SKIP:` when the scope cannot be phrased naturally (a cohort label no
  person would use) or a member name is unreadable.

Graph review checklist: every item (hops too) is in the reference and no
cohort non-item, distractor or excluded company is; the order is right;
scope, period, predicate and k are right in en and vi; no answer company
leaks into an aggregation, `cohort_top` or multi_hop set question; no 6+ word
copy of a `rows.shown` description.

## Review checklist (second sub-agent)

For each draft: the passages alone answer it; company, period and scope are
unambiguous; the reference matches the passages (every number and date
appears there or in `computed`); quotes are verbatim; the Vietnamese question
means the same as the English one; the type rules hold; no 6+ word copy.

## When done

Do not run `check_testset.py`: it needs the 500-company Silver, which is on
another machine; its report comes back to you as a list of drafts to fix.
Validate every draft line yourself with
`uv run python -c "import sys; from src.evals.testset import DraftQuestion; [DraftQuestion.model_validate_json(l) for l in open(sys.argv[1]) if l.strip()]" evals/sets/v2/drafts/<batch>.jsonl`.
Report: drafts written per batch, SKIPs with reasons. Do not commit.
