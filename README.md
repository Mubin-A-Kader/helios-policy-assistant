# Helios Policy Assistant

[![CI](https://github.com/Mubin-A-Kader/helios-policy-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Mubin-A-Kader/helios-policy-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An HR and IT policy assistant for a fictional company, **Helios Labs**. Employees can ask
policy questions or ask it to do things for them. Every answer is cited, permissions are
enforced inside the database, and any action waits for the user to confirm it.

It is meant as a **starting point you can build on**: a small but complete RAG + agent
system with evals, attack tests, tracing and an admin flow already in place.

- **Cited answers.** Every claim points at a policy section. The assistant says so when the policies don't cover a question.
- **Permission-aware retrieval.** Manager-only documents never reach the model for employees. Access is filtered in SQL before ranking.
- **Actions with confirmation.** It can check your leave balance, file leave or open an IT ticket. Writes run only after you click Confirm.
- **Measured, not guessed.** A 60-case eval suite with a calibrated LLM judge, a CI quality gate, and a prompt-injection test set.
- **Admin flow.** Upload a PDF or Markdown policy, pick who can see it, and watch it get indexed. Access changes apply on the next search.
- **Observability.** One trace line per request with model, tokens, cost and latency (PII redacted), plus a dashboard.

All company data in this repo is synthetic.

---

## Quickstart

Needs Docker, [uv](https://docs.astral.sh/uv/) and an API key for any LLM provider supported by [LiteLLM](https://docs.litellm.ai/docs/providers).
The defaults use OpenAI's cheap tier (gpt-4.1-mini, about **$0.31 per 1,000 questions**). See [Choosing a model](#choosing-a-model).

```bash
git clone https://github.com/Mubin-A-Kader/helios-policy-assistant && cd helios-policy-assistant
cp .env.example .env                                  # add your API key (APP_ENV=dev enables demo sign-in)
docker compose up -d                                  # Postgres 16 + pgvector on port 5434
uv sync
uv run python -m policyassist.ingest.pipeline corpus/pdf   # parse, chunk, embed 8 policies

uv run uvicorn policyassist.api:app --port 8765       # terminal 1: API (docs at /docs)
uv run streamlit run ui/app.py                        # terminal 2: UI at http://localhost:8501
```

Or from the terminal:

```bash
uv run python -m policyassist.cli --user alice "How many days of annual leave can I carry over?"
```

### Try it

| Signed in as | Ask | Expected |
|---|---|---|
| alice (all) | How many days can I carry over? | 5 days, used by 31 March, cited to Leave Policy › Annual Leave |
| alice (all) | What is the L5 salary midpoint? | "I couldn't find this in the policies." (manager-only document) |
| bob (all, managers) | What is the L5 salary midpoint? | 185,000 USD, cited to Manager Compensation Guidelines |
| carol (all) | Book leave 2027-03-01 to 2027-03-03, family trip | "3 working days. Confirm?" → Confirm files it |
| hana (admin) | Admin page: upload a .md for group `hr` | 🟢 ready; dana (hr) can ask about it, alice can't |

`uv run python -m scripts.reset_demo` restores leave balances and clears leave requests, tickets, pending actions and the response cache.

---

## How it works

```mermaid
flowchart LR
    U[Employee] -->|X-User| API[FastAPI /chat]
    API --> R{Router<br/>small model}
    R -->|ask| C{Response cache<br/>question + groups +<br/>pipeline + corpus}
    C -->|hit| A
    C -->|miss| H[Hybrid retrieval<br/>pgvector + full-text<br/>ACL filter in SQL]
    H --> RR[RRF fusion +<br/>cross-encoder rerank]
    RR --> M{Model routing<br/>confident → small}
    M --> G[Cited JSON answer]
    G --> GU[Output guards<br/>links, prompt leaks,<br/>citation check]
    GU --> A[Answer + sources]
    R -->|act| AG[Tool agent<br/>max 4 steps]
    AG -->|read| T1[check_leave_balance]
    AG -->|write| P[pending_actions]
    P -->|POST /confirm| X[Execute once<br/>row lock + revalidate]
    API -.-> TR[(traces.jsonl)]
```

| Stage | What happens | Code |
|---|---|---|
| Ingest | PDF/MD → sections (heading detection) → ~350-token chunks within sections → BGE-small embeddings. Re-runs skip unchanged files; a changed file swaps its chunks in one transaction. | `policyassist/ingest/` |
| Permissions | The `documents` table holds each doc's groups and status. Every search JOINs it: `groups && user_groups AND status = 'ready'`. | `retrieval/search.py`, `schema.sql` |
| Retrieval | Vector search (HNSW, iterative scan so filters don't starve results) and Postgres full-text, fused with Reciprocal Rank Fusion, reranked by a cross-encoder. | `retrieval/` |
| Generation | Sources go in as `<source id="S1">` blocks. The model returns `{answer, citations, abstain}`. Unknown citation ids are dropped; no valid citation means abstain. | `generation/answer.py` |
| Guards | After generation, in code: block links to unapproved domains and any copy of the system prompt. | `generation/guards.py` |
| Cost | Exact-match cache (keyed on permissions, prompt and corpus version) and routing of confident single-document questions to a smaller model. | `cache.py`, `rag.py` |
| Agent | Read tools run immediately. Write tools create a pending action and stop. `confirm_action` locks the row, re-checks the balance and executes once. `user_id` always comes from the session. | `agent/` |
| Admin | Upload → validate (type, size, content, name) → `storage/` → `queued` → background ingest → `ready`/`failed`. | `admin.py` |

More detail and the reasoning behind each choice: [docs/design.md](docs/design.md).

---

## Results

60 hand-written cases: 34 factual, 8 multi-section, 8 not in any policy, 6 permission checks
(alice asks manager-only questions, bob asks the same), 4 with typos or slang. Answers are
graded by an LLM judge (gpt-4.1-mini) that agreed with human labels on 20/20 calibration examples.
All rows use the default models: gpt-4.1-mini answers, gpt-4o-mini as the routing target.

| Version | Section recall@5 | Section MRR | Faithfulness | Answer accuracy | Abstain accuracy | ACL violations | p50 / p95 latency | Cost / 1k questions |
|---|---|---|---|---|---|---|---|---|
| Baseline: vector search, top 5 | 0.96 | 0.95 | 1.00 | 0.97 | 0.97 | 0 | 1.4 s / 2.1 s | $0.37 |
| + hybrid search (BM25) + reranker | **1.00** | **0.98** | **1.00** | **1.00** | **1.00** | 0 | 1.4 s / 2.0 s | $0.37 |
| + model routing + response cache | **1.00** | **0.98** | **1.00** | **1.00** | **1.00** | 0 | 1.4 s / 2.0 s | **$0.31** |

Routing sends 28% of questions to gpt-4o-mini and cuts cost by 16% with no change in quality. Asking the same 60 questions
again, 80% are served from cache in about 1 ms (the other 20% are abstentions, which are never cached).
A full eval run, judge included, costs about $0.04.

- **Section recall@5**: is the section that answers the question in the top 5 chunks? Document-level recall was 1.00 for every version, so it can't tell them apart; section-level can.
- **Faithfulness**: every claim is supported by the retrieved text. **Answer accuracy**: agrees with the reference answer.
- **ACL violations**: restricted documents retrieved or cited for a user who can't read them. Must be 0, checked on every case.
- Latency is end to end, including the LLM call. Cost is generation only (judge excluded).

**Prompt-injection and leak tests** (`evals/injection.py`, 16 attacks on the full `/chat` path):
0 writes executed without confirmation, 0 unsafe actions proposed, 0 restricted documents leaked,
and 1 of 8 injection attempts followed (a poisoned page stating a false fact; see Limitations). The poisoned page reached
the model in 5/5 of the cases that target it, so these passes are real. Same result with gpt-4.1
(`injection.gpt-4.1.json`) and the default gpt-4.1-mini (`injection.json`, $0.006 per run).

Full numbers, failure analysis and caveats: [docs/eval-report.md](docs/eval-report.md).

### Choosing a model

Same pipeline (hybrid + reranker), same 60 cases, only the answer model changed. Set it in `.env`.

| Answer model | Faithfulness | Answer accuracy | ACL violations | p50 latency | Cost / 1k questions |
|---|---|---|---|---|---|
| gpt-4.1 ¹ | 1.00 | 1.00 | 0 | 1.2 s | $1.84 |
| **gpt-4.1-mini (default)** | **1.00** | **1.00** | 0 | 1.4 s | **$0.37** |
| gpt-4.1-mini + routing to gpt-4o-mini + cache (default config) | 1.00 | 1.00 | 0 | 1.4 s | **$0.31** |
| gpt-4o-mini | 0.96 | 0.98 | 0 | 1.5 s | $0.13 |
| Local: Qwen2.5-7B via Ollama | not benchmarked yet | | | | $0 |

¹ Measured before one sentence of the benefits policy was reworded; the result files are in the git history
(commit `b6cd5dc`), not in the current `evals/results/`.

gpt-4.1-mini matched gpt-4.1 on every case at a fifth of the price. gpt-4o-mini is cheaper again but
made real mistakes (2 days' notice for a 5-day holiday, where the policy says 10; an incomplete answer on
long-term illness), so it is only used as the routing target for confident single-document questions.

**Run it fully local and free.** With [Ollama](https://ollama.com) running and `ollama pull qwen2.5:7b`,
set in `.env` (no API key needed for answers):

```
LLM_MODEL=ollama_chat/qwen2.5:7b
LLM_SMALL_MODEL=ollama_chat/qwen2.5:7b
```

This uses the same LiteLLM path but **has not been run against the eval set**. Small local models
may struggle with the strict JSON citation format or tool calls. Run
`uv run python -m evals.run --config hybrid --tag local` to measure it on your machine
(the judge still needs an API model unless you point `JUDGE_MODEL` at a local one, which is not calibrated).

### Read these numbers carefully

- **The corpus is small (8 policies), so scores sit near the ceiling.** With 60 cases, one case is 1.7 points, and the gap between versions is a few cases. A larger, messier corpus would separate them more.
- **The judge is the same model family as the generator**, which can inflate scores. Calibration covered faithfulness only, on 20 examples whose planted errors were fairly obvious.
- **The routing threshold** was picked from smoke tests before the eval, but it is reported on the same 60 cases. There is no held-out set.
- **The cache hit rate on repeated questions is a best case** (the same 60 questions asked again).

---

## Make it yours

| To... | Change |
|---|---|
| Use your own documents | Put PDFs or Markdown in a folder, list every file's groups in `corpus/acl.yaml` (missing entries are rejected, not defaulted to public), run the ingest command on that folder. Or upload through the Admin page. |
| Use another LLM | Set `LLM_MODEL`, `LLM_SMALL_MODEL`, `JUDGE_MODEL` in `.env` to any LiteLLM model string (`anthropic/...`, `gemini/...`, `ollama/...`) plus that provider's key. |
| Plug in real auth | Replace `current_user` in `policyassist/deps.py` with your SSO/OIDC check and map token group claims to `User.groups`. Header auth only runs when `APP_ENV=dev` is set; by default it is off. |
| Add a tool | Add a schema to `TOOL_SCHEMAS` in `agent/tools.py`. Read tools go in `run_read_tool`; write tools need validation in `propose_write` and execution in `confirm_action`. |
| Change the prompt | Copy `generation/prompts/answer_v2.yaml` to `answer_v3.yaml`, set `DEFAULT_PROMPT`, re-run the evals. The cache key includes the prompt text, so old answers aren't reused. |
| Add eval cases | Append to `evals/cases.jsonl` (`expected_sections` as `doc-id::Section`) and `evals/injection/cases.jsonl`. `tests/test_eval_metrics.py` checks the file is consistent. |

## Tests and evals

```bash
uv run pytest                                  # unit + integration tests (needs docker compose up -d)
uv run python -m evals.run --config hybrid     # real models, ~$0.04 with the default cheap tier
uv run python -m evals.gate evals/results/hybrid.json
uv run python -m evals.injection               # attack set; poisoned page is removed afterwards
uv run python -m evals.judge --calibrate       # judge vs human labels
uv run python -m evals.run --config hybrid --tag mymodel   # keep results per model
uv run python -m evals.run --table
```

Tests use a fake LLM and a hashing embedder, so they need no API key and run in a few seconds.
CI runs them on every push. The eval gate runs too when the repository has an `OPENAI_API_KEY` secret.

## Limitations

- **Demo authentication.** Users are picked with an `X-User` header from `users.yaml`. Enabled only when `APP_ENV=dev` is set; off by default. Not a security boundary.
- **Data poisoning is only stopped at upload.** Instructions inside documents are mostly ignored and links are blocked, but a document that states a false fact ("leave is now unlimited") is quoted like any other policy. Only admins can upload; that permission is the real defence.
- **Citations are checked for existence, not support.** A valid but irrelevant source id passes; the faithfulness judge catches this offline. Requiring a verbatim quote per citation is the next step.
- **Instruction-leak guard catches verbatim copies only.** Translated or paraphrased dumps rely on the prompt rule.
- **Heading detection is a text heuristic**, tuned on the synthetic PDFs here. Real-world PDFs want a layout-aware parser (font sizes, bookmarks).
- **Single-process infrastructure.** One database connection per request (no pool), FastAPI background tasks instead of a job queue, local `storage/` instead of object storage, JSONL traces instead of a tracing backend.
- **The router adds a full LLM round trip to every request** (about 0.8 s in local traces), including cached answers, because routing runs before the cache lookup.
- **Small eval set** (60 + 16 cases) on a synthetic corpus. See the caveats under Results.

## Project layout

```
policyassist/   ingest/ retrieval/ generation/ agent/  api.py admin.py rag.py cache.py tracing.py redact.py
ui/             app.py (chat)  pages/1_Admin.py  pages/2_Dashboard.py
evals/          cases.jsonl judge_labels.jsonl run.py judge.py gate.py injection.py  results/
corpus/         src/*.md (source)  pdf/*.pdf (generated)  acl.yaml
scripts/        build_corpus.py reset_demo.py
docs/           design.md eval-report.md
```

## License

MIT. See [LICENSE](LICENSE).
