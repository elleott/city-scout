# City Scout

A multi-agent city guide: a coordinator orchestrates weather, places, and
budget specialists — each with custom tools — to answer compound planning
questions like *“plan a day in Denver under $50, vegetarian, indoors if it
rains.”* Deployed as a container on Cloud Run; all keys live in Secret
Manager.

Full design document: [`../City Scout Project Spec.md`](../City%20Scout%20Project%20Spec.md).

**Status:** Week 5 complete; stretch sessions 1–4, 6 and 7 complete
(spec §10.1; session 5 skipped by choice). All three specialists (weather,
places, budget), the coordinator's full dispatch/reconcile/synthesis
protocol, `MOCK_MODE` fixtures that ship in the image, 146 mocked tests and
the eval matrix below are done. The service is live at the URL in
`../project_url.txt`.

## Layout

```
main.py        FastAPI app: /chat, /health, static frontend
settings.py    the ONLY module that reads environment variables
prompts/       versioned system prompts (one .md per agent)
agents/        BaseAgent loop + all four agents (coordinator dispatches the 3)
tools/         tool registry + specialist tools (pure, deterministic)
fixtures/      recorded API responses — ships in the image (see MOCK_MODE below)
static/        single-page UI: index.html + styles.css + app.js + markdown.js (no build step)
tests/         unit + loop + endpoint tests (no live APIs, ever)
```

## How a request flows

`POST /chat` → `Coordinator.run()` → **parse** (one function call → a
validated `PlanRequest`) → **dispatch** weather ∥ places concurrently via
`asyncio.gather` → **reconcile** (one indoor re-dispatch when the forecast
kills an outdoor plan) → **budget** (sequential: schedule + cost check) →
**synthesize** (one LLM round turns the structured results into prose).

Only the coordinator writes prose; specialists return Pydantic-shaped JSON.
Specialists never talk to each other and a failed seat degrades its section
instead of killing the request. The control flow between the two LLM rounds
is plain Python (no LLM-driven orchestration), which makes it testable with
a scripted fake client.

The flagship query it answers end-to-end:

> plan a day in Denver under $50, vegetarian-friendly, indoors if it rains

## Local development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest pytest-asyncio
cp .env.example .env          # then fill in your keys — .env is gitignored
uvicorn main:app --reload
```

Open http://127.0.0.1:8000 — the chat pane talks to `/chat`.

## Tests

```bash
pytest                 # 130 passed at week 5
```

Tests never touch the network: dummy keys come from `tests/conftest.py`,
the agent loop runs against a scripted fake Gemini client, and `MOCK_MODE=1`
is the fault-injection switch for the eval matrix. Budget tools are pure
logic — exhaustive tests cover travel padding, time windows, price-level
heuristics and over-budget repair; coordinator tests assert the dispatch /
reconcile / budget / synthesis ordering with stub specialists.

Spec §7 mentions an integration test "against live tools"; AGENTS.md forbids
live APIs in tests, so that tension is resolved by keeping every test
fixture-only and running the live queries in the eval matrix *manually*
against the deployed URL (recorded below).

## `MOCK_MODE`

`MOCK_MODE=1` makes the weather and Places tools replay recordings from
`fixtures/` instead of calling out — the insurance policy for spec §7 case 4
("quota exceeded") if free-tier quota dies mid-grading.

- Fixtures live at the **app root**, not `tests/`: `.dockerignore` and
  `.gcloudignore` both exclude `tests/`, so a test-only fixture would never
  reach the container.
- Lookups are keyed most-specific-first (`search_museum_denver` → miss →
  `TOOL_ERROR`). A query with no recording fails honestly instead of
  inventing a city, and results come back flagged `matched_by: "fixture"`.
- Recorded forecasts are re-timed onto the requested date, so a recording
  never hands the model a forecast for the wrong day.

## Reviews and Terms of Service

Google's Places terms don't allow storing raw review text. City Scout never
does: `get_venue_details` doesn't even request reviews in its field mask,
only `digest_reviews` fetches them, and it returns `{pros, cons, sentiment,
sample_quotes}` with the raw text discarded. No file in `fixtures/` contains
a `reviews` array — `tests/test_tools.py::test_no_fixture_stores_raw_review_text`
asserts it.

## Eval matrix

Five canonical queries from spec §7. Expected behaviors are stated in terms
of the *structured* seam (Pydantic results), never the coordinator's prose.
`/chat` returns `reply` plus an optional `structured` object (`plan`, `weather`,
`venues`, `itinerary`, `budget_check`, `reconciliation`); it is omitted when
the coordinator short-circuits or fails, so prose-only clients still work
(spec §10.1 session 1). The live runs below were checked by reading the
answer, while the structure is asserted by the named unit tests and by
`test_chat_returns_structured_sections`. Cases 1, 2, 3 and 5 were run on
**2026-11-23** against the deployed service (HTTP 200 each); case 4 was
reproduced locally with `MOCK_MODE=1`. For the two-turn refinement demo,
send turn 1's `structured.plan` back as `plan` with the `history` pairs;
`test_parse_replays_prior_plan_and_history_on_refinement` asserts that turn 2
keeps the city/date/dietary constraints and changes only the budget.
`POST /chat/stream` delivers the same answer as a final `result` event after
ordered `progress`/`error` events (`test_chat_stream_emits_ordered_events`).
A morning-fine/afternoon-rain forecast exercises the new relocation branch
(`test_partial_infeasibility_relocates_before_any_indoor_swap`); the all-day
rain case still exercises the indoor swap.

| # | Query | Expected structured behavior | Observed (2026-11-23) | Test anchor |
|---|-------|------------------------------|------------------------|-------------|
| 1 | `coffee near me in Portland` | Bare "Portland" is ambiguous → weather tool `TOOL_ERROR` lists candidates; coordinator returns `clarifying_question`, invents no city or itinerary. | "Which Portland do you mean? Candidates: Portland, Oregon … (+5 more)." (36.8s) | `test_bare_portland_is_ambiguous_and_lists_candidates`, `test_specialist_clarifying_question_short_circuits` |
| 2 | `plan a day in Denver under $50, vegetarian-friendly, indoors if it rains` | `PlanRequest{budget=50, dietary=[vegetarian], indoor_if_rain=true}`; weather `feasibility`, places `venues` (≤5, `matched_by` never claims live for a keyword/fixture match), `budget.itinerary.stops` with start/end/travel padding, `BudgetCheck{total, over_under, within_budget, suggested_cuts}`, and a reconciliation note. | Cold/infeasible outdoor → indoor swap; 5-stop itinerary; $86 estimate → two cuts (−$25, −$12) → $49. (106.3s) | `test_rain_triggers_one_indoor_reconciliation`, `test_budget_line_items_show_their_basis`, `test_parse_dispatch_budget_synthesize` |
| 3 | `find me a museum` | Missing city/date → parse returns a clarifying question (or defaults the date to today, city-local); no forecast for a guessed city. | "Which city are you looking to visit?" (2.3s) | `test_parse_error_becomes_a_clarifying_question`, `test_invalid_plan_args_are_not_dispatched` |
| 4 | `MOCK_MODE=1` + the flagship query | Weather/Places replay fixtures; venues flagged `matched_by: "fixture"`; a query with no recording returns an honest `TOOL_ERROR`, never invented data; synthesis still produces a useful answer. | HTTP 200 in 92.0s locally; reply explicitly said the listings were "based on recorded fixture listings." | `test_mock_mode_serves_a_recorded_search_with_no_http`, `test_mock_mode_with_no_recording_is_anhonest_tool_error`, `test_no_fixture_stores_raw_review_text` |
| 5 | `plan a day in Denver under $40 with a restaurant and a museum` | `within_budget=false`, `over_under>0`, non-empty `suggested_cuts`; repair drops the lowest-priority stop first, then tries a cheaper tier — deterministic, no LLM. | $215 total → single-stop options (~$25) suggested. A $10 stress query explained that even one stop exceeds rather than inventing a cheaper venue. (120.4s) | `test_budget_over_drops_lowest_priority_first`, `test_budget_tries_a_cheaper_tier_when_dropping_is_not_enough`, `test_budget_never_drops_everything` |

To run case 4 against the deployed service, add `MOCK_MODE=1` to the skill's
single comma-separated `--set-env-vars` flag and redeploy (fixtures already
ship in the image). Never hand-roll the deploy commands — use the skill.

## Deploy

Ask the coding agent to *deploy City Scout* — it runs the
`deploy-cloud-run` skill (`.opencode/skills/deploy-cloud-run/SKILL.md` at
the repo root), which is the single source of truth for build/deploy
commands. Secrets are
read from Secret Manager at deploy time via `--set-env-vars`; they are never
printed, logged, or committed.

The alternative (`--set-secrets`, pulled by Cloud Run at runtime) is noted
in the spec §6.1 — it shifts the `secretmanager.secretAccessor` grant from
the deployer to the service account.

## Ops notes

- The service is public (`--allow-unauthenticated`), so anyone can spend
  free-tier quota; quota math is in spec §9. The in-memory per-IP limiter in
  `main.py` is now **implemented and tested** (spec §10.1 session 4): five
  chat requests per minute per IP, covering both `/chat` and `/chat/stream`
  (otherwise the SSE endpoint would be a free bypass). The 6th call gets a
  429 JSON response; `/health` and static assets are never counted. It is
  still per-instance, so Cloud Run scaling to multiple containers weakens it;
  the peer address can also be the Cloud Run proxy rather than the end user,
  so treat the bucket as approximate. Use Cloud Armor / the load balancer for
  a real limit. The behavior is pinned by
  `test_rate_limit_covers_both_chat_endpoints`.
- Parse and synthesis stay on `GEMINI_MODEL`; the three specialists and the
  nested review digest use `SPECIALIST_GEMINI_MODEL`. Blank/absent falls back
  to `GEMINI_MODEL`, so the deployed default is unchanged. To actually split
  the models, set `SPECIALIST_GEMINI_MODEL=gemini-3.5-flash-lite` (confirmed
  via `models.list`) in the skill's single `--set-env-vars` flag.
- If a live API dies mid-demo, `MOCK_MODE=1` + recorded fixtures keep the
  walkthrough alive (eval matrix case #4). To run the deployed service that
  way, add `MOCK_MODE=1` to the skill's single comma-separated `--set-env-vars`
  flag and redeploy — the fixtures are already in the image.
- `digest_reviews` declares `@tool(timeout=25)`: it runs a model call
  *inside* a tool, and measured Gemini flash JSON responses take 5–8s,
  past `registry.DEFAULT_TIMEOUT` (5s). The default is unchanged for every
  other tool.

## Submission artifacts

- `../project_url.txt` — deployed URL (filled; verified answering `/health`).
- `../screencast_url.txt` — separate pre-submission artifact, not part of
  session 7. Paste the uploaded walkthrough video URL here before
  submitting.
