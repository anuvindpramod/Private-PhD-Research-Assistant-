# Private Research Assistant

Find biomedical AI PhD adverts, compare requirements and track applications in a
private Streamlit dashboard. Select one or more adverts to ask a question such as
“Which of these positions states a monthly stipend?” The answer links back to
the passages retrieved from the selected adverts.

**Current status** — The Streamlit frontend and FastAPI backend run locally.
The offline suite passes 121 tests. [Docker packaging and GitHub Actions](#roadmap)
are next. The public demo and cloud deployment are still planned.

[Setup](#setup) · [Run locally](#local-application) · [Verification](#verification) · [Roadmap](#roadmap)

## Architecture

```mermaid
flowchart LR
    UI[Streamlit] -->|POST /refresh| A[FastAPI background job]
    UI -->|GET /refresh/job_id| P[FastAPI job status]
    A --> P
    A --> B[Firecrawl search and bounded scrapes]
    B --> C[Advert text and LlamaIndex chunks]
    C --> D[Parser or Qwen3 extraction]
    D --> E[Evidence checks and profile matching]
    E --> F[Qwen3 embeddings for new text]
    F --> G[(ChromaDB evidence)]
    E --> H[(SQLite facts and user decisions)]
    H --> I[FastAPI dashboard]
    I -->|Inbox and shortlist| UI
    UI -->|POST /ask| J[Selected-position retrieval]
    G --> J
    J --> K[Qwen3 answer and citation checks]
```

FastAPI runs each manual refresh. Firecrawl searches public websites, LlamaIndex
splits adverts into passages, and Ollama runs `qwen3:1.7b` and
`qwen3-embedding:0.6b` locally. SQLite keeps application decisions separate from
scraped facts. ChromaDB stores the vectors used for retrieval. The original CLI
remains available for diagnosis and historical runs.

## Local Application

After [setup](#setup), open two terminals in the project root. Start FastAPI in the first.

```bash
uv run uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
```

Check [API health](http://127.0.0.1:8000/health) or inspect [the routes](http://127.0.0.1:8000/docs).
Leave that terminal running and start Streamlit in the second.

```bash
uv run streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open [the tracker](http://127.0.0.1:8501). Streamlit calls FastAPI using HTTPX.
It defaults to `http://127.0.0.1:8000`. To change the address, set `PRA_API_URL`
in the Streamlit terminal. Keep both services local. The API exposes private
profile data and notes without authentication.

Previewing queries is free of Firecrawl calls. Clicking Refresh starts one job.
Streamlit checks its progress every two seconds. While it runs, you can browse
saved positions. Editing and chat resume when it finishes. Use one API worker
because the job ID and lock live in memory. Restarting FastAPI loses the current
job status. Check the last saved report before starting another search.

1. Select one source (the default), or explicitly choose up to three, and refresh
   manually. Each selected source makes one search (at most five results) and at
   most three additional advert scrapes. The total limits appear before refresh.
   Preview the queries before refreshing. By default, short research themes from
   the private profile rotate one place per manual refresh, with one query per
   source. A custom query overrides this rotation. Clearing the profile's query
   list restores source defaults. More sources
   take longer and consume more Firecrawl credits; there are no automatic retries
   or purchases.
2. Review the Inbox or Needs checking view. Needs checking lists specific missing
   information or ambiguous wording; general application reminders remain visible
   in every position's details. Keep useful positions or dismiss them.
3. In Shortlist, save application status, date applied and notes.
4. Select one or several rows to ask about their evidence. Each question is
   independent; chat history is displayed but not used to interpret follow-ups.

`workflow.refresh()` calls collection, chunking, extraction, matching and storage
directly. The app extracts before embedding accepted adverts to avoid storing
irrelevant pages. It prefers the jobs.ac.uk parser and uses local-model extraction
for other individual-advert formats. Listing pages supply links, not combined rows.
Candidate links are prioritized by private topic matches before spending the scrape
budget. Within the same topic-match category, explicit method-development wording
and then untracked links take priority. Clearly
labelled postdoc-only/faculty roles are skipped; explicit PhD/postdoc alternatives
remain candidates. Pages already returned by search are
reused instead of scraped again. The coverage report shows links left unvisited by
the budget and source links for extraction failures; a failed extraction is not
proof that an advert is unsuitable. Known Academic Positions navigation, taxonomy and neighbouring-job sections
are removed from advert evidence; other sources may still contain boilerplate.
Pages left empty after cleaning are skipped before loading the model.

SQLite stores scraped facts separately from user decisions. Updates preserve the
shortlist, application status and notes. URL normalization removes tracking parameters
and preserves vacancy identifiers, including FindAPhD's bare `?p123` form;
different URLs are not merged by title. Confirm an alternate URL in the details panel
only after checking it represents the same vacancy.

Matching uses visible topic phrases and conservative explicit-exclusion rules.
Topic matching uses whole phrases and simple plurals, not arbitrary substrings.
Method phrases and biomedical context are separate groups:

| Signals found | Research label |
| --- | --- |
| A core method and biomedical context | Core method + biomedical context |
| Related ML and biomedical context | Related ML + biomedical context |
| Methods without biomedical context | Method match; medical link unclear |
| Biomedical context without methods | Biomedical context; ML unclear |

Methods-only and context-only candidates are retained for review, not excluded by
this ranking. Words such as calibration or robustness need an additional ML phrase
to count as a core-method signal. Method-development wording is a tie-breaker, not
proof of novelty. Assessments are recomputed locally when the page reruns.
Research fit is an inference from keyword matches, not an admission prediction.
Formal admission requirements, international funding eligibility and sufficient
local living costs require checking; the app does not automatically browse all
university admission pages or infer GPA conversions. Unknowns stay visible.
Recognized negated or contradictory restriction wording stays available for manual
review. These are limited text rules, not complete language understanding. An empty
Needs checking view does not establish admission or funding eligibility.

For yearless deadlines, the tracker retains the date used to infer the year and
shows the interpreted date beside the original source text. The reference survives
unchanged refreshes and unrelated text edits; a changed deadline uses its new crawl
date. Older records fall back to their first-seen date. This is a stated assumption,
not confirmation of the university's intended year.

### Private Data and Storage

- `data/profile.json`: private profile, editable method/context phrases and research
  queries; ignored by Git. Edit these in the app's Private research profile panel.
  Full background text is retained for your reference, not automatically adjudicated.
- `data/tracker/`: SQLite records and a separate incremental Chroma collection;
  ignored by Git. Existing CLI databases are not modified or imported automatically.
- Unchanged adverts are not re-embedded. Changed adverts reuse embeddings for identical
  passages, replace their current evidence and delete superseded vectors.
- Dismissal hides a position immediately. Cleanup deletes its text, vectors and
  tracking record while retaining URL identities to suppress rediscovery. Chroma may
  retain allocated disk space; deletion does not guarantee immediate file shrinking.
- Shortlisted evidence is kept after expiry. Missing from a search is not proof of closure.
  A title-and-link-only archive and legacy database cleanup remain future work.
- Only the research query is sent to Firecrawl, alongside source/request settings.
  Background, grades, citizenship, notes and application status stay local.
  Both language models run through local Ollama.

The app reports partial refresh failures; adverts saved before a failure remain saved,
and existing decisions remain intact. No refresh is scheduled. This single-user local
app must not be exposed publicly without authentication and a separate security review.

## Capabilities

- Collect public web evidence from curated sources.
- Parse and index retrieved text.
- Extract structured opportunities with citations.
- Generate answers using retrieved context and check returned citation IDs.
- Check that extracted values match normalized excerpts in cited chunks.

Unsupported values become `unknown`. The browser app tries model extraction for
unsupported individual-advert formats; the legacy CLI requires `--llm-fallback`.

## Setup

Requires Python 3.12+, uv, and Ollama for the live RAG path.
The tests run without an API key or model download after installing dependencies.

```bash
uv venv
uv sync
cp .env.example .env
```

Edit `.env` and add your Firecrawl API key.

Model settings follow one order: the process environment overrides `.env`,
and `.env` overrides defaults in `config.py`. Blank model names are rejected;
outer spaces are removed. `load_dotenv` loads `.env` into the process environment
without replacing existing values. Restart the command after editing `.env`;
in a long-running Python session, previously loaded values remain until cleared.
`setup-check`, `index`, and `ask` use the same settings. The disk check is a
minimum free-space check, not a guarantee that new model downloads will fit.

Changing the embedding model requires rebuilding the index before asking questions.
`pra ask` rejects a different model name rather than comparing incompatible vectors.
The check tolerates outer spaces and an omitted `:latest` tag; it does not verify
model file contents. It never rebuilds or deletes data automatically.

Pull the two local models:

```bash
ollama pull qwen3:1.7b
ollama pull qwen3-embedding:0.6b
```

Reuse already-installed models. During refresh, Qwen stays loaded across extraction
batches for one advert, then is explicitly unloaded before embedding starts.
Extraction reads up to four new passages per call and repeats the first passage
for context in later batches; it still reads every passage. Embedding and standalone
chat calls unload their models after each request to reduce memory pressure.
The refresh report records collection, extraction, indexing and total elapsed time.
Generation uses temperature zero and disables thinking, but output is still not
guaranteed deterministic or correct.

Then check readiness:

```bash
uv run pra setup-check
```

## Historical CLI Workflow

```bash
uv run pra crawl
uv run pra index
uv run pra extract
uv run pra ask "Which active AI PhD opportunities are fully funded?"
```

To extract and validate an existing indexed crawl:

```bash
uv run pra extract
uv run pra inspect opportunities
```

To inspect saved artifacts and retrieved context:

```bash
uv run pra inspect raw --limit 3
uv run pra inspect chunks --query "fully funded" --limit 3
uv run pra ask --show-context "Which active AI PhD opportunities are fully funded?"
```

For a repeatable local test that does not use Firecrawl or Ollama:

```bash
uv run python -m unittest discover -s tests
```

## CLI Commands

- `pra setup-check` checks Python, disk space, Ollama, required models, Firecrawl key, and AI dependencies.
- `pra crawl` searches the six curated public sources and stores raw markdown locally.
- `pra index` chunks the raw crawl output and indexes it into ChromaDB with local Ollama embeddings.
- `pra extract` produces an opportunity table using a structured parser for supported advert pages. The experimental `--llm-fallback` option enables local model extraction for other pages.
- `pra ask "<question>"` retrieves evidence and answers with chunk/source citations.
- `pra inspect raw|chunks|opportunities` displays saved pipeline artifacts.

`eval`, `demo`, and `status` are no longer CLI commands. The test suite includes
the ten saved-answer fixture checks and synthetic extraction cases. `extract`
still checks textual support and deadlines before saving results; `inspect`
lets you read the saved results. These checks are not a RAG accuracy benchmark.

## Historical CLI Data Flow

1. `pra crawl` asks Firecrawl to search the curated source sites and save page text under `data/raw/`.
2. `pra index` splits that text into smaller chunks, gives each chunk an evidence id, embeds each chunk with Ollama, and stores the vectors in ChromaDB.
3. `pra ask` embeds your question, retrieves similar chunks from ChromaDB, and gives only those chunks to Qwen3.
4. `pra extract` reads the indexed chunks and fills a structured opportunity table from known page formats, with optional Qwen3 fallback for harder pages.
5. Extraction retains only values matching normalized text in cited chunks (URLs may match source metadata or links). Other values become `unknown`; rows without a supported title are excluded.
6. The test suite compares saved fixture answers with expected values and references, and tests extraction on synthetic adverts.

## Verification

The three checks below answer different questions.

| Check | What it measures |
| --- | --- |
| Offline suite, 121 tests | Checks extraction, filtering, persistence, API and dashboard behaviour with temporary data and simulated external calls. |
| Ten saved-answer cases within that suite | Compare stored values and references against fixtures without running a model. |
| Separate local Ollama evaluation | Uses two synthetic adverts, eight answerable questions and two questions with missing evidence. See [the evaluation command](#development). |

The evaluator currently checks whether retrieved evidence belongs to the selected
advert. A passage from the right advert can still miss the answer. Passage-level
retrieval metrics are planned.

### Test coverage and earlier live observations

- Tests cover persistence, unchanged-text embedding reuse, selected
  evidence isolation and Streamlit shortlist/dismiss/application-form interactions.
  Position details and the table use the same current research-fit assessment;
  displaying it leaves the stored advert and application decisions unchanged.
- Regression checks cover negated restrictions, explicit PhD/postdoc alternatives,
  yearless deadlines across restart and refresh, empty-page skipping and distinct
  Inbox/Needs checking views. These use temporary data and mocked model responses;
  no new live crawl or model evaluation was run for the 6 December fixes.
- Synthetic relevance examples check that method-plus-biomedical adverts outrank
  medical-only text and that missing biomedical context remains reviewable. Query
  rotation, preview agreement, private-profile editing and unchanged request limits
  are tested. These checks do not measure relevance on real search results.
- The separate real-model synthetic run extracted both sample adverts and passed
  all ten expected-text/citation/abstention checks. Manual review confirmed the
  eight answers against their source passages and both unsupported-question abstentions.
- Fresh collection: an initial search returned no results; a separately approved
  shorter-query search collected three advert pages using three additional scrapes.
  Two rows passed extraction and textual-support validation; one was rejected.
  These are review candidates, not established personal fits or admission eligibility.
- One fresh-advert answer was manually checked against its cited funding passage.
  Candidate-link prioritization was added after this live collection and is covered
  by regression tests, not an additional live crawl.
- A paired local timing check on the same three saved public pages took 65.11s
  with the earlier batch/loading settings and 38.43s with the revised settings
  (six extraction calls reduced to four). Both runs saved two rows and rejected
  one; excerpt checks passed. This excludes collection time and is one comparison,
  not a general speed guarantee. One eligibility field changed to `unknown`.
  Manual review found a qualification word incorrectly used as funding in both
  runs; a subsequent targeted check now clears that value. Extraction and matching
  remain fallible. The new multi-source controls have not been tested with a fresh
  paid crawl or a representative set of relevant/missed positions.
- Streamlit and FastAPI passed a local HTTP check with an isolated tracker and
  simulated search. The check loaded a sample advert, switched views and followed
  one refresh through completion. Separate integration tests use simulated model
  answers. These checks do not measure live retrieval quality.

These are small controlled checks, not a claim of general answer accuracy. Earlier
development runs exposed citation-copying failures and an Ollama embedding-process
crash; short source aliases, concise prompts and releasing models before switching
between extraction and embedding were introduced to address these issues.
Resource-related model failures remain possible.

### Earlier CLI Results

The saved crawl dated 2026-09-04 contains 37 documents and 375 evidence chunks.
Re-extraction on 2026-09-05 returned 2 opportunities with matching source excerpts,
active as of the crawl date. All 28 unit tests and 10/10 saved-answer fixture
consistency checks passed. Synthetic extraction tests execute the actual parser
and validator. These results do not measure overall RAG answer accuracy.

A local smoke check on 2026-09-05 retrieved the Newcastle advert as the top
result and returned its stated GBP 21,805 allowance plus 100% home fees with a
matching citation. Manual review confirmed the funding excerpt but found
additional sentences without individual citations. This single check does not
establish end-to-end answer accuracy.

Example extracted rows:

| Title | Institution | Country | Deadline | Funding |
| --- | --- | --- | --- | --- |
| PhD Scholarship in Human Navigation, Artificial Intelligence and Neuroscience for Human-Centric Urban Mobility | Technical University of Denmark | Denmark | 15th September 2026 | Based on Danish collective agreement; open to UK, EU, and international students |
| PhD Studentship in Computer Science: Policy-Compliant Secure AI | Newcastle University | unknown | 10th October 2026 | £21,805 tax-free annual living allowance plus 100% home fees covered |

## Current Limitations

- Textual support checks verify excerpt presence, not factual truth or whether an excerpt refers to the correct vacancy. Review original adverts before applying.
- Answer checks require citations and reject IDs outside retrieved context; they do not verify every claim's meaning. Unverified answers are withheld with a clear message.
- Missing/rolling deadlines are allowed by policy, not confirmed open. Invalid deadlines are excluded. Results describe crawl-date snapshots, not current availability.
- Countries require explicit country text. Queries now target broader biomedical-AI interests globally, but existing source coverage remains uneven.
- Small local models can miss relevant evidence. Model extraction uses bounded batches covering all chunks, but can still omit fields or reject valid adverts.
- Supported URL patterns identify individual adverts conservatively. Site changes can cause missing candidates; unsupported pages are reported, not recursively crawled.
- Selected-position chat uses complete passages within a context budget, not every passage. Comparisons may miss evidence. Too-large selections ask you to select fewer positions.
- Firecrawl collection requires a hosted API key, although model inference, embeddings, indexing, retrieval, and evaluation run locally.
- Saved-answer fixture checks do not establish the accuracy or freshness of live advertisements.
- Re-indexing the same run replaces its existing collection. A failed rebuild may require another `pra index`; rebuilding is not transactional.

## Development

Run the tests with `uv run python -m unittest discover -s tests -v`.
Index integration tests use a temporary Chroma database and fake embeddings;
they check library integration, not semantic retrieval accuracy. They skip when
the AI dependencies are absent. Tests do not require Firecrawl or Ollama calls.

Opt-in actual-model evaluation:

```bash
uv run python scripts/evaluate_tracker.py
```

This uses two explicitly synthetic adverts, real Ollama extraction/embeddings/answers,
a temporary tracker, eight answerable questions and two unsupported questions.
It writes `data/outputs/tracker-model-evaluation.json` for manual source review.
Expected-text and citation checks are separate from semantic correctness; this is
not a representative accuracy benchmark. The ten saved-answer fixture checks remain
in the ordinary test suite and do not call models.

Unexpected library and programming errors retain their Python tracebacks.
Expected failures such as missing saved data, network errors, and malformed
model output have targeted handling. `pra setup-check` reports missing
dependencies; model creation no longer repeats that check. Extraction requires
a valid crawl date in its saved manifest instead of substituting today's date.

## Curated Sources

The first version searches:

- jobs.ac.uk
- FindAPhD
- EURAXESS
- Academic Positions
- ELLIS jobs
- PhD Scanner

Collection is restricted to these configured sources; coverage depends on source availability and page format.

## Data Policy

Live crawl data, Chroma indexes, model files, credentials, generated outputs, caches, and local notes are excluded from Git. The repository contains source code, synthetic demo inputs, evaluation fixtures, tests, documentation, and dependency metadata.

## Repository Layout

```text
src/private_research_assistant/
  workflow.py               Manual refresh orchestration
  tracker.py                SQLite decisions and incremental Chroma evidence
  matching.py               Private profile and explicit fit/uncertainty rules
  cli.py                    Command entry points
  config.py                 Settings, .env loading, and Ollama model setup
  sources.py                Source sites and search queries
  crawl.py                  Firecrawl requests and saved public pages
  indexing.py               Chunk, embed, and store evidence
  retrieval.py              Retrieve chunks and answer with citations
  extraction.py             Produce evidence-backed opportunity rows
  structured_extractors.py  Parse supported advert formats
  models.py                 Opportunity fields and data conversion
  evidence.py               Citation and excerpt checks
  dates.py                  Deadline parsing and filtering
  inspection.py             Display saved data
  paths.py                  Local data locations
  setup_check.py            Check dependencies and local readiness
  demo.py                   Shared synthetic advert chunks for tests
tests/                       Unit tests for the evidence pipeline
  test_evaluation.py        Ten saved-answer fixture consistency checks
api.py                       FastAPI routes, tracker access and refresh job status
app.py                       Streamlit interface and HTTPX requests
scripts/evaluate_tracker.py  Opt-in real-model check on synthetic adverts
```

## Roadmap

1. **Docker and Compose.** Build one Python image from the locked dependencies.
   Run FastAPI and Streamlit as separate services. Keep private data, credentials
   and models outside the image. Only the API needs writable tracker storage.
2. **GitHub Actions CI.** On pushes and pull requests, run offline tests from the
   checkout, build on Linux and start both services with disposable data. Verify
   both health endpoints and a request from the UI container to the API. Keep
   model inference and paid searches out of CI.
3. **Retrieval evaluation.** Label supporting passages in multi-passage adverts.
   Compare Qwen3 Embedding and Nomic on the same questions and chunks, using a
   separate index for each model. Report Recall@3, mean reciprocal rank, latency
   and examples of missed evidence. Evaluate abstention separately.
4. **Read-only public demo.** Let visitors filter synthetic adverts and inspect
   recorded questions, answers, passages and citations, including a case with
   insufficient evidence. Label recordings clearly. Serve only demo data and
   routes, with no private profile, application history, Firecrawl access or live
   Ollama dependency.
5. **Hosting and deployment.** Assess AWS capacity and costs for the demo,
   verify a manual release and rollback, then automate delivery of a tested image
   with approval. The private tracker stays local.

Broader discovery, an archive of titles and links, and autonomous actions remain
outside this release.

## License

Released under the MIT License.
