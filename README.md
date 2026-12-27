# Private PhD Research Assistant

[![CI](https://github.com/anuvindpramod/Private-PhD-Research-Assistant-/actions/workflows/ci.yml/badge.svg)](https://github.com/anuvindpramod/Private-PhD-Research-Assistant-/actions/workflows/ci.yml)

Find biomedical AI PhD positions, compare requirements and track applications in a local dashboard.
Select two adverts and ask **“Which position covers tuition and pays a monthly stipend?”**
Open the cited passages to check the answer against each advert.

**What stays private?** Your profile, notes, application history and model inference stay on
your machine. [Firecrawl](https://www.firecrawl.dev/) receives your search terms and public
page URLs during a refresh. Keep personal details out of search queries.

## Run locally

### 1. Get the code

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these
commands in a terminal. uv sets up Python 3.12 and the project dependencies.

```bash
git clone https://github.com/anuvindpramod/Private-PhD-Research-Assistant-.git phd-assistant
cd phd-assistant
uv sync --locked --python 3.12
```

You can now [run the offline tests](#testing) without an API key or model downloads.
For live searches and chat, continue below.

### 2. Configure search and download the models

Copy [`.env.example`](.env.example) to `.env` and set `FIRECRAWL_API_KEY` to your
Firecrawl key. Install and start [Ollama](https://ollama.com/download), then run

```bash
ollama pull qwen3:1.7b
ollama pull qwen3-embedding:0.6b
uv run pra setup-check
```

### 3. Start both services

Open two terminals in the project folder. Keep both running.

**Terminal 1 — FastAPI** handles searches, saved data and model requests.

```bash
uv run uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
```

Check [API health](http://127.0.0.1:8000/health). You should see `{"status":"ok"}`.

**Terminal 2 — Streamlit** displays the dashboard.

```bash
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8504 --browser.gatherUsageStats false
```

Open [the dashboard](http://127.0.0.1:8504). An empty inbox is expected on the first run.
Keep both services on your own computer because the private API has no login.

## Try your first search

1. **Find adverts.** Choose one [source](src/private_research_assistant/sources.py) and enter
   `PhD medical image analysis`. Preview the query, then click **Refresh opportunities**.
   Each source uses one search, up to five results and up to three additional page requests.
   Refreshing can spend Firecrawl credits.
2. **Review evidence.** Open a position and expand **Field citations and source passages**.
   Unsupported fields appear as `unknown`. **Needs checking** highlights missing or ambiguous details.
3. **Compare positions.** Tick the rows you want to ask about. Each question searches only
   those adverts. Include the full question each time because chat history is for display only.
4. **Track applications.** Click **Keep selected** to move adverts to **Shortlist**.
   Save your status, application date and notes there. Refreshing preserves these decisions.

If the inbox stays empty, open **Search coverage and extraction notes** to see which pages
were skipped. A missing deadline can still appear for review. Check the original listing
for current availability, eligibility and funding before applying.

## How it works

```mermaid
flowchart TD
    UI[Streamlit dashboard] --> API[FastAPI]
    API -->|Refresh| Search[Firecrawl searches public pages]
    Search --> Extract[LlamaIndex splits adverts into passages]
    Extract --> Check[Extract fields and check them against the text]
    Check --> DB[(SQLite: adverts and decisions)]
    Check -->|Embed new passages| Vectors[(ChromaDB)]
    API -->|Ask about selected adverts| Retrieve[Find relevant passages]
    Vectors --> Retrieve
    Retrieve --> Answer[Qwen3 answers with citations]
    Answer --> UI
```

This is retrieval-augmented generation (RAG). The embedding model turns a question
and passages into vectors so ChromaDB can find similar text. Qwen3 answers using
the retrieved passages. Python checks that citation IDs belong to those passages.
A valid citation can still point to text that does not support the claim.

To follow one request in the code, start with [the dashboard](app.py) and
[API routes](api.py). Follow **Refresh** into [the workflow](src/private_research_assistant/workflow.py)
or **Ask** into [retrieval](src/private_research_assistant/retrieval.py).

The dashboard stores its profile in `data/profile.json` and its databases in `data/tracker/`.
The optional command-line tools use separate saved runs. See `uv run pra --help`.

## Testing

**Offline tests** use temporary data and simulated external calls. From the project folder, run

```bash
uv run --locked --python 3.12 python -m unittest discover -s tests
```

The [verified CI run](https://github.com/anuvindpramod/Private-PhD-Research-Assistant-/actions/runs/52169702091)
passed 121 tests, including ten saved-answer checks. [GitHub Actions](.github/workflows/ci.yml)
also builds the shared Docker image, checks both services and requests the dashboard
from inside the UI container.

**Optional model evaluation.** With Ollama running and both models downloaded, use
`uv run python scripts/evaluate_tracker.py`. It asks ten questions about two synthetic
adverts, including two with missing evidence. Review the answers and passages in
`data/outputs/tracker-model-evaluation.json`. This small exercise cannot establish accuracy on live adverts.

### Check the containers locally

With Docker Compose installed, stop any local dashboard using port 8504 first.

```bash
docker compose build api
docker compose up -d --no-build --pull never --wait
```

Open [Streamlit](http://127.0.0.1:8504). The [Compose configuration](compose.yaml) uses a
separate data volume and leaves Ollama and Firecrawl credentials outside the containers.
Use the native setup above for live searches and chat. Run `docker compose down` to stop
the containers and keep the volume.

## License

[MIT](LICENSE)
