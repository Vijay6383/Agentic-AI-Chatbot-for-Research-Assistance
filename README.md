# Research Assistant

Ask questions about your own documents and get answers that name the page they came from.

This repository is being rebuilt. It started as a chatbot with web search and a Python tool; those two
features are not in this version and come back with the agent (see "What is coming").

## What works now

- Upload a text PDF, a Markdown file or a plain text file (up to 50 MB) through a Streamlit screen.
- Ask a question. The program searches your documents by meaning, gives the best passages to a
  language model and shows its answer with the file and page of each source it cites. If the documents
  do not contain the answer, it says so.
- The language model is Groq (put a `GROQ_API_KEY` in `.env`) or a local Ollama with `qwen3:8b`.
- Everything is stored in Postgres and Qdrant on your own computer.

Limits of this version:

- There is no sign-in. Whoever can reach the API is the same single local user, so the API and the
  screen listen on `127.0.0.1` only. Do not expose them to a network.
- Word files and scanned PDFs are refused with a message. Tables are read as plain text.
- An answer comes from one search and one call to the model. The first answer from a local model can
  take over a minute, because the model has to be loaded.
- Answers and document text are shown as plain text on the screen, so a Markdown link or image in
  them is never made into a link or an image.

## Start it with Docker

You need Docker with Compose. No `.env` file is needed.

```
docker compose up --build
```

Open <http://127.0.0.1:8501>. The first build downloads the packages and the search models, which can
take a few minutes. This starts the screen (8501), the API (8000), Postgres and Qdrant; only the screen
and the API are published, and only on `127.0.0.1`.

For the language model, either copy `.env.example` to `.env` and set `GROQ_API_KEY`, or use Ollama:

- Ollama in Docker: put `DOCKER_OLLAMA_URL=http://ollama:11434` in `.env` (Compose reads that file on
  every system), then run `docker compose --profile local-llm up --build`. This also starts an Ollama
  container and pulls `qwen3:8b` into a Docker volume; the first start waits for that download.
- Ollama already on this computer: run `ollama pull qwen3:8b`. The containers reach it at
  `host.docker.internal:11434`, which works on Docker Desktop (Windows and macOS) as it is. On Linux,
  Ollama listens on `127.0.0.1` only, and the containers come from the Docker network instead, so they
  cannot reach it. Make Ollama listen on an address they can reach, for example `OLLAMA_HOST=0.0.0.0`.
  Be aware of what that exposes: anyone who can reach this computer's port 11434 can then use your
  Ollama, which has no sign-in. Use a firewall, or choose the Docker variant above.

Status: the Docker setup is built and started by the `smoke` job of the checks on GitHub, which uploads a
two-page PDF and asks a question with a scripted stand-in for the model. See the
[runs](https://github.com/Vijay6383/Agentic-AI-Chatbot-for-Research-Assistance/actions/workflows/ci.yml).
It has not yet been run by hand with a real model.

## Start it without Docker

Python 3.12 and [uv](https://docs.astral.sh/uv/) are needed. Keep the packages in a folder named `venv`:

```
uv sync --all-extras          # with UV_PROJECT_ENVIRONMENT=venv in the environment
```

(Today only the `api` and `ui` extras are used; `--all-extras` also installs the ones for later steps.)

Postgres 17 and Qdrant 1.20 must be running at the addresses in `.env.example`. On Windows,
`scripts/dev_services.ps1 start` starts both from programs unpacked in `.local/` (see the script for
what to download). Then, in two terminals:

```
uv run python -m research_assistant.api.app      # the API on http://127.0.0.1:8000
uv run streamlit run ui/app.py                   # the screen on http://127.0.0.1:8501
```

The settings are in `.env.example`; copy it to `.env` to change them. The screen finds the API through
the `API_URL` environment variable (default `http://127.0.0.1:8000`).

## Checks

```
uv run ruff check . && uv run ruff format --check . && uv run mypy src ui
uv run pytest tests/unit                  # no services needed
uv run pytest tests/integration           # needs Postgres and Qdrant
uv run pytest tests/smoke --compose       # builds and starts everything with Docker
```

## What is coming

Sign-in and separate data per user; a background worker; reading Word files and tables with Docling;
search that mixes keywords and meaning with reranking, and a published benchmark of it; an agent that
brings back web search and Python with plots; streamed answers and a saved chat list; summaries of whole
documents; a sandbox for the Python tool; a finished screen.

## Licence

MIT, see `LICENSE`.
