# Research Assistant

Ask questions about your own documents and get answers that name the page they came from.

This repository is being rebuilt. It started as a chatbot with web search and a Python tool. The web
search is back, with an agent that decides when to use it; the Python tool still has to come back (see
"What is coming").

## What works now

- Upload a text PDF, a Word file (.docx), a Markdown file or a plain text file (up to 50 MB) through a
  Streamlit screen.
  A background worker reads and indexes it: the screen shows "Waiting to be processed", then the
  progress, then "ready". A file that failed has a "Try again" button; deleting asks first. A job is
  tried three times (after 30 s and 120 s) before the document is marked failed.
- Documents are split along their structure: at headings, between paragraphs and, only in a long
  passage, between sentences. A table is never mixed with text. A large one is split between rows,
  and every piece repeats its caption and header row. A source from a table is named
  ("paper.pdf, page 8, Table 3") and its passage is shown as a table.
- Ask a question. An agent (a LangGraph graph) lets the language model decide what to look up: it
  searches your documents, up to two more times with other words when the first search finds nothing
  useful, and then answers with the file and page of each source it cites. Follow-up questions
  ("And in the South?") are understood from the chat. The server checks every answer: a number that
  belongs to no source is removed, and so are images and the address of every link that does not
  lead to a web page found for this question. Any other web address is broken up by a space, so it
  cannot be clicked, except in a block of code, which is only shown. Email addresses stay as they
  are. If the documents do not contain the answer, it says so. While a document is still being
  processed, a question about it gets that as the answer, and other questions are answered.
- You see what is going on ("Searching your documents…") and then the answer while it is written. The
  chat is saved, with the answers and their sources. Another question, signing out or closing the
  page stops an answer that is still being written; what was written of it stays in the chat, and the
  chat says that it was stopped. The API can also list the saved chats and delete one, and turn the
  web search off for one; the screen has no buttons for this yet, and starts a new chat after each
  sign-in.
- Each answer has a label in the API: from your documents, from the web, from both, from the
  model's own knowledge, or not found.
- Web search, when you put a `TAVILY_API_KEY` in `.env`. It is used when your documents do not
  answer the question. The query is written from what you typed in this chat, never from a document
  or an earlier answer, so a text hidden in a document cannot send anything out. The query goes to
  Tavily. If the web search fails and your documents do not have the answer, the reply says both.
- A search looks by meaning and by keywords, merges the two lists, lets a small reranking model on
  your computer read the best 20, and orders them by all three, one vote each. The best 6 are used.
- `POST /search` on the API (signed in) searches without a language model:
  `{"query": "...", "mode": "hybrid_rerank", "limit": 6}`, optionally with `document_ids`. It returns
  the passages with their place after each stage and their score, and how long each stage took. The
  modes are `keyword`, `meaning`, `hybrid` and `hybrid_rerank`.
- The language model is Groq (put a `GROQ_API_KEY` in `.env`) or a local Ollama with `qwen3:8b`. When
  Groq's limit is reached, the app waits if that takes at most 30 seconds; otherwise it says when to
  try again.
- Everything is stored in Postgres and Qdrant on your own computer.
- People create an account with an email and a password (at least 10 characters) and sign in. Each
  person sees only their own documents and chats; asking for someone else's gives "not found".
  Passwords are stored as Argon2id hashes. A sign-in lasts 60 minutes, and refreshing the browser
  page signs you out.

Limits of this version:

- Anyone who can reach the API can create an account (registration is open, and it says when an
  email is already taken), and there is no HTTPS. So the API and the screen listen on `127.0.0.1`
  only. Do not expose them to a network.
- Sign-in tokens are signed with `JWT_SECRET` (at least 32 characters; see `.env.example`). Without
  one, the API makes a random secret each time it starts and everyone has to sign in again. With
  Docker, put it in `.env`; the containers read it from there.
- PDF, Word, Markdown and text files are read; a file is at most 50 MB and 1,000 pages. A PDF with
  no text layer (a scan) is refused with a message: there is no text recognition. Headings, page
  numbers and tables are read with Docling, in a separate process with a time limit, on the CPU.
  Tables keep their cells. A table that continues on the next page stays two tables, and in a
  PDF of more than 20 pages an unnumbered heading may get a different level in another batch of
  20 pages. If Docling cannot read a PDF, the plain reader takes over and the document says
  "Tables may be incomplete."
- The agent makes at most 6 tool calls for a question, 3 of them searches in your documents and 1 in
  the web. The model reads about 3,000 tokens of passages and 1,500 of the earlier chat, so in a long
  chat it forgets the beginning.
- Ask what a document is about, or for a summary, and the worker reads all of it and writes a summary
  with its pages as sources. It goes on when you close the page, and the chat then has the answer. A
  comparison of two or three documents is made from their summaries and from passages that fit your
  question; if you close the page, the summaries are kept, but you have to ask for the comparison again.
- "What is this document about?" is enough with one document, or with one ticked. With several, the
  program asks which one you mean and lists them, also those that are still being processed. Answer
  with the name, a part of it, or its place in the list ("the second one").
- There is one summary for each document and language model. It is saved, so the second time it is there
  at once, and "in three sentences" gives you the same text. A document can have 60,000 tokens,
  which are roughly 100 pages of a paper; in a longer one, ask about a section, or set
  `MAX_SUMMARY_TOKENS` in `.env` higher, up to 90,000. In a longer document there would be no room
  for a statement from every part of it. Groq's free plan allows 8,000 tokens a minute, so a 15-page
  paper takes 2 to 3 minutes. The screen says about how long it will take.
- A local model sometimes takes a request for a summary for an ordinary question and answers from
  passages. "Summarize" with the name of the file is the surest way to ask.
- The first answer from a local model can take over a minute to begin, because the model has to be
  loaded. The first words are held back until the answer names a source or is some lines long, so a
  short answer can come all at once.
- At most 8 questions are answered at once, and 3 of one person. One more gets a message that asks to
  wait.
- When you stop the API, it finishes the answers that it is writing first. An answer is lost when the
  API crashes or is killed; Docker does that when the API has not ended after 10 seconds. The chat then
  says that the answer was stopped.
- With the web search on but no document uploaded, a local model often answers from its memory
  instead of searching the web. Such an answer has the label "general".
- Documents and questions should be in English. The search models know only English: a question in
  another language about an English document often ends with "Your documents don't cover this
  question."
- The server checks that a cited source exists, not that it says what the answer says. A local model
  in particular can be wrong: open the passage under the answer.
- When very many passages match a question's words equally well, asking it again can bring other,
  equally good ones.
- An answer is shown with its headings, lists, tables and formulas, and its code in boxes of their own.
  An amount in dollars can be taken for the beginning of a formula. Questions, passages, file names
  and the words of an answer that was stopped are shown as plain text, so a link or an image in a
  document is never made into one.

How well the search finds the right passage, measured on two public collections, is in
[benchmarks/README.md](benchmarks/README.md): merging the two searches scored higher on both; the
reranking model, one vote of three, adds little. These differences were not tested for significance,
and the gain from merging on one of them (SciFact) may be chance.

## Start it with Docker

You need Docker with Compose. No `.env` file is needed.

```
docker compose up --build
```

Open <http://127.0.0.1:8501>. The first build downloads the packages, the search models, PyTorch (for
the CPU) and the layout and table models of Docling, about 0.7 GB of models, so it can take quite a
while. This starts the screen (8501), the API (8000), the worker (it processes the files; `docker
compose logs worker`; started again after a crash), Postgres and Qdrant; only the screen and the API
are published, and only on `127.0.0.1`.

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
uv run python docker/download_models.py --docling
```

`--all-extras` also installs the `worker` extra: Docling and PyTorch, which read the files. The
second command downloads the search models and the layout and table models of Docling (about 0.7 GB)
into the models folder (`~/.cache/research-assistant/models` unless `MODELS_DIR` says otherwise).
The search models would download themselves, but Docling's never do: the process that reads a file
works offline, so that nothing in a file can make it fetch anything. Without them the worker
refuses to start and says so. The message, which is also in the log, names the one step that is
needed:

```
The models of Docling are missing. Download them with: uv run python docker/download_models.py --docling
The Docling package is missing. Install the packages with: uv sync --all-extras
A package that Docling needs is missing or broken. Install the packages with: uv sync --all-extras
```

On Linux the worker also needs fonts (the `fonts-liberation` package) for PDFs that don't embed
theirs; without them, headings and footnotes of such a PDF can be lost.

Postgres 17 and Qdrant 1.20 must be running at the addresses in `.env.example`. On Windows,
`scripts/dev_services.ps1 start` starts both from programs unpacked in `.local/` (see the script for
what to download). Then, in three terminals:

```
uv run python -m research_assistant.api.app      # the API on http://127.0.0.1:8000
uv run python -m research_assistant.jobs.worker  # processes the files; without it they stay "queued"
uv run streamlit run ui/app.py                   # the screen on http://127.0.0.1:8501
```

The settings are in `.env.example`; copy it to `.env` to change them. The screen finds the API through
the `API_URL` environment variable (default `http://127.0.0.1:8000`).

## After an update: `reindex`

The search index remembers how it was made: which splitting and which embedding model. It is not
rebuilt by itself.

`research-assistant reindex` is needed after an update that changes the splitting (an installation
from before splitting by structure needs it once) and after a change of `EMBED_MODEL` or `CHUNKER`.
The worker and the API write "A reindex is waiting" to their log when they start. Until you run it:

- After a change of the splitting, everything keeps working: new uploads are split the old way, so
  that they are found.
- After a change of the embedding model, nothing can be searched: questions get a message that
  names the command, and the worker ends with the same message. Run `reindex`, then start the worker
  and the API again. (The Docker images hold the default models only.)

With Docker, after `docker compose up --build -d`:

```
docker compose run --rm worker research-assistant reindex
```

Without Docker, after `uv sync --all-extras`, with Postgres and Qdrant running:

```
uv run research-assistant reindex
```

The app can keep running meanwhile. The command builds the new index from the text in Postgres, then
switches the search to it in one step and removes the old one; questions are answered from the old
index until the switch. If it is stopped, run it again. Only one can run at a time.

`reindex` does not read the files again. A document that was uploaded before Docling was built in has
its tables stored as plain text; upload that file again (delete it first) to get its tables.

## Checks

```
uv run ruff check . && uv run ruff format --check . && uv run mypy src ui benchmarks && uv run mypy --platform linux src ui benchmarks
uv run pytest tests/unit                  # no services needed
uv run pytest tests/integration tests/security   # needs Postgres and Qdrant, and the models above
uv run pytest tests/smoke --compose       # builds and starts everything with Docker
```

## What is coming

A list of the saved chats on the screen; the Python tool with plots, in a sandbox; a finished screen.

## Licence

MIT, see `LICENSE`.
