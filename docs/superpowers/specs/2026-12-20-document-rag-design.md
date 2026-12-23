# PRD and design: document question answering for the research assistant

Date: 2026-12-20. Status: approved by the owner on 2026-12-20.

## 1. Why we're building this

The chatbot can search the web and run Python, but it can't answer from a user's own documents. This project adds that: upload a document, ask about it, and get an answer that cites the page it came from.

The finished repo goes on the owner's resume for big tech applications. It has three readers:

| Reader | What they do | What they need |
|---|---|---|
| Recruiter | Skims the README for a minute | What it does, a picture of it working, real numbers |
| Engineer | Clones it and runs it | One command to start, a cited answer within minutes, readable code |
| Interviewer | Asks why it's built this way | Reasons for each choice, backed by measurements |

## 2. What was decided

Decided by the owner:

- Users upload documents, which are embedded and answered from using hybrid search.
- It runs locally from the repo. There is no hosted version.
- Separate services, with Qdrant for search and Postgres for everything else (approach B in section 4).
- Tables are handled properly, using structural chunking.
- The assistant handles whole-document requests such as "summarize this paper".
- The full Docker setup is checked, and the demo recorded, on another computer of the owner's. Nothing is installed on the development server for this.
- The [reference repo](https://github.com/ara-5/Enterprise-Agentic-RAG-Platform) is a source of ideas.

Everything else here is a proposal. The ones most worth checking are in section 14.

## 3. Goals, non-goals and anti-goals

### Goals

1. A user uploads a PDF, Word, Markdown or text file and can ask about it as soon as processing finishes. Other files are not re-indexed.
2. Search combines meaning and keywords, then reranks the results.
3. Questions about tables work: tables keep their rows, columns and headers from upload through to the answer.
4. Answers from documents cite the file and page. If the documents don't contain the answer, the assistant says so.
5. The assistant can summarize a whole document, with page citations.
6. Each user can only reach their own documents and chats.
7. A public benchmark shows how much each search stage contributes, and anyone can rerun it.
8. The existing features keep working: web search, Python with plots, streamed answers and clearing the chat.
9. The whole system starts with one command and works without a GPU or a paid key. Chat needs either a free Groq key or Ollama.

### Non-goals

- Hosting, Kubernetes, single sign-on, or sharing documents between users
- Scanned PDFs. They are detected and rejected with a clear message.
- Reading figures, equations, or tables that are stored as images
- Languages other than English
- A custom web front end. Streamlit stays.
- Training or fine-tuning models

### Anti-goals

The project fails if any of these are true, even if it runs:

- The README claims something the code doesn't do, or quotes a score that can't be reproduced.
- One user can see any part of another user's data.
- A document can make the assistant run code on the host or send data out.
- The owner can't explain a design choice in an interview.
- Code is copied from the reference repo, which has no license file.

## 4. Approaches considered

| | Approach | For | Against |
|---|---|---|---|
| A | One Streamlit app with a local search folder | Quickest to build, no Docker | Large uploads tie up the app; no real separation between users |
| **B** | **Separate services, Qdrant and Postgres** | **Background uploads, strong hybrid search, clear user separation** | **More services; two databases to keep in sync** |
| C | Separate services, Postgres only | One database, simpler deletes | Weaker built-in keyword ranking; we write the hybrid search |

The owner picked B.

## 5. Where things stand today

- The app is one file, `app.py` (222 lines), with no dependency list and no tests.
- It asks Groq for `llama-3.3-70b-versatile`, which Groq shut off for free and developer accounts on 2026-08-16.
- It imports `AgentExecutor` and `create_tool_calling_agent` from `langchain.agents`. LangChain 1.x no longer exports them there.
- It passes a LangGraph `MemorySaver` to `AgentExecutor`, which has no such setting, so the memory described in the README is never used.
- It runs model-written Python directly on the host.
- The README links two screenshots that aren't in the repo.

`app.py` is therefore replaced, not extended. Its user-facing features carry over (goal 8).

## 6. How it fits together

```
                 ┌────────────┐
   browser ────► │ ui         │  Streamlit: sign in, upload, chat
                 └─────┬──────┘
                       ▼
                 ┌────────────┐      ┌──────────────────┐
                 │ api        │ ───► │ sandbox          │  runs Python, no network
                 │ FastAPI    │      └──────────────────┘
                 │ + agent    │ ───► Groq or Ollama, Tavily
                 └─┬────────┬─┘
                   ▼        ▼
          ┌──────────┐  ┌──────────┐
          │ postgres │  │ qdrant   │
          └────▲─────┘  └────▲─────┘
               └──────┬──────┘
                 ┌────┴───────┐
                 │ worker     │  processes uploads, writes summaries
                 └────────────┘
```

| Service | Job |
|---|---|
| `ui` | Shows screens and calls the API. Holds no business logic. |
| `api` | Sign-in, documents, chats, and the agent that answers questions |
| `worker` | Processes uploads, deletions and summaries in the background. It calls the language model for summaries only. |
| `postgres` | The source of truth: users, documents, extracted text and chunks, summaries, jobs, chats, citations |
| `qdrant` | Search index. Can be rebuilt from Postgres at any time. |
| `sandbox` | Runs Python for the agent |

An optional Docker profile adds an Ollama container, for people with no Groq key and no Ollama installed. It downloads a model of about 5 GB and is slow without a GPU, so the README recommends the free Groq key for a first try.

## 7. How each part behaves

### 7.1 Uploading

1. The API checks the file and stores it under a generated ID, never under the user's file name.
2. It creates the document and its job in one Postgres transaction and returns straight away.
3. The worker reads the document's structure, splits it into chunks, embeds them, writes them to both databases, then marks the document `ready`.

Document states are `queued`, `processing`, `ready`, `failed` and `deleting`. Only `ready` documents can be searched.

Rules:

- Limits are 50 MB per file, 1,000 pages per file and 200 documents per user. All are configurable.
- File type is checked from the content, not only the extension.
- Uploading the same file twice returns the existing document. If that document had failed, processing starts again.
- The queue is a Postgres table using `FOR UPDATE SKIP LOCKED`, so there is no extra queue service.
- If a worker dies mid-job, another picks the job up after a timeout. A job gets three attempts, then the document becomes `failed` with a reason the user can understand.
- Files that can't succeed (scanned, password-protected, corrupt, empty) fail immediately without retries.
- Chunk IDs are derived from the document, splitter version and position. A retry overwrites rather than duplicates, and a new splitter version never reuses old IDs.
- The full extracted document, with its pages, headings and tables, is kept in Postgres so documents can be split again later without re-reading the file.

### 7.2 Reading, splitting and embedding

Reading:

- [Docling](https://github.com/docling-project/docling) reads every file type (MIT license). It finds headings, paragraphs, lists and tables. For PDFs it also rebuilds each table's rows, columns and header cells, including tables without borders, which are common in papers.
- Text recognition for scanned pages is turned off.
- If Docling fails on a PDF, a plain text reader takes over. The document still becomes searchable, with the note "tables may be incomplete".

Splitting follows the document's structure:

- Chunks break at headings first, then between paragraphs, lists and tables, then between sentences. The target is about 350 tokens, with a 50-token overlap only where a long passage has to be cut.
- A table is never mixed into the surrounding text. A small table is one chunk, together with its caption and section heading.
- A large table is split between rows, never inside one. Every piece repeats the caption and the header row, so a number never loses its column name.
- Each table chunk holds two versions: the table itself for the language model to read, and a search version that pairs each value with its column name.
- When a piece of a split table is found, the model receives the whole table if it's under about 1,500 tokens. Questions such as "which model scored highest?" need every row.

Citing and embedding:

- Each chunk records its page range and section heading. Table chunks also record the table's number or caption, so a citation can read "paper.pdf, page 8, Table 3". The Sources panel shows the table as a table.
- Word, Markdown and text files have no reliable pages, so they cite the section heading, or the paragraph number if there is none.
- The document title and section heading are added to the text that gets embedded.
- The default embedding model is `BAAI/bge-small-en-v1.5` (67 MB, MIT license), because it runs well on a laptop CPU.
- The Qdrant collection name includes the model and splitter version, so vectors from different setups never mix. A `reindex` command builds a new collection from the extracted text in Postgres, then switches over to it.

### 7.3 Searching

1. **Meaning search** finds the 50 closest chunks by embedding.
2. **Keyword search** finds the top 50 using Qdrant's built-in BM25 index.
3. **Fusion** merges both lists with Reciprocal Rank Fusion, using `k = 60`. The app does this itself, because Qdrant's built-in fusion doesn't report each result's position in the two lists, and the screen shows those.
4. **Reranking** scores the top 20 with `ms-marco-MiniLM-L-6-v2` (80 MB, Apache 2.0). The model has a vote, not the last word: the 20 are ordered by `1/(10 + place in meaning) + 1/(10 + place in keyword) + 1/(10 + place given by the model)`, where a list that doesn't hold the chunk adds nothing and equal sums keep the merged order. The best 6 are kept. The weight was chosen on practice questions; `k = 60` was left out because exact codes drop out of the best 6 with it. `benchmarks/README.md` has the measurements.

These counts are starting values. Any tuning uses the benchmarks' training or development questions, never the test questions.

Keeping users apart:

- Every Qdrant query filters by user and by the selected documents.
- Word-rarity statistics for BM25 are limited to the user's own chunks with Qdrant's `idf` setting. Otherwise other users' files would influence the ranking.
- Chunk text is then loaded from Postgres, which checks the owner and the `ready` state again. A mistake in Qdrant can't expose another user's text.

This needs Qdrant 1.20 or later. The Python client's in-memory mode doesn't support per-user statistics for text queries, so search tests run against a real Qdrant server.

### 7.4 Answering

The agent is a LangGraph graph. The model chooses between four tools, with at most 6 tool calls per question:

- **Document search**, described above
- **Document summary**, described in 7.5
- **Web search** through Tavily
- **Python**, in the sandbox

Behavior:

- Questions about the user's documents use document search first.
- The reranker's scores decide whether the evidence is strong enough. This avoids an extra model call per chunk, which matters on Groq's free plan (100 requests a day, 8,000 tokens a minute).
- If the evidence is weak, the agent can reword the question and search again, up to twice. Weak results are discarded, not carried into later model calls.
- If it still finds nothing, it says the documents don't cover the question. It may then use the web if that's turned on, and labels those results as coming from the web.
- The agent can ask for a web search but can't write the query. A separate step writes it from the user's own messages only, so text hidden in a document can't be sent to Tavily. The cost is that a search can't use details the user hasn't typed.
- General questions can be answered without tools. Those answers are labeled as the model's general knowledge.
- Document answers carry markers such as `[1]`. The server checks that each marker points to a chunk the model was given and removes any that don't.
- Follow-up questions use the chat history stored in Postgres, trimmed to fit the model's limit.

Models:

- With a Groq key, the default is `openai/gpt-oss-120b`. Without one, it's `qwen3:8b` through Ollama. A setting can force either.
- With neither available, uploads and search still work, and the chat explains what to set up.
- A typical document question should use two model calls and under 6,000 tokens, which fits Groq's free per-minute limit. That allows roughly 50 document questions a day.
- When a Groq limit is reached, the app waits if the delay is short. Otherwise it tells the user when to try again.

### 7.5 Summarizing

- A request about a whole document takes this path instead of passage search. The request must point to a specific document. If it's unclear which one, the assistant asks.
- The worker summarizes the document section by section, then combines the results. Page citations carry through and are checked as in 7.4.
- The chat shows progress. The work continues if the user closes the page, and the finished summary is saved, so asking again is instant.
- Groq's free plan makes this slow: about 2 to 3 minutes for a 15-page paper. The assistant gives an estimate before starting anything longer than a minute.
- The limit is about 60,000 tokens, roughly 100 pages. Above that, the assistant suggests asking about a section instead. The limit is configurable.
- Comparing up to three documents uses their summaries plus a search in each.

### 7.6 Deleting

- Deleting a document hides it from search immediately. A background job then removes its vectors, text, saved summary and file.
- Chats that cited it stay, but the stored excerpts are removed and the citation reads "document deleted".

### 7.7 Python sandbox

- It runs in its own container with no network at all. The API reaches it through a shared Unix socket.
- Submitted code runs as a non-root user with no privileges, on a read-only filesystem, with limits on memory, processes and time (10 seconds).
- Nothing from one run is visible to the next.
- It returns printed output and any plots as images. It never receives document files or keys. The agent can write numbers from a table into the code, so "plot Table 3" works.
- Without Docker there is no sandbox, so the Python tool is turned off. It never falls back to running on the host.

### 7.8 Accounts

- Users register and sign in with an email and password. Passwords are hashed with Argon2, and the API issues short-lived signed tokens.
- The first start creates two demo accounts, each with a different openly licensed paper already processed. This lets an engineer get a cited answer without uploading anything, and see that the accounts are separate.
- Demo accounts can be turned off with a setting. The README says they're for local use only.
- Refreshing the browser signs the user out, which is a Streamlit limitation we accept.

## 8. What the user sees

```
┌──────────────────────┬──────────────────────────────────────────────┐
│ demo@example.com     │ Research assistant                [New chat] │
│ [Sign out]           │                                              │
│                      │ You: What dropout rate did they use?         │
│ Documents            │                                              │
│ [ Upload a file    ] │ Assistant:                                   │
│ ☑ paper.pdf          │ They used a rate of 0.1 for the base         │
│   Ready · 15 pages   │ model [1].                                   │
│ ☐ survey.docx        │                                              │
│   Processing 40%     │ ▸ Sources                                    │
│ ☐ scan.pdf           │   [1] paper.pdf, page 8                      │
│   Failed: scanned,   │       "…we apply dropout to the output…"     │
│   no readable text   │ ▸ How this was found                         │
│                      │   meaning #3 · keyword #1 · final #1         │
│ ☑ Also search the web│   search 0.4 s · answer 2.1 s                │
│ Chats                │                                              │
│  Dropout question    │ [ Ask about your documents or anything else ]│
└──────────────────────┴──────────────────────────────────────────────┘
```

- Ticking documents limits the question to those files. With none ticked, all ready documents are searched.
- Turning off "Also search the web" removes the web tool for that chat, so nothing the user types is sent to Tavily.
- "How this was found" shows each source's position at every search stage. It makes hybrid search visible in a demo.
- While the agent works, the chat shows which tool it's using.
- "New chat" replaces today's clear button. It starts fresh and keeps the old chat in the list, where it can be deleted separately.
- Failed documents have a retry button.

## 9. API

| Method and path | Purpose |
|---|---|
| `POST /auth/register`, `POST /auth/login` | Accounts |
| `POST /documents` | Upload; returns `202` with an ID |
| `GET /documents`, `GET /documents/{id}` | List, and check progress |
| `POST /documents/{id}/retry` | Process a failed document again |
| `DELETE /documents/{id}` | Delete |
| `POST /search` | Search only, with scores for each stage |
| `POST /chats`, `GET /chats`, `GET /chats/{id}`, `PATCH /chats/{id}`, `DELETE /chats/{id}` | Chats, and each chat's web setting |
| `POST /chats/{id}/messages` | Ask a question; streams the answer with server-sent events |
| `GET /health/live`, `GET /health/ready` | Health checks |

Asking for another user's document or chat returns `404`, so its existence isn't revealed.

## 10. Security

Uploaded documents are treated as untrusted, because anyone could have written them.

| Risk | Protection |
|---|---|
| Hidden text tells the agent to run harmful code | The sandbox has no network, files or keys |
| An answer contains an image link that leaks data when displayed | Images and raw HTML are removed from answers as they stream. Links stay clickable only if they came from a web search. |
| Hidden text tells the agent to put private content in a web search | Web queries are written from the user's own messages only (section 7.4) |
| A document tells the agent to reveal other users' data | The user's identity comes from the sign-in token. The model can't set or change it. |
| A hostile file crashes the parser | Size, page and time limits; a crash fails one job, not the service |
| Keys leak through the repo | `.env` is ignored by git; `.env.example` has placeholders only |

No prompt-injection defense is complete, and the README will say so. These protections limit what a successful attack can do.

## 11. Proving it works

### 11.1 Search benchmark

- **Data:** SciFact and NFCorpus, two small public datasets from the BEIR benchmark. They come with questions and known correct passages.
- **Compared:** keyword only, meaning only, hybrid, and hybrid plus reranking.
- **Reported:** nDCG@10, Recall@20, MRR@10, and median and 95th-percentile search time, with the hardware used.
- **Same code path:** the benchmark uses the app's own search code, asking for 20 results instead of the app's 6. Reranking only reorders those 20, so it can't change Recall@20. The table will say so.
- **Sanity check:** keyword-only and meaning-only scores are compared with published BEIR results. A large gap means a bug to fix first.

We publish whatever we measure. If reranking or hybrid doesn't help on a dataset, the README says so and explains why.

### 11.2 Answer quality

- About 60 questions on 5 or 6 openly licensed papers. About 20 need a table, and about 10 can't be answered from the papers.
- Table questions are scored separately. They include single values, comparisons between rows, and tables long enough to be split.
- The same questions also run on a simple setup: plain text reading and fixed-size chunks. This shows what structural chunking adds, and we publish the result either way.
- Each question has an expected fact, and the page and exact quote that support it. A script checks that every quote really appears on its page.
- Scores: how often the right page is cited, how often the expected fact appears, and how often the assistant correctly says it doesn't know.
- Summaries aren't scored with a number. The test checks that every citation is valid, and the owner reads each summary against its paper.
- No AI judge is used, so every score can be checked by hand.
- Published scores come from `qwen3:8b` running locally, with the exact model version recorded, so anyone can repeat them for free. Groq results may be added as a comparison.
- A separate set of about 20 questions on different papers, including table questions and unanswerable ones, is used for setting thresholds and prompts. The test questions are never used for tuning.

### 11.3 Automated tests

- Each part on its own, including splitting, fusion and citation checking
- Tables: small, split, borderless and wide ones, checked cell by cell against known contents
- The upload-to-answer path against real Postgres and Qdrant, with a scripted stand-in for the language model
- User separation, for every endpoint that takes an ID and for search
- Failure handling: killing the worker mid-job, bad files, and Qdrant being down
- Documents with hidden instructions, checked against every protection in section 10, including that no document text reaches Tavily
- Summaries: citations, progress, saved results, and the size limit
- Sandbox limits: no network, no writing outside its temporary folder, time and memory limits

GitHub Actions runs these on every push, along with code style and type checks. It also starts the full Docker setup, uploads a file, and gets a cited answer. A small version of the search benchmark fails the build if quality drops by more than 0.02 nDCG@10.

### 11.4 Speed targets

These are targets to measure, not promises:

- A 15-page paper is ready within 1 minute on a laptop CPU, and a 500-page PDF within 15 minutes. With a GPU, 500 pages should take under 5 minutes.
- These come from Docling's [published timings](https://arxiv.org/abs/2501.17887): about 3.1 seconds a page on a CPU and 0.5 on a GPU, with at least half of that saved by turning off text recognition.
- Search with reranking takes under 1.5 seconds at the 95th percentile on a laptop CPU.

## 12. What ends up in the repo

- The working system, started with `docker compose up`
- A rewritten README: what it does, a short recording, the diagram, benchmark tables, how to run it, and known limits
- Short decision records covering Qdrant with Postgres, the Postgres queue, per-user keyword statistics, structural chunking, reranker scores instead of model grading, and the sandbox. They double as interview notes.
- Resume bullet points that use only measured numbers

## 13. Constraints

- **Python:** current LangChain, LangGraph, Streamlit and FastEmbed need Python 3.11 or later. The project uses 3.12. The development machine has 3.10, so 3.12 must be installed alongside it.
- **No Docker on the development machine:** services run directly on Windows for development. The full Docker setup and the sandbox are tested automatically in GitHub Actions. The owner also runs them on another computer with Docker. Both need the branch pushed to GitHub.
- **Disk:** the development machine has about 39 GB free.
- **Permissions:** before downloading anything or pushing to GitHub, the owner is asked, with sizes and sources listed.

Build order. The first step gives a thin version that works end to end, so there is something to show at every point after it:

1. Project setup, automated checks, both databases, and the shortest path from upload to cited answer, with a basic screen
2. Accounts and user separation
3. Full document processing: Docling, structural chunking and tables, background jobs, retries, all file types, deletion
4. Full hybrid search and its benchmark
5. The full agent: web search, rewording, citation checks, streaming, saved chats, summaries
6. The sandbox and plots
7. Finished screens, security tests and the answer-quality test
8. README, recording and decision records. The README is kept accurate at every earlier step too.

## 14. Proposals to check

1. **Docling makes the worker heavier.** It needs PyTorch and about 400 MB of models, and it reads pages much more slowly than a plain text reader. Only the worker carries this, and uploads run in the background.
2. **Small default models.** They favor running anywhere over the best possible scores. The benchmark shows what that costs.
3. **Sign-in with email and password.** It's the simplest way to show real separation between users.
4. **Web search is on by default,** as it is today, with a switch for each chat.
5. **English only.**
6. **Web queries use only the user's own words.** This closes a way for documents to leak data, but makes some follow-up web searches less precise.
7. **Summaries stop at about 100 pages,** because Groq's free plan can't process much more in a day.
8. **Some tables will still come out wrong.** Merged cells can be misread, and a table that continues on the next page is treated as two. The README will list this, and the table questions will show how often it matters.
9. **MIT license.** The public repo currently has none, so others can't legally reuse it.

## 15. Left to the builder

- Table layouts, module structure and library choices not named here
- How the sandbox guarantees a clean state between runs
- The evidence-strength threshold, set using development questions
- Prompt wording, timeouts and retry delays
- Streamlit layout details, within the sketch in section 8
