# Document Q&A — RAG Application

Upload a document and ask questions through a FastAPI API. The service embeds
overlapping text passages, stores them in SQLite, and ranks them by cosine
similarity to the question embedding. This allows relevant passages to surface
even when a question uses different wording. The answer model receives only
the top-ranked passages and returns citations with exact excerpts and PDF page
numbers. The API falls back to an insufficient-evidence response when the model
provides no valid citations. Citations help users verify answers but do not
guarantee that every generated claim is supported.

## Run locally

Use Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` and copy the
configuration with `Copy-Item .env.example .env`.

Set `OPENAI_API_KEY` in `.env`, then run:

```bash
python -m uvicorn app:app
```

Open [Swagger UI](http://127.0.0.1:8000/docs).

1. Upload a PDF with selectable text, a UTF-8 TXT file, or a Markdown file using
   `POST /documents`. Save the returned `document_id`.
2. Use `POST /documents/{document_id}/questions` with
   `{"question": "What does the document say about refunds?", "top_k": 5}`.
3. Check the returned `sources` against the answer. PDF page numbering starts at 1.

The API accepts files up to 5 MiB and documents up to 300 passages. The vector
search is an exact scan over one document. SQLite persists extracted text and
embeddings across restarts. OpenAI receives document text for embedding, then
the question and selected passages for generation. Run the app locally with
documents you are authorized to transmit. The API has no authentication.
