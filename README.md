# Teamium Bot

Production backend service for Teamium AI-powered document Q&A. Documents are uploaded via API, stored and embedded in PostgreSQL with pgvector, and queried using semantic search + Groq LLM.

## Tech Stack

- **Database**: PostgreSQL + pgvector (vector similarity search)
- **Embeddings**: all-MiniLM-L6-v2 (384 dimensions, runs locally)
- **LLM**: Groq API — Llama 3.3 70B
- **Framework**: FastAPI + Uvicorn
- **Deployment**: Docker

## Project Structure

```
app/
  main.py             Application entry point, middleware
  routes.py           API endpoint definitions

rag/
  service.py          Core business logic (upload, delete, list)
  vectorstore.py      PostgreSQL pgvector operations
  retriever.py        Semantic search + reranking
  generator.py        LLM answer generation
  chunker.py          Document text chunking
  loader.py           File parsing (.md, .docx, .txt, .pdf)
  embeddings.py       Sentence-transformers wrapper

utils/
  config.py           Environment variable management
  logger.py           Structured JSON logging
```

## Setup

### 1. PostgreSQL Database with pgvector

1. Install PostgreSQL with pgvector extension
2. Create a database:
```sql
CREATE DATABASE teamium_kb;
\c teamium_kb
CREATE EXTENSION IF NOT EXISTS vector;
```
3. Run the setup script:
```bash
psql -U postgres -d teamium_kb -f setup.sql
```

This creates:
- `kb_documents` — document registry
- `kb_chunks` — text segments with FK to documents
- `kb_embeddings` — vector(384) with FK to chunks
- `match_chunks()` — function for similarity search

### 2. Environment Variables

```bash
cp .env.example .env
```

| Variable | Required | Description |
|----------|----------|-------------|
| `ENVIRONMENT` | No | Environment: development or production (default: development) |
| `DEBUG` | No | Enable debug mode (default: false) |
| `DB_HOST` | Yes | PostgreSQL host (default: localhost) |
| `DB_PORT` | Yes | PostgreSQL port (default: 5433) |
| `DB_NAME` | Yes | Database name |
| `DB_USER` | Yes | PostgreSQL username |
| `DB_PASSWORD` | Yes | PostgreSQL password |
| `DB_SSL_MODE` | No | PostgreSQL SSL mode: prefer, require, disable (default: prefer, forced to require in production) |
| `GROQ_API_KEY` | Yes | API key from console.groq.com |
| `GROQ_BASE_URL` | No | Groq API base URL (default: https://api.groq.com/openai/v1) |
| `GROQ_MODEL` | No | Default: llama-3.3-70b-versatile |
| `EMBEDDING_MODEL` | No | Default: sentence-transformers/all-MiniLM-L6-v2 |
| `TOP_K` | No | Number of chunks to retrieve (default: 5) |
| `MAX_CONTEXT_CHARS` | No | Maximum context characters for LLM (default: 12000) |
| `MAX_UPLOAD_MB` | No | Maximum file upload size in MB (default: 25) |
| `LLM_TIMEOUT` | No | LLM timeout in seconds (default: 30) |
| `API_SECRET_KEY` | Yes (production) | Secret for endpoint authentication (required in production) |
| `CORS_ORIGINS` | No | CORS origins: "*" for dev, comma-separated list for production (default: *) |
| `RATE_LIMIT_PER_MINUTE` | No | Rate limit per IP per minute (default: 60) |
| `MAX_REQUEST_SIZE` | No | Maximum request size in bytes (default: 10485760 = 10MB) |

### 3. Run Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 4. Docker Deployment

**Development:**
```bash
docker build -t teamium-bot .
docker run -d --env-file .env -p 8000:8000 teamium-bot
```

**Production:**
```bash
# Set environment to production in .env
ENVIRONMENT=production

# Build and run with production settings
docker build -t teamium-bot .
docker run -d \
  --env-file .env \
  -p 8000:8000 \
  --health-cmd="python -c \"import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health', timeout=5)\"" \
  --health-interval=30s \
  --health-timeout=10s \
  --health-retries=3 \
  teamium-bot
```

**Production Deployment Checklist:**
- [ ] Set `ENVIRONMENT=production` in .env
- [ ] Set `API_SECRET_KEY` to a strong random value
- [ ] Configure `CORS_ORIGINS` to specific domains (not "*")
- [ ] Ensure PostgreSQL uses SSL (DB_SSL_MODE=require is automatic in production)
- [ ] Use a reverse proxy (nginx/traefik) for SSL termination
- [ ] Configure proper logging aggregation
- [ ] Set up monitoring and alerting
- [ ] Use environment-specific secrets management

## API Reference

Base path: `/api/v1`

All endpoints (except `/health`) require the `X-API-Key` header.

### Health Check

```
GET /api/v1/health
```

Returns document count, chunk count, model info.

### Upload Document

```
POST /api/v1/upload
Header: X-API-Key: <your-secret-key>
Body: multipart/form-data with field "file"
```

Accepts `.md`, `.docx`, `.txt`, `.pdf`. Parses, chunks, embeds, and stores in database. If the same file name exists and content changed, it replaces the old version.

**Response:**
```json
{
  "status": "indexed",
  "file_name": "guide.md",
  "title": "User Guide",
  "chunks_created": 12
}
```

### List Documents

```
GET /api/v1/documents
Header: X-API-Key: <your-secret-key>
```

Returns all indexed documents with metadata.

### Delete Document

```
DELETE /api/v1/documents/{file_name}
Header: X-API-Key: <your-secret-key>
```

Removes document and all associated chunks/embeddings from database.

### Query Knowledge Base

```
POST /api/v1/query
Header: X-API-Key: <your-secret-key>
Content-Type: application/json

{"query": "How to add a project phase?"}
```

**Response:**
```json
{
  "answer": "To add a project phase...",
  "sources": [{"chunk_id": 42, "source": "guide.md", "score": 0.87}],
  "suggestions": ["Can you explain this in simple terms?"]
}
```

## How It Works

1. **Upload** — File is parsed into text blocks, split into ~900 char chunks preserving paragraph boundaries
2. **Embed** — Each chunk is encoded into a 384-dim vector using all-MiniLM-L6-v2
3. **Store** — Document metadata, chunks, and embeddings saved to PostgreSQL (3 tables)
4. **Query** — User query is embedded, pgvector finds similar chunks, results are reranked by keyword overlap
5. **Generate** — Top chunks + query sent to Groq LLM, which answers strictly from context
