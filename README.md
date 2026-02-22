# GitHub Repository Summarizer

A FastAPI service that takes a GitHub repository URL and returns a human readable summary including what the project does, technologies used, and how it's structured.

## Setup & Run

### 1. Clone / unzip the project

```bash
cd repo-summarizer
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your Nebius API key

```bash
export NEBIUS_API_KEY=your_api_key_here
```

### 5. Start the server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

The server will be available at `http://localhost:8000`.

### 6. Test it

```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"github_url": "https://github.com/psf/requests"}'
```

---

## Model Choice

**Model:** `meta-llama/Llama-3.3-70B-Instruct-fast`

This model offers an excellent balance of instruction following accuracy and speed. Its 70B parameter size gives strong comprehension of code and technical content, while being reliably available on Nebius Token Factory. It follows JSON output instructions faithfully, which is critical for structured responses.

---

## Repository Content Handling Strategy

### What's included

1. **Directory tree** — always included (up to 150 entries). This gives the LLM a high-level map of the project without consuming much token budget.
2. **Priority files** — fetched first: README, package manifests (`pyproject.toml`, `package.json`, `go.mod`, `Cargo.toml`, etc.), Dockerfiles, CI configs, and top level source files. These files contain the most signal about what a project does and how it's built.
3. **Secondary files** — other source files, filled in until the ~60,000-character context budget is reached.

### What's skipped

- **Binary/compiled files** (`.pyc`, `.so`, `.dll`, images, videos, fonts, archives)
- **Lock files** (`package-lock.json`, `poetry.lock`, etc.) — large, noisy, zero semantic value
- **Build output directories** (`node_modules/`, `dist/`, `build/`, `target/`, `__pycache__/`)
- **Hidden files** (`.git/`, `.DS_Store`, etc.) with exceptions for useful config samples
- **Large data files** (`.csv`, `.parquet`, `.pkl`, etc.)

### Why this approach

The core insight is that **README + manifest files + directory structure** cover ~80% of what you need to understand a project. READMEs explain purpose; manifests reveal dependencies and language ecosystem; the directory tree exposes architecture. Source files fill in implementation details when budget allows.

Individual files are truncated at 3,000 characters to prevent one large file from crowding out others, and the total prompt is capped at ~60,000 characters to stay comfortably within the model's context window.

---

## API Reference

### `POST /summarize`

**Request:**
```json
{"github_url": "https://github.com/owner/repo"}
```

**Response:**
```json
{
  "summary": "Human-readable description of the project...",
  "technologies": ["Python", "FastAPI", "httpx"],
  "structure": "The project is organized with..."
}
```

**Error response:**
```json
{"status": "error", "message": "Description of what went wrong"}
```

### `GET /health`
Returns `{"status": "ok"}` useful for liveness checks.
