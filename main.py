import os
import re
import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ValidationError
from typing import Optional
import json

app = FastAPI(title="GitHub Repo Summarizer")

NEBIUS_API_KEY = os.environ.get("NEBIUS_API_KEY")
NEBIUS_BASE_URL = "https://api.studio.nebius.com/v1"
MODEL = "meta-llama/Llama-3.3-70B-Instruct-fast" # "meta-llama/Meta-Llama-3.1-8B-Instruct-fast"

# Files/dirs to skip
SKIP_DIRS = {
    "node_modules", ".git", "__pycache__", ".pytest_cache", "venv", ".venv",
    "env", "dist", "build", ".next", ".nuxt", "coverage", ".nyc_output",
    "target", "vendor", ".gradle", ".idea", ".vscode", "eggs", "*.egg-info",
    "site-packages", ".tox", ".mypy_cache", ".ruff_cache"
}

SKIP_EXTENSIONS = {
    # Binary/compiled
    ".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib", ".exe", ".bin",
    ".o", ".a", ".lib", ".class", ".jar", ".war", ".ear",
    # Images/media
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".webp", ".bmp",
    ".mp3", ".mp4", ".wav", ".avi", ".mov", ".mkv",
    # Archives
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    # Lock files (handled by name too)
    ".lock",
    # Fonts
    ".ttf", ".woff", ".woff2", ".eot", ".otf",
    # Data files (large)
    ".csv", ".parquet", ".feather", ".h5", ".hdf5", ".pkl", ".npy", ".npz",
    # DB
    ".db", ".sqlite", ".sqlite3",
    # Minified
    ".min.js", ".min.css",
}

SKIP_FILENAMES = {
    "package-lock.json", "yarn.lock", "poetry.lock", "Pipfile.lock",
    "composer.lock", "Gemfile.lock", "cargo.lock", "pnpm-lock.yaml",
    ".DS_Store", "Thumbs.db", ".gitignore", ".gitattributes",
    ".editorconfig", ".prettierrc", ".eslintrc", "CHANGELOG.md",
    "CHANGES.md", "CONTRIBUTORS.md", "AUTHORS.md", "PATENTS",
}

# Priority files to include first
PRIORITY_FILES = [
    "README.md", "README.rst", "README.txt", "readme.md",
    "pyproject.toml", "setup.py", "setup.cfg", "Cargo.toml",
    "package.json", "go.mod", "pom.xml", "build.gradle",
    "requirements.txt", "Pipfile", "Gemfile", "composer.json",
    "Dockerfile", "docker-compose.yml", "docker-compose.yaml",
    "Makefile", "CMakeLists.txt",
    ".github/workflows",
]

MAX_CONTEXT_CHARS = 60000
MAX_FILE_CHARS = 3000


class SummarizeRequest(BaseModel):
    github_url: str


def parse_github_url(url: str) -> tuple[str, str]:
    """Extract owner and repo from GitHub URL."""
    pattern = r"github\.com/([^/]+)/([^/\s#?]+)"
    match = re.search(pattern, url)
    if not match:
        raise ValueError(f"Invalid GitHub URL: {url}")
    owner, repo = match.group(1), match.group(2)
    repo = repo.rstrip("/").replace(".git", "")
    return owner, repo


def should_skip(path: str) -> bool:
    """Determine if a file/dir should be skipped."""
    parts = path.split("/")
    for part in parts:
        if part in SKIP_DIRS:
            return True
    
    filename = parts[-1]
    if filename in SKIP_FILENAMES:
        return True
    
    for ext in SKIP_EXTENSIONS:
        if filename.endswith(ext):
            return True
    
    # Skip hidden files (except common config ones)
    if filename.startswith(".") and filename not in {".env.example", ".env.sample"}:
        return True
    
    return False


async def fetch_repo_tree(client: httpx.AsyncClient, owner: str, repo: str) -> list:
    """Fetch the full file tree of a repository."""
    # Get default branch first
    resp = await client.get(
        f"https://api.github.com/repos/{owner}/{repo}",
        headers={"Accept": "application/vnd.github.v3+json"}
    )
    if resp.status_code == 404:
        raise ValueError("Repository not found or is private")
    if resp.status_code != 200:
        raise ValueError(f"GitHub API error: {resp.status_code}")
    
    repo_info = resp.json()
    default_branch = repo_info.get("default_branch", "main")
    
    # Get tree recursively
    resp = await client.get(
        f"https://api.github.com/repos/{owner}/{repo}/git/trees/{default_branch}?recursive=1",
        headers={"Accept": "application/vnd.github.v3+json"}
    )
    if resp.status_code != 200:
        raise ValueError(f"Failed to fetch tree: {resp.status_code}")
    
    tree_data = resp.json()
    return tree_data.get("tree", []), repo_info


async def fetch_file_content(client: httpx.AsyncClient, owner: str, repo: str, path: str) -> Optional[str]:
    """Fetch content of a single file."""
    try:
        resp = await client.get(
            f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/{path}",
            timeout=10.0
        )
        if resp.status_code == 200:
            content = resp.text
            # Check if binary-ish
            if "\x00" in content:
                return None
            return content
    except Exception:
        pass
    return None


def build_directory_tree(files: list) -> str:
    """Build a text representation of directory structure."""
    dirs = set()
    file_list = []
    
    for item in files:
        path = item["path"]
        if should_skip(path):
            continue
        if item["type"] == "tree":
            dirs.add(path)
        else:
            file_list.append(path)
    
    # Build tree text (limited)
    lines = []
    shown = 0
    for f in sorted(file_list)[:150]:
        lines.append(f"  {f}")
        shown += 1
    
    if len(file_list) > 150:
        lines.append(f"  ... and {len(file_list) - 150} more files")
    
    return "\n".join(lines)


def prioritize_files(files: list) -> list:
    """Sort files by importance for LLM context."""
    priority = []
    secondary = []
    
    for item in files:
        if item["type"] != "blob":
            continue
        path = item["path"]
        if should_skip(path):
            continue
        
        filename = path.split("/")[-1]
        is_priority = (
            filename in PRIORITY_FILES or
            any(pf in path for pf in PRIORITY_FILES) or
            # Main source files at root or src/
            (path.count("/") <= 1 and any(path.endswith(ext) for ext in [".py", ".js", ".ts", ".go", ".rs", ".java", ".rb", ".php"])) or
            # Config files
            any(filename.endswith(ext) for ext in [".toml", ".yaml", ".yml", ".json"]) and path.count("/") <= 1
        )
        
        if is_priority:
            priority.append(path)
        else:
            secondary.append(path)
    
    return priority + secondary


async def collect_repo_content(owner: str, repo: str) -> dict:
    """Fetch and organize repository content."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        tree, repo_info = await fetch_repo_tree(client, owner, repo)
        
        dir_tree = build_directory_tree(tree)
        ordered_files = prioritize_files(tree)
        
        # Collect file contents up to context limit
        file_contents = {}
        total_chars = len(dir_tree) + 500  # Reserve for tree + overhead
        
        for path in ordered_files:
            if total_chars >= MAX_CONTEXT_CHARS:
                break
            
            content = await fetch_file_content(client, owner, repo, path)
            if content is None:
                continue
            
            # Truncate large files
            if len(content) > MAX_FILE_CHARS:
                content = content[:MAX_FILE_CHARS] + f"\n... [truncated, {len(content) - MAX_FILE_CHARS} chars omitted]"
            
            file_contents[path] = content
            total_chars += len(content) + len(path) + 10
        
        return {
            "name": repo_info.get("name", repo),
            "description": repo_info.get("description", ""),
            "language": repo_info.get("language", ""),
            "stars": repo_info.get("stargazers_count", 0),
            "dir_tree": dir_tree,
            "file_contents": file_contents,
        }


#def build_prompt(repo_data: dict) -> str:
#    """Build the LLM prompt from repo data."""
#    parts = [
#        f"# Repository: {repo_data['name']}",
#    ]
#    
#    if repo_data["description"]:
#        parts.append(f"GitHub Description: {repo_data['description']}")
#    if repo_data["language"]:
#        parts.append(f"Primary Language (GitHub detected): {repo_data['language']}")
#    
#    parts.append(f"\n## Directory Structure\n```\n{repo_data['dir_tree']}\n```")
#    
#    if repo_data["file_contents"]:
#        parts.append("\n## Key File Contents")
#        for path, content in repo_data["file_contents"].items():
#            parts.append(f"\n### {path}\n```\n{content}\n```")
#    
#    parts.append("""
#---
#Based on the above repository information, provide a structured analysis in JSON format with exactly these fields:
#{
#  "summary": "A clear, human-readable description of what this project does and its main purpose (2-4 sentences)",
#  "technologies": ["list", "of", "main", "technologies", "languages", "frameworks", "libraries"],
#  "structure": "Brief description of how the project is organized, key directories, and architectural patterns used"
#}
#
#Return ONLY valid JSON, no markdown code blocks, no extra text.
#""")
#    
#    return "\n".join(parts)

def build_prompt(repo_data: dict) -> str:
    """
    Build an optimized prompt for the LLM to produce structured JSON summarizing a GitHub repository.
    This version:
    - Includes repo metadata
    - Shows directory structure and key files
    - Provides a clear JSON schema with example
    - Gives explicit instructions for factual, structured output
    """
    
    # Repository metadata
    repo_name = repo_data.get("name", "")
    repo_description = repo_data.get("description", "")
    repo_language = repo_data.get("language", "")
    
    # Directory structure
    dir_tree = repo_data.get("dir_tree", "")
    
    # Key files
    key_files = repo_data.get("file_contents", {})
    key_files_text = ""
    for path, content in key_files.items():
        key_files_text += f"### {path}\n{content}\n"
    
    # Example JSON output for guidance
    example_json = {
        "summary": "A web API for summarizing GitHub repositories using LLMs.",
        "technologies": ["Python", "FastAPI", "httpx", "Pydantic"],
        "structure": "Main code in src/, config files at root, key LLM logic in llm_utils.py"
    }
    
    # Build the prompt string
    prompt_parts = [
        "# Repository Analysis Request",
        "You are a technical analyst specializing in software projects. "
        "Analyze the repository based on the provided information. "
        "Provide ONLY valid JSON following the exact schema below. "
        "Do not add explanations, Markdown, or extra text.",
        "---",
        "## Repository Metadata",
        f"Name: {repo_name}",
        f"Description: {repo_description}",
        f"Primary Language: {repo_language}",
        "",
        "## Directory Structure",
        dir_tree,
        "",
        "## Key File Contents",
        key_files_text,
        "---",
        "## Required JSON Output Schema",
        "Return EXACTLY the following JSON structure:",
        json.dumps(example_json, indent=2),
        "",
        "### Guidelines:",
        "1. Only include technologies actually used or referenced in the repo.",
        "2. Keep descriptions factual, do not guess or invent features.",
        "3. Keep JSON types exactly as specified:",
        "   - summary: string",
        "   - technologies: array of strings",
        "   - structure: string",
        "4. If information is missing, leave the field as an empty string or empty array, do not hallucinate.",
        "5. Limit summary to 2-4 sentences.",
        "6. Ensure JSON is parseable and valid.",
        "",
        "Provide ONLY the JSON output."
    ]
    
    return "\n".join(prompt_parts)

class LLMResponse(BaseModel):
  summary: str
  technologies: list[str]
  structure: str

async def call_llm(prompt: str) -> dict:
    """Call the Nebius LLM API."""
    if not NEBIUS_API_KEY:
        raise ValueError("NEBIUS_API_KEY environment variable not set")
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{NEBIUS_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {NEBIUS_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a technical analyst specializing in software projects. Analyze repositories and provide structured JSON summaries. Always return valid JSON only."
                    },
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.1,
                "max_tokens": 1000,
            }
        )
        
        if resp.status_code != 200:
            raise ValueError(f"LLM API error {resp.status_code}: {resp.text[:200]}")
        
        data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()
        
        # Clean up if wrapped in code blocks
        if content.startswith("```"):
            content = re.sub(r"^```[a-z]*\n?", "", content)
            content = re.sub(r"\n?```$", "", content)
        
        return LLMResponse(**json.loads(content))


@app.post("/summarize")
async def summarize(request: SummarizeRequest):

    try:
        owner, repo = parse_github_url(request.github_url)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})

    try:
        repo_data = await collect_repo_content(owner, repo)
    except ValueError as e:
        return JSONResponse(status_code=422, content={"status": "error", "message": str(e)})
    except httpx.TimeoutException:
        return JSONResponse(status_code=504, content={"status": "error", "message": "Timeout fetching repository data"})
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": f"Failed to fetch repository: {str(e)}"})

    try:
        prompt = build_prompt(repo_data)
        result = await call_llm(prompt)
    except ValueError as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})
    except (json.JSONDecodeError, ValidationError):
        return JSONResponse(status_code=500, content={"status": "error", "message": "LLM returned invalid or malformed JSON response"})
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": f"LLM call failed: {str(e)}"})

    #return Response(content=json.dumps(result.dict(), indent=2), media_type="application/json")
    output = result.model_dump()
    output_str = (
    '{\n'
    f'  "summary": {json.dumps(output["summary"])},\n'
    f'  "technologies": {json.dumps(output["technologies"])},\n'
    f'  "structure": {json.dumps(output["structure"])}\n'
    '}'
    )
    return Response(content=output_str, media_type="application/json")
    
@app.get("/health")
async def health():
    return {"status": "ok"}
