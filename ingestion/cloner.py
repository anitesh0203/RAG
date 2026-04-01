import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pathlib import Path
from git import Repo, InvalidGitRepositoryError
from config import REPOS_DIR

REPOS_BASE_DIR = REPOS_DIR

SUPPORTED_EXTENSIONS = {".java", ".md", ".xml", ".properties", ".gradle", ".txt"}

SKIP_DIRS = {
    ".git", "target", "build", "node_modules",
    ".idea", ".gradle", "out", "dist", "__pycache__"
}

SKIP_FILES = {"package-info.java"}


def clone_or_pull(repo_url: str) -> Path:
    """
    Clone repo if it doesn't exist locally.
    Pull latest if it already does.
    Returns the local path to the repo.
    """
    repo_name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")
    local_path = REPOS_BASE_DIR / repo_name

    if local_path.exists():
        print(f"Repo already exists at {local_path}, pulling latest...")
        try:
            repo = Repo(local_path)
            repo.remotes.origin.pull()
            print("Pull complete.")
        except InvalidGitRepositoryError:
            print(f"Warning: {local_path} exists but is not a git repo. Skipping pull.")
    else:
        print(f"Cloning {repo_url} into {local_path}...")
        REPOS_BASE_DIR.mkdir(parents=True, exist_ok=True)
        Repo.clone_from(repo_url, local_path)
        print("Clone complete.")

    return local_path


def walk_files(repo_path: Path) -> list[dict]:
    """
    Walk the repo directory tree.
    Return a list of file info dicts for supported file types.
    Skip hidden dirs, build output, and dependency folders.
    """
    files = []
    print(f"DEBUG walk_files called on: {repo_path}")  # ← add this

    for path in repo_path.rglob("*"):
        if path.is_dir():
            continue

        if any(skip in path.parts for skip in SKIP_DIRS):
            continue

        if path.name in SKIP_FILES:
            continue

        if path.suffix not in SUPPORTED_EXTENSIONS:
            continue

        files.append({
            "path":          str(path),
            "relative_path": str(path.relative_to(repo_path)),
            "extension":     path.suffix,
            "size_bytes":    path.stat().st_size,
        })

    print(f"Found {len(files)} files to process.")
    return files


def ingest_repo(repo_url: str) -> tuple[Path, list[dict]]:
    """
    Main entry point — clone/pull and walk in one call.
    Returns (repo_path, list_of_files).
    """
    repo_path = clone_or_pull(repo_url)
    files = walk_files(repo_path)
    return repo_path, files


# ── Quick test ──────────────────────────────────────────
if __name__ == "__main__":
    url = "https://github.com/spring-projects/spring-petclinic.git"
    repo_path, files = ingest_repo(url)

    print("\nSample files found:")
    for f in files[:10]:
        print(f"  {f['relative_path']}  ({f['size_bytes']} bytes)")