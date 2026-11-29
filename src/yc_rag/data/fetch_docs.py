"""Sparse-clone Russian Yandex Cloud Markdown docs from GitHub."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

from yc_rag.config import DataParams, load_params


def _handle_remove_readonly(func, path: str, _exc: BaseException) -> None:
    """Make read-only Windows .git pack files writable before deletion."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _safe_rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, onexc=_handle_remove_readonly)


def _run_git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return proc.stdout.strip()


def fetch_docs(params: DataParams) -> dict:
    """Sparse-checkout selected locale/service folders and copy .md files."""
    if not params.services:
        raise ValueError("train.data.services must contain at least one service folder")

    raw_dir = Path(params.raw_dir)
    manifest_path = Path(params.manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    sparse_paths = [f"{params.locale}/{svc}" for svc in params.services]
    tmp_root = Path(tempfile.mkdtemp(prefix="yc_docs_"))

    try:
        _run_git(["init"], cwd=tmp_root)
        _run_git(["remote", "add", "origin", params.repo_url], cwd=tmp_root)
        _run_git(["sparse-checkout", "init", "--cone"], cwd=tmp_root)
        _run_git(["sparse-checkout", "set", *sparse_paths], cwd=tmp_root)
        _run_git(
            ["fetch", "--depth", "1", "--filter=blob:none", "origin", params.ref], cwd=tmp_root
        )
        _run_git(["checkout", "FETCH_HEAD"], cwd=tmp_root)
        resolved_commit = _run_git(["rev-parse", "HEAD"], cwd=tmp_root)

        _safe_rmtree(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)

        per_service_files: dict[str, int] = {}
        total_md = 0
        qa_md = 0

        for svc in params.services:
            src_svc = tmp_root / params.locale / svc
            dst_svc = raw_dir / svc
            count = 0
            if src_svc.exists():
                for md_file in src_svc.rglob("*.md"):
                    rel = md_file.relative_to(src_svc)
                    target = dst_svc / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(md_file, target)
                    count += 1
                    rel_posix = rel.as_posix().lower()
                    if "/qa/" in f"/{rel_posix}" or rel.name.lower() == "qa.md":
                        qa_md += 1
            per_service_files[svc] = count
            total_md += count
    finally:
        _safe_rmtree(tmp_root)

    manifest = {
        "repo_url": params.repo_url,
        "ref": params.ref,
        "locale": params.locale,
        "resolved_commit": resolved_commit,
        "services": params.services,
        "per_service_files": per_service_files,
        "total_md_files": total_md,
        "qa_md_files": qa_md,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    """CLI entrypoint for the fetch_docs DVC stage."""
    params = load_params().train.data
    manifest = fetch_docs(params)
    print(
        f"Fetched {manifest['total_md_files']} markdown files "
        f"({manifest['qa_md_files']} QA files) at {manifest['resolved_commit'][:10]}"
    )


if __name__ == "__main__":
    main()
