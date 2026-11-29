"""Yandex Flavored Markdown cleaning and document chunking."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from yc_rag.config import PreprocessParams, load_params

YFM_PRESETS: dict[str, str] = {
    "TF": "Terraform",
    "yandex-cloud": "Yandex Cloud",
    "k8s": "Kubernetes",
    "PG": "PostgreSQL",
    "oslogin": "OS Login",
    "ig-name": "Instance Groups",
    "alb-name": "Yandex Application Load Balancer",
    "marketplace-full-name": "Yandex Cloud Marketplace",
    "compute-name": "Yandex Compute Cloud",
    "compute-full-name": "Yandex Compute Cloud",
    "compute-short-name": "Compute Cloud",
    "iam-name": "Yandex IAM",
    "iam-full-name": "Yandex Identity and Access Management",
    "iam-short-name": "IAM",
    "vpc-name": "Yandex VPC",
    "vpc-full-name": "Yandex Virtual Private Cloud",
    "vpc-short-name": "VPC",
    "objstorage-name": "Yandex Object Storage",
    "objstorage-full-name": "Yandex Object Storage",
    "objstorage-short-name": "Object Storage",
    "mpg-name": "Yandex Managed Service for PostgreSQL",
    "mpg-full-name": "Yandex Managed Service for PostgreSQL",
    "mpg-short-name": "Managed Service for PostgreSQL",
    "managed-k8s-name": "Yandex Managed Service for Kubernetes",
    "managed-k8s-full-name": "Yandex Managed Service for Kubernetes",
    "managed-k8s-short-name": "Managed Service for Kubernetes",
    "yc-mdb-pg": "yc managed-postgresql",
    "yc-k8s": "yc managed-kubernetes",
    "yc-compute-ig": "yc compute instance-group",
}

SERVICE_DISPLAY_NAMES: dict[str, str] = {
    "compute": "Yandex Compute Cloud",
    "iam": "Yandex IAM",
    "storage": "Yandex Object Storage",
    "vpc": "Yandex VPC",
    "managed-postgresql": "Yandex Managed Service for PostgreSQL",
    "managed-kubernetes": "Yandex Managed Service for Kubernetes",
}

_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)
_YFM_TAG_RE = re.compile(r"\{%-?\s*.*?\s*-?%\}", re.DOTALL)
_YFM_VAR_RE = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_ANCHOR_RE = re.compile(r"\{#[^}]+\}")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$", re.MULTILINE)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,:;!?])")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_yfm(text: str, resolve_vars: bool = True) -> str:
    """Strip YAML frontmatter/Diplodoc tags and optionally resolve known YFM variables."""
    cleaned = _FRONTMATTER_RE.sub("", text.replace("\r\n", "\n"))
    cleaned = _YFM_TAG_RE.sub("", cleaned)
    if resolve_vars:
        cleaned = _YFM_VAR_RE.sub(lambda m: YFM_PRESETS.get(m.group(1).strip(), ""), cleaned)
    else:
        cleaned = _YFM_VAR_RE.sub("", cleaned)
    cleaned = _MD_IMAGE_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = _MD_LINK_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = _ANCHOR_RE.sub("", cleaned)

    lines: list[str] = []
    for line in cleaned.splitlines():
        normalized = _MULTI_SPACE_RE.sub(" ", line.strip())
        normalized = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", normalized)
        lines.append(normalized)
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def extract_title(cleaned_text: str, fallback: str) -> str:
    """Extract the first H1 title from cleaned markdown or return fallback."""
    match = re.search(r"^#\s+(.+?)\s*$", cleaned_text, re.MULTILINE)
    return match.group(1).strip() if match else fallback


def chunk_fixed(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping character windows aligned on whitespace where possible."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    step = max(1, chunk_size - chunk_overlap)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            split_at = text.rfind("\n", start + chunk_size // 2, end)
            if split_at == -1:
                split_at = text.rfind(" ", start + chunk_size // 2, end)
            if split_at > start:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - chunk_overlap)
        if start >= len(text):
            break
        if len(text) - start <= chunk_overlap and start + step >= len(text):
            break
    return chunks


def _split_markdown_sections(text: str, doc_title: str) -> list[tuple[str, str]]:
    """Split markdown into (section_breadcrumb, body) pairs using H1-H3 headings."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [(doc_title, text)]

    sections: list[tuple[str, str]] = []
    stack: dict[int, str] = {}

    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append((doc_title, preamble))

    for idx, match in enumerate(matches):
        level = len(match.group(1))
        heading_text = match.group(2).strip()
        stack[level] = heading_text
        for deeper in list(stack):
            if deeper > level:
                del stack[deeper]

        breadcrumb = " > ".join(stack[k] for k in sorted(stack))
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            sections.append((breadcrumb, body))

    return sections


def _format_header(section: str, service_label: str) -> str:
    if not service_label:
        return section
    if not section or section.lower() == service_label.lower():
        return service_label
    return f"{service_label} | {section}"


def chunk_markdown_headers(
    text: str,
    title: str,
    chunk_size: int,
    chunk_overlap: int,
    service_label: str = "",
) -> list[tuple[str, str]]:
    """Chunk markdown by heading hierarchy, sub-splitting oversized sections."""
    results: list[tuple[str, str]] = []
    for section, body in _split_markdown_sections(text, title):
        header = _format_header(section, service_label)
        prefix = f"[{header}]\n"
        budget = max(120, chunk_size - len(prefix))
        for part in chunk_fixed(body, budget, min(chunk_overlap, budget // 2)):
            results.append((section, f"{prefix}{part}"))
    return results


def _matches_any_pattern(doc_id: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(doc_id, pat) for pat in patterns)


def preprocess_corpus(
    raw_dir: str | Path,
    params: PreprocessParams,
) -> dict:
    """Clean all markdown docs under raw_dir, chunk them, and write JSONL + stats."""
    raw_root = Path(raw_dir)
    out_path = Path(params.output_path)
    stats_path = Path(params.stats_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    md_files = sorted(raw_root.rglob("*.md"))
    records: list[dict] = []
    skipped_docs = 0
    excluded_docs = 0
    processed_docs = 0
    qa_docs = 0
    per_service_chunks: dict[str, int] = {}

    for md_path in md_files:
        rel = md_path.relative_to(raw_root)
        doc_id = rel.as_posix()
        if params.exclude_patterns and _matches_any_pattern(doc_id, params.exclude_patterns):
            excluded_docs += 1
            continue

        service = rel.parts[0] if len(rel.parts) > 1 else "unknown"
        service_label = (
            SERVICE_DISPLAY_NAMES.get(service, service) if params.include_service_header else ""
        )
        is_qa = "/qa/" in f"/{doc_id.lower()}" or md_path.name.lower() == "qa.md"

        raw_text = md_path.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_yfm(raw_text, resolve_vars=params.resolve_yfm_vars)
        if len(cleaned) < params.min_doc_chars:
            skipped_docs += 1
            continue

        processed_docs += 1
        if is_qa:
            qa_docs += 1
        title = extract_title(cleaned, fallback=md_path.stem)

        if params.chunk_strategy == "fixed":
            header = _format_header(title, service_label)
            prefix = f"[{header}]\n" if service_label else ""
            budget = max(120, params.chunk_size - len(prefix))
            pairs = [
                (title, f"{prefix}{piece}")
                for piece in chunk_fixed(cleaned, budget, params.chunk_overlap)
            ]
        else:
            pairs = chunk_markdown_headers(
                cleaned,
                title,
                params.chunk_size,
                params.chunk_overlap,
                service_label=service_label,
            )

        doc_chunk_idx = 0
        for section, chunk_text in pairs:
            if len(chunk_text) < params.min_chunk_chars:
                continue
            chunk_id = f"{doc_id}#{doc_chunk_idx}"
            doc_chunk_idx += 1
            records.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "service": service,
                    "title": title,
                    "section": section,
                    "is_qa": is_qa,
                    "text": chunk_text,
                    "char_len": len(chunk_text),
                }
            )
            per_service_chunks[service] = per_service_chunks.get(service, 0) + 1

    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    chunks_sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    lengths = [r["char_len"] for r in records]
    stats = {
        "chunk_strategy": params.chunk_strategy,
        "chunk_size": params.chunk_size,
        "chunk_overlap": params.chunk_overlap,
        "resolve_yfm_vars": params.resolve_yfm_vars,
        "include_service_header": params.include_service_header,
        "exclude_patterns": params.exclude_patterns,
        "total_md_files": len(md_files),
        "excluded_docs": excluded_docs,
        "processed_docs": processed_docs,
        "skipped_docs": skipped_docs,
        "qa_docs": qa_docs,
        "total_chunks": len(records),
        "char_len_avg": round(float(np.mean(lengths)), 1) if lengths else 0.0,
        "char_len_p50": round(float(np.percentile(lengths, 50)), 1) if lengths else 0.0,
        "char_len_p95": round(float(np.percentile(lengths, 95)), 1) if lengths else 0.0,
        "per_service_chunks": per_service_chunks,
        "chunks_sha256": chunks_sha256,
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    """CLI entrypoint for the preprocess DVC stage."""
    cfg = load_params().train
    stats = preprocess_corpus(cfg.data.raw_dir, cfg.preprocess)
    print(
        f"Processed {stats['processed_docs']} docs (excluded={stats['excluded_docs']}) "
        f"-> {stats['total_chunks']} chunks (avg={stats['char_len_avg']} chars)"
    )


if __name__ == "__main__":
    main()
