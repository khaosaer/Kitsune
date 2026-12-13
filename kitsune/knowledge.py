"""Knowledge & Document Indexing (SQLite FTS5 + BM25), ported from Rhodes.Core/Knowledge & Documents.

Keeps reference material cleanly separate from personal memory (`data/knowledge.db`,
indexing `data/knowledge/`). First subfolder = collection name (top-level = 'General').
Supports plain text/code, Markdown/RST, HTML, DOCX/ODT/EPUB (stdlib zipfile + XML),
and PDF (via `pdftotext` when available).
"""
from __future__ import annotations

import html
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 4 * 1024 * 1024
DOC_CHUNK_LINES = 120
CODE_WINDOW_LINES = 60
CODE_WINDOW_OVERLAP = 10
MAX_QUERY_TERMS = 32

_SKIP_DIRS = {
    ".git", ".hg", ".svn", ".vs", ".idea", "node_modules", "__pycache__",
    ".venv", "venv", "bin", "obj", "dist", "build", "target", ".kitsune-trash",
}

_BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tiff", ".psd",
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".mp4", ".mkv", ".webm", ".avi", ".mov",
    ".exe", ".dll", ".so", ".dylib", ".o", ".a", ".pyc", ".pyo", ".wasm", ".class",
    ".gguf", ".safetensors", ".pt", ".pth", ".onnx", ".bin", ".db", ".sqlite", ".sqlite3",
    ".tar", ".gz", ".bz2", ".xz", ".zst", ".7z", ".rar", ".zip", ".jar", ".whl",
    ".ttf", ".otf", ".woff", ".woff2",
}

_DOC_EXTS = {
    ".md", ".markdown", ".txt", ".rst", ".adoc", ".org", ".html", ".htm", ".xhtml",
    ".docx", ".odt", ".epub", ".pdf",
}

_CODE_EXTS = {
    ".py", ".cs", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".java", ".kt",
    ".c", ".h", ".cpp", ".hpp", ".lua", ".rb", ".php", ".sh", ".bash", ".sql",
}

_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_DECL_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|static|abstract|sealed|async|export|default)\s+)*"
    r"(?P<kind>class|interface|struct|enum|record|def|function|fn)\s+(?P<name>[A-Za-z_]\w*)"
)
_IDENT_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")
_QUERY_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_ERR_LINE_RE = re.compile(r"exception|\berror\b|\bfailed to\b|\bcould not\b|\bfatal\b", re.IGNORECASE)
_WARN_LINE_RE = re.compile(r"\bwarn(?:ing)?\b", re.IGNORECASE)
_DIGIT_RE = re.compile(r"0x[0-9A-Fa-f]+|\d+")


@dataclass(frozen=True)
class KnowledgeChunk:
    title: str
    content: str
    start_line: int
    end_line: int


def split_identifiers(text: str) -> str:
    """Split CamelCase / snake_case identifiers into searchable words (Rhodes.Core pattern)."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for raw in _QUERY_TOKEN_RE.findall(text or ""):
        if "_" in raw or any(c.isupper() for c in raw[1:]):
            for seg in raw.split("_"):
                for part in _IDENT_PART_RE.findall(seg):
                    low = part.lower()
                    if len(low) >= 2 and low not in seen_set:
                        seen_set.add(low)
                        seen.append(low)
                        if len(seen) >= 400:
                            return " ".join(seen)
    return " ".join(seen)


def _strip_html(raw: str) -> str:
    cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<(?:br|p|div|li|tr|h[1-6])[^>]*>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _extract_docx(path: Path) -> str | None:
    try:
        with zipfile.ZipFile(path) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        paragraphs: list[str] = []
        for p in root.iter():
            if p.tag.endswith("}p") or p.tag == "p":
                texts = [t.text for t in p.iter() if (t.tag.endswith("}t") or t.tag == "t") and t.text]
                if texts:
                    paragraphs.append("".join(texts))
        return "\n".join(paragraphs)
    except Exception:
        return None


def _extract_odt(path: Path) -> str | None:
    try:
        with zipfile.ZipFile(path) as zf:
            xml_bytes = zf.read("content.xml")
        root = ET.fromstring(xml_bytes)
        lines: list[str] = []
        for elem in root.iter():
            if elem.tag.endswith(("}p", "}h")):
                txt = "".join(elem.itertext()).strip()
                if txt:
                    lines.append(txt)
        return "\n".join(lines)
    except Exception:
        return None


def _extract_epub(path: Path) -> str | None:
    try:
        chunks: list[str] = []
        with zipfile.ZipFile(path) as zf:
            for name in sorted(zf.namelist()):
                if name.lower().endswith((".xhtml", ".html", ".htm")):
                    raw = zf.read(name).decode("utf-8", errors="replace")
                    stripped = _strip_html(raw)
                    if stripped:
                        chunks.append(stripped)
        return "\n\n".join(chunks) if chunks else None
    except Exception:
        return None


def _extract_pdf(path: Path) -> str | None:
    pdf_bin = shutil.which("pdftotext")
    if not pdf_bin:
        return None
    try:
        proc = subprocess.run(
            [pdf_bin, "-enc", "UTF-8", str(path), "-"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout
    except (OSError, subprocess.TimeoutExpired):
        return None


def extract_text(path: Path) -> str | None:
    """Extract UTF-8 text from plain files, HTML, DOCX, ODT, EPUB, or PDF."""
    ext = path.suffix.lower()
    if ext in _BINARY_EXTS:
        return None
    if ext == ".docx":
        return _extract_docx(path)
    if ext == ".odt":
        return _extract_odt(path)
    if ext == ".epub":
        return _extract_epub(path)
    if ext == ".pdf":
        return _extract_pdf(path)
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    # Binary guard on leading bytes
    if b"\x00" in raw[:8192]:
        return None
    text = raw.decode("utf-8", errors="replace")
    if ext in (".html", ".htm", ".xhtml"):
        return _strip_html(text)
    return text


def _chunk_section(chunks: list[KnowledgeChunk], title: str, lines: list[str], start: int, end: int) -> None:
    cur = start
    part = 1
    total_len = end - start + 1
    while cur <= end:
        seg_end = min(end, cur + DOC_CHUNK_LINES - 1)
        body = "\n".join(lines[cur:seg_end + 1]).strip()
        if body:
            seg_title = title if total_len <= DOC_CHUNK_LINES else f"{title} (part {part})"
            chunks.append(KnowledgeChunk(seg_title, body, cur + 1, seg_end + 1))
            part += 1
        cur = seg_end + 1


def chunk_text(filename: str, text: str) -> list[KnowledgeChunk]:
    """Split extracted text by headings (docs) or overlapping line windows (code/logs)."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    if not lines or all(not ln.strip() for ln in lines):
        return []

    ext = Path(filename).suffix.lower()
    base_name = Path(filename).name
    chunks: list[KnowledgeChunk] = []

    if ext in _DOC_EXTS:
        sec_title = base_name
        sec_start = 0
        for idx, line in enumerate(lines):
            m = _MD_HEADING_RE.match(line)
            if m:
                if idx > sec_start:
                    _chunk_section(chunks, sec_title, lines, sec_start, idx - 1)
                sec_title = m.group(1).strip()
                sec_start = idx
        if sec_start < len(lines):
            _chunk_section(chunks, sec_title, lines, sec_start, len(lines) - 1)
        return chunks

    # Code / config / log overlapping windows
    first_decl = ""
    for ln in lines[:40]:
        dm = _DECL_RE.match(ln)
        if dm:
            first_decl = f"{dm.group('kind')} {dm.group('name')}"
            break
    base_title = f"{base_name} — {first_decl}" if first_decl else base_name

    step = max(1, CODE_WINDOW_LINES - CODE_WINDOW_OVERLAP)
    idx = 0
    while idx < len(lines):
        end = min(len(lines) - 1, idx + CODE_WINDOW_LINES - 1)
        body = "\n".join(lines[idx:end + 1]).strip()
        if body:
            chunks.append(KnowledgeChunk(base_title, body, idx + 1, end + 1))
        if end >= len(lines) - 1:
            break
        idx += step
    return chunks


def build_document_map(rel_path: str, text: str) -> str:
    """Compact structural outline (Rhodes.Core DocumentMap): declarations, headings, or log errors."""
    lines = text.replace("\r\n", "\n").splitlines()
    ext = Path(rel_path).suffix.lower()
    est_tokens = len(text) // 4
    out = [f"Document: {rel_path} · {len(lines):,} lines · ~{est_tokens:,} tokens"]

    if ext in _CODE_EXTS:
        decls = []
        for idx, ln in enumerate(lines, 1):
            m = _DECL_RE.match(ln)
            if m:
                decls.append(f"  line {idx}: {m.group('kind')} {m.group('name')}")
        if decls:
            out.append("Declarations:")
            out.extend(decls[:50])
            if len(decls) > 50:
                out.append(f"  … and {len(decls) - 50} more")
    elif ext in _DOC_EXTS:
        heads = []
        for idx, ln in enumerate(lines, 1):
            m = _MD_HEADING_RE.match(ln)
            if m:
                heads.append(f"  line {idx}: {m.group(1).strip()}")
        if heads:
            out.append("Sections:")
            out.extend(heads[:50])
            if len(heads) > 50:
                out.append(f"  … and {len(heads) - 50} more")
    elif ext == ".log" or "log" in Path(rel_path).name.lower():
        err_cnt = warn_cnt = 0
        repeated: dict[str, list] = {}
        for idx, ln in enumerate(lines, 1):
            if _ERR_LINE_RE.search(ln):
                err_cnt += 1
                norm = _DIGIT_RE.sub("#", ln.strip())[:180]
                slot = repeated.get(norm)
                if slot is None:
                    repeated[norm] = [1, idx, ln.strip()[:160]]
                else:
                    slot[0] += 1
            elif _WARN_LINE_RE.search(ln):
                warn_cnt += 1
        out.append(f"Error lines: {err_cnt:,} · warning lines: {warn_cnt:,}")
        top = sorted(repeated.values(), key=lambda x: (-x[0], x[1]))[:6]
        if top:
            out.append("Most repeated errors:")
            for cnt, first_ln, ex in top:
                out.append(f"  {cnt}× first at line {first_ln}: {ex}")

    return "\n".join(out)[:2500]


def _collection_for(rel_path: str) -> str:
    return rel_path.split("/", 1)[0] if "/" in rel_path else "General"


def _build_fts_query(query: str) -> str | None:
    raw_terms = _QUERY_TOKEN_RE.findall(query or "")
    expanded: list[str] = []
    seen: set[str] = set()
    for t in raw_terms:
        low = t.lower()
        if low not in seen:
            seen.add(low)
            expanded.append(low)
        for sub in split_identifiers(t).split():
            if sub not in seen:
                seen.add(sub)
                expanded.append(sub)
        if len(expanded) >= MAX_QUERY_TERMS:
            break
    if not expanded:
        return None
    # Quote each term cleanly so FTS5 operators can't cause syntax errors.
    return " ".join(f'"{t}"' for t in expanded[:MAX_QUERY_TERMS])


class KnowledgeIndex:
    """Incremental SQLite FTS5 knowledge library over `<data_dir>/knowledge/`."""

    def __init__(self, db_path: Path, knowledge_dir: Path):
        self.db_path = Path(db_path)
        self.knowledge_dir = Path(knowledge_dir).resolve()
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS files (
                    relative_path TEXT PRIMARY KEY,
                    collection    TEXT NOT NULL DEFAULT 'General',
                    mtime_ns      INTEGER NOT NULL,
                    size_bytes    INTEGER NOT NULL,
                    chunk_count   INTEGER NOT NULL DEFAULT 0
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
                    relative_path UNINDEXED,
                    collection    UNINDEXED,
                    title,
                    content,
                    start_line    UNINDEXED,
                    end_line      UNINDEXED,
                    words,
                    tokenize = 'unicode61 remove_diacritics 2'
                );
                """
            )
            self._conn.commit()
        readme = self.knowledge_dir / "README.md"
        if not readme.exists():
            readme.write_text(
                "# Kitsune Knowledge Library\n\n"
                "Drop reference docs, PDFs, notes, or codebases here. Subfolders become "
                "named **collections** (files at the top level are in `General`). Kitsune "
                "indexes them with SQLite FTS5 + BM25 so you and the agent can search and "
                "read exact lines cleanly.\n",
                encoding="utf-8",
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _indexed_stamps(self) -> dict[str, tuple[int, int]]:
        with self._lock:
            rows = self._conn.execute("SELECT relative_path, mtime_ns, size_bytes FROM files").fetchall()
        return {r["relative_path"]: (int(r["mtime_ns"]), int(r["size_bytes"])) for r in rows}

    def reindex(self) -> dict[str, Any]:
        """Incrementally index new/changed files and prune deleted files."""
        t0 = time.time()
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        stamps = self._indexed_stamps()
        seen: set[str] = set()
        indexed = skipped = not_text = removed = 0

        for root_str, dirs, files in os.walk(self.knowledge_dir):
            root = Path(root_str)
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                fp = root / fname
                try:
                    resolved = fp.resolve()
                    if not resolved.is_relative_to(self.knowledge_dir):
                        continue
                    st = resolved.stat()
                except OSError:
                    continue
                rel = resolved.relative_to(self.knowledge_dir).as_posix()
                seen.add(rel)
                if st.st_size > MAX_FILE_BYTES:
                    skipped += 1
                    continue
                prev = stamps.get(rel)
                if prev and prev[0] == st.st_mtime_ns and prev[1] == st.st_size:
                    continue
                text = extract_text(resolved)
                file_chunks = [] if text is None else chunk_text(rel, text)
                self._replace_file(rel, _collection_for(rel), st.st_mtime_ns, st.st_size, file_chunks)
                if text is None:
                    not_text += 1
                else:
                    indexed += 1

        for old_rel in list(stamps.keys()):
            if old_rel not in seen:
                self._remove_file(old_rel)
                removed += 1

        stats = self.stats()
        return {
            "indexed": indexed,
            "removed": removed,
            "skipped": skipped,
            "not_text": not_text,
            "elapsed_s": round(time.time() - t0, 3),
            **stats,
        }

    def _replace_file(
        self,
        rel_path: str,
        collection: str,
        mtime_ns: int,
        size_bytes: int,
        file_chunks: list[KnowledgeChunk],
    ) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM chunks WHERE relative_path = ?", (rel_path,))
            if file_chunks:
                self._conn.executemany(
                    "INSERT INTO chunks (relative_path, collection, title, content, start_line, end_line, words) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            rel_path,
                            collection,
                            ch.title,
                            ch.content,
                            ch.start_line,
                            ch.end_line,
                            split_identifiers(ch.title + "\n" + ch.content),
                        )
                        for ch in file_chunks
                    ],
                )
            self._conn.execute(
                """INSERT INTO files (relative_path, collection, mtime_ns, size_bytes, chunk_count)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(relative_path) DO UPDATE SET
                     collection = excluded.collection,
                     mtime_ns = excluded.mtime_ns,
                     size_bytes = excluded.size_bytes,
                     chunk_count = excluded.chunk_count""",
                (rel_path, collection, mtime_ns, size_bytes, len(file_chunks)),
            )
            self._conn.commit()

    def _remove_file(self, rel_path: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM chunks WHERE relative_path = ?", (rel_path,))
            self._conn.execute("DELETE FROM files WHERE relative_path = ?", (rel_path,))
            self._conn.commit()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            f_row = self._conn.execute("SELECT COUNT(*) AS c FROM files WHERE chunk_count > 0").fetchone()
            c_row = self._conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()
            cols = self._conn.execute(
                """SELECT collection, COUNT(*) AS files, SUM(chunk_count) AS chunks
                   FROM files WHERE chunk_count > 0
                   GROUP BY collection ORDER BY collection COLLATE NOCASE"""
            ).fetchall()
        return {
            "total_files": int(f_row["c"]) if f_row else 0,
            "total_chunks": int(c_row["c"]) if c_row else 0,
            "collections": [dict(r) for r in cols],
        }

    def list_files(self, collection: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if collection:
                rows = self._conn.execute(
                    """SELECT relative_path, collection, size_bytes, chunk_count
                       FROM files WHERE chunk_count > 0 AND collection = ? COLLATE NOCASE
                       ORDER BY relative_path""",
                    (collection,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """SELECT relative_path, collection, size_bytes, chunk_count
                       FROM files WHERE chunk_count > 0 ORDER BY relative_path"""
                ).fetchall()
        return [dict(r) for r in rows]

    def search(self, query: str, collection: str | None = None, limit: int = 12) -> list[dict[str, Any]]:
        match_expr = _build_fts_query(query)
        if not match_expr:
            return []
        limit = max(1, min(40, int(limit)))
        with self._lock:
            if collection:
                sql = """
                    SELECT relative_path, collection, title, start_line, end_line,
                           snippet(chunks, 3, '[', ']', '…', 32) AS snippet,
                           bm25(chunks, 0.0, 0.0, 4.0, 1.0, 0.0, 0.0, 0.5) AS score
                    FROM chunks
                    WHERE chunks MATCH ? AND collection = ? COLLATE NOCASE
                    ORDER BY score
                    LIMIT ?
                """
                rows = self._conn.execute(sql, (match_expr, collection, limit)).fetchall()
            else:
                sql = """
                    SELECT relative_path, collection, title, start_line, end_line,
                           snippet(chunks, 3, '[', ']', '…', 32) AS snippet,
                           bm25(chunks, 0.0, 0.0, 4.0, 1.0, 0.0, 0.0, 0.5) AS score
                    FROM chunks
                    WHERE chunks MATCH ?
                    ORDER BY score
                    LIMIT ?
                """
                rows = self._conn.execute(sql, (match_expr, limit)).fetchall()
        return [
            {
                "path": r["relative_path"],
                "collection": r["collection"],
                "title": r["title"],
                "start_line": int(r["start_line"]),
                "end_line": int(r["end_line"]),
                "snippet": r["snippet"],
                "score": round(-float(r["score"]), 3),
            }
            for r in rows
        ]

    def read_lines(self, rel_path: str, start_line: int = 1, end_line: int = 120) -> dict[str, Any] | None:
        norm = (rel_path or "").replace("\\", "/").strip().lstrip("/")
        if not norm:
            return None
        with self._lock:
            row = self._conn.execute("SELECT relative_path FROM files WHERE relative_path = ?", (norm,)).fetchone()
        if not row:
            return None
        full = (self.knowledge_dir / norm).resolve()
        if not full.is_relative_to(self.knowledge_dir) or not full.is_file():
            return None
        text = extract_text(full)
        if text is None:
            return None
        lines = text.replace("\r\n", "\n").splitlines()
        total = len(lines)
        s = max(1, int(start_line))
        e = min(total, max(s, int(end_line)))
        if e - s > 400:
            e = s + 400
        numbered = "\n".join(f"{i:5d}| {lines[i - 1]}" for i in range(s, e + 1))
        return {
            "path": norm,
            "collection": _collection_for(norm),
            "start_line": s,
            "end_line": e,
            "total_lines": total,
            "text": numbered,
            "map": build_document_map(norm, text),
        }

    def add_document(self, collection: str, filename: str, data: bytes) -> dict[str, Any]:
        """Save an uploaded document under `<knowledge_dir>/<collection>/<filename>` and index it."""
        clean_name = Path(filename or "document.txt").name.strip()
        if not clean_name or clean_name in (".", "..") or "/" in clean_name or "\\" in clean_name:
            raise ValueError("Invalid filename.")
        clean_col = re.sub(r"[^A-Za-z0-9 _.-]+", "-", (collection or "").strip()).strip(". ")
        if clean_col.lower() in ("", "general"):
            folder = self.knowledge_dir
        else:
            folder = (self.knowledge_dir / clean_col).resolve()
            if not folder.is_relative_to(self.knowledge_dir):
                raise ValueError("Invalid collection name.")
            folder.mkdir(parents=True, exist_ok=True)
        dest = (folder / clean_name).resolve()
        if not dest.is_relative_to(self.knowledge_dir):
            raise ValueError("Path escapes knowledge folder.")
        dest.write_bytes(data)
        summary = self.reindex()
        rel = dest.relative_to(self.knowledge_dir).as_posix()
        return {"path": rel, "collection": _collection_for(rel), **summary}

    def delete_document(self, rel_path: str) -> bool:
        norm = (rel_path or "").replace("\\", "/").strip().lstrip("/")
        if not norm:
            return False
        full = (self.knowledge_dir / norm).resolve()
        if not full.is_relative_to(self.knowledge_dir) or not full.is_file():
            return False
        full.unlink()
        self._remove_file(norm)
        return True

    def summary_for_prompt(self) -> str:
        st = self.stats()
        if st["total_files"] == 0:
            return ""
        cols = ", ".join(f"{c['collection']} ({c['files']})" for c in st["collections"])
        return (
            "## Knowledge library\n"
            f"Indexed reference library ({st['total_files']} files, {st['total_chunks']} chunks; collections: {cols}). "
            "Use `search_knowledge`, `read_knowledge`, and `list_knowledge` to look up facts from these documents."
        )
