"""Safe path-guarded workspace file manager, ported from Rhodes.Core/Files.

Supports multiple roots (Workspace, Skills), directory listing, UTF-8/image/binary
preview, raw downloads, folder zipping, folder creation, rename, upload, and safe
deletion (moves items into `<root>/.kitsune-trash/`).
"""
from __future__ import annotations

import mimetypes
import os
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TRASH_DIR_NAME = ".kitsune-trash"
PREVIEW_MAX_BYTES = 256 * 1024
BINARY_CHECK_BYTES = 8 * 1024
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"}


class FileAccessError(ValueError):
    pass


@dataclass(frozen=True)
class FileRoot:
    name: str
    path: Path
    read_only: bool = False


class FileManager:
    def __init__(self, roots: list[FileRoot]):
        self._roots: dict[str, FileRoot] = {}
        for r in roots:
            resolved = r.path.resolve()
            resolved.mkdir(parents=True, exist_ok=True)
            self._roots[r.name] = FileRoot(r.name, resolved, r.read_only)

    def list_roots(self) -> list[dict[str, Any]]:
        return [
            {"name": r.name, "read_only": r.read_only, "exists": r.path.is_dir()}
            for r in self._roots.values()
        ]

    def _get_root(self, name: str) -> FileRoot:
        r = self._roots.get(name)
        if not r:
            raise FileAccessError(f"Unknown file root: {name}")
        return r

    @staticmethod
    def _check_name(name: str | None) -> str:
        clean = (name or "").strip()
        if not clean or clean in (".", "..") or "/" in clean or "\\" in clean or "\x00" in clean:
            raise FileAccessError("Invalid file or folder name.")
        return clean

    def resolve(self, root_name: str, rel_path: str | None = "", write: bool = False, allow_root: bool = True) -> tuple[FileRoot, Path]:
        root = self._get_root(root_name)
        if write and root.read_only:
            raise FileAccessError(f"Root '{root.name}' is read-only.")
        clean = (rel_path or "").replace("\\", "/").strip().lstrip("/")
        if not clean:
            if not allow_root:
                raise FileAccessError("Cannot modify the root folder itself.")
            return root, root.path
        cand = (root.path / clean).resolve()
        if cand != root.path and not cand.is_relative_to(root.path):
            raise FileAccessError("Path escapes allowed root.")
        if not allow_root and cand == root.path:
            raise FileAccessError("Cannot modify the root folder itself.")
        return root, cand

    def list_dir(self, root_name: str, rel_path: str | None = "") -> dict[str, Any]:
        root, folder = self.resolve(root_name, rel_path)
        if not folder.is_dir():
            raise FileAccessError("Folder does not exist.")
        entries: list[dict[str, Any]] = []
        for child in folder.iterdir():
            try:
                is_link = child.is_symlink()
                resolved = child.resolve()
                escapes = not (resolved == root.path or resolved.is_relative_to(root.path))
                st = child.stat() if not escapes and child.exists() else None
                is_dir = child.is_dir() if not escapes else False
                entries.append({
                    "name": child.name,
                    "is_dir": is_dir,
                    "size": (st.st_size if st and not is_dir else None),
                    "modified_at": (st.st_mtime if st else None),
                    "is_link": is_link,
                    "escapes": escapes,
                })
            except OSError:
                continue
        entries.sort(key=lambda e: (not e["is_dir"], e["name"].lower()))
        rel = "" if folder == root.path else folder.relative_to(root.path).as_posix()
        return {
            "root": root.name,
            "read_only": root.read_only,
            "path": rel,
            "entries": entries,
        }

    def preview(self, root_name: str, rel_path: str) -> dict[str, Any]:
        _, fp = self.resolve(root_name, rel_path, allow_root=False)
        if not fp.is_file():
            raise FileAccessError("File does not exist.")
        size = fp.stat().st_size
        ext = fp.suffix.lower()
        if ext in IMAGE_EXTS:
            return {"kind": "image", "size": size, "name": fp.name}
        with fp.open("rb") as f:
            head = f.read(min(BINARY_CHECK_BYTES, size))
            if b"\x00" in head:
                return {"kind": "binary", "size": size, "name": fp.name}
            f.seek(max(0, size - PREVIEW_MAX_BYTES))
            chunk = f.read(PREVIEW_MAX_BYTES)
        start_byte = max(0, size - PREVIEW_MAX_BYTES)
        text = chunk.decode("utf-8", errors="replace")
        return {
            "kind": "text",
            "name": fp.name,
            "size": size,
            "start_byte": start_byte,
            "truncated": start_byte > 0,
            "text": text,
        }

    def raw_file(self, root_name: str, rel_path: str) -> tuple[Path, str, bool]:
        _, fp = self.resolve(root_name, rel_path, allow_root=False)
        if not fp.is_file():
            raise FileAccessError("File does not exist.")
        ctype, _ = mimetypes.guess_type(fp.name)
        ctype = ctype or "application/octet-stream"
        # Prevent inline script execution from uploaded SVGs
        force_download = ctype == "image/svg+xml"
        return fp, ctype, force_download

    def create_zip(self, root_name: str, rel_path: str | None = "") -> tuple[Path, str]:
        root, folder = self.resolve(root_name, rel_path)
        if not folder.is_dir():
            raise FileAccessError("Folder does not exist.")
        fd, tmp_name = tempfile.mkstemp(prefix="kitsune-zip-", suffix=".zip")
        os.close(fd)
        tmp_path = Path(tmp_name)
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for dirpath, dirnames, filenames in os.walk(folder):
                dp = Path(dirpath)
                dirnames[:] = [
                    d for d in dirnames
                    if d != TRASH_DIR_NAME and (dp / d).resolve().is_relative_to(root.path)
                ]
                for fname in filenames:
                    fp = dp / fname
                    try:
                        if not fp.resolve().is_relative_to(root.path):
                            continue
                        zf.write(fp, fp.relative_to(folder).as_posix())
                    except OSError:
                        continue
        dl_name = f"{root.name if folder == root.path else folder.name}.zip"
        return tmp_path, dl_name

    def create_folder(self, root_name: str, rel_path: str | None, name: str) -> str:
        _, parent = self.resolve(root_name, rel_path, write=True, allow_root=True)
        clean = self._check_name(name)
        target = parent / clean
        if target.exists():
            raise FileAccessError(f"'{clean}' already exists.")
        target.mkdir(parents=False)
        return clean

    def rename(self, root_name: str, rel_path: str, new_name: str) -> str:
        _, current = self.resolve(root_name, rel_path, write=True, allow_root=False)
        clean = self._check_name(new_name)
        if not current.exists():
            raise FileAccessError("Item does not exist.")
        dest = current.parent / clean
        if dest.exists():
            raise FileAccessError(f"'{clean}' already exists.")
        current.rename(dest)
        return clean

    def move_to_trash(self, root_name: str, rel_path: str) -> str:
        root, current = self.resolve(root_name, rel_path, write=True, allow_root=False)
        if not current.exists() and not current.is_symlink():
            raise FileAccessError("Item does not exist.")
        trash_dir = root.path / TRASH_DIR_NAME
        if current == trash_dir:
            raise FileAccessError("Cannot move the trash folder into itself.")
        trash_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = trash_dir / f"{stamp}-{current.name}"
        if dest.exists():
            dest = trash_dir / f"{stamp}-{int(time.time() * 1000) % 1000}-{current.name}"
        shutil.move(str(current), str(dest))
        return dest.name

    def save_upload(self, root_name: str, rel_path: str | None, filename: str, data: bytes) -> str:
        _, folder = self.resolve(root_name, rel_path, write=True, allow_root=True)
        if not folder.is_dir():
            raise FileAccessError("Destination folder does not exist.")
        clean = self._check_name(Path(filename).name)
        dest = folder / clean
        if dest.exists():
            stem = dest.stem
            suffix = dest.suffix
            idx = 2
            while (folder / f"{stem} ({idx}){suffix}").exists():
                idx += 1
            dest = folder / f"{stem} ({idx}){suffix}"
        dest.write_bytes(data)
        return dest.name
