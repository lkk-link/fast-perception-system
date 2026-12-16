"""Verify the externally supplied model files before initializing IRSAFormer."""
import hashlib
import json
from pathlib import Path


def sha256_stream(file):
    # JetPack Python 3.10 predates hashlib.file_digest.
    if hasattr(hashlib, 'file_digest'):
        return hashlib.file_digest(file, "sha256").hexdigest()
    digest = hashlib.sha256()
    for block in iter(lambda: file.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def verify_models(root):
    lock = Path(__file__).resolve().parents[1] / "model-lock.json"
    entries = json.loads(lock.read_text(encoding="utf-8"))
    files = {}
    for name, entry in entries.items():
        path = root / entry["path"]
        with path.open("rb") as file:
            digest = sha256_stream(file)
        if digest != entry["sha256"]:
            raise ValueError(f"Model SHA-256 mismatch: {path}")
        files[name] = {"path": str(path), "sha256": digest}
    return files
