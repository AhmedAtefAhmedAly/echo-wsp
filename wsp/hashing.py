"""File hashing, shared by the export (answer-key hashes) and the sandbox (image pin)."""
import hashlib


def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()
