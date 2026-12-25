"""Standard-library file integrity helpers.

One streaming SHA-256 implementation shared by the legacy trainer entrypoints.
Standard library only, explicit paths and no import-time I/O.
"""
import hashlib


def sha256_file(path, chunk=1 << 20):
    """Return the hex SHA-256 digest of ``path`` reading ``chunk``-byte blocks."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()
