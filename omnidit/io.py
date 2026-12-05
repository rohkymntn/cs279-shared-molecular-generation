# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Streaming artifact hashes compatible with Python 3.10 and newer."""
import hashlib


def sha256_stream(stream):
    digest=hashlib.sha256()
    for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()
