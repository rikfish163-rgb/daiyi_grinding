"""Portable experiment records and streamed content checksums."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def sha256_file(path):
    """Hash an artifact without loading its entire content into memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_value(value):
    """Encode file paths and NumPy values without loading the simulator."""
    return str(value) if isinstance(value, Path) else value.tolist()


def write_json(path, value):
    """Publish finite UTF-8 JSON atomically and discard failed writes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(
                value,
                stream,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
                default=json_value,
            )
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
