"""Verify published simulation evidence without the original runs directory."""

import argparse
import json
from pathlib import Path

from daiyi_grinding.file_io import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def decode_video(path, expected):
    """Count successfully decoded frames, including short archived probes."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    frames = 0
    try:
        while capture.read()[0]:
            frames += 1
    finally:
        capture.release()
    if not frames or frames != expected:
        raise ValueError(f"{path}: decoded {frames}, expected {expected}")
    return frames


def verify(root, *, decode=False):
    """Check file membership, byte counts, hashes and optional video decoding."""
    folder = root / "artifacts"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    files = manifest["files"]
    if manifest["schema"] != 1 or not files:
        raise ValueError("Invalid artifact manifest")
    for name in ("results", "videos"):
        actual = {
            path.relative_to(root).as_posix()
            for path in (folder / name).rglob("*")
            if path.is_file()
        }
        expected = {
            key for key in files if key.startswith(f"artifacts/{name}/")
        }
        if not expected or actual != expected:
            raise ValueError(f"{name}: file list mismatch {actual ^ expected}")
    videos = frames = 0
    for key, record in files.items():
        path = root / key
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid or missing file: {key}")
        if (
            path.stat().st_size != record["bytes"]
            or sha256_file(path) != record["sha256"]
        ):
            hint = " (run git lfs pull)" if path.suffix == ".mp4" else ""
            raise ValueError(f"Content mismatch: {key}{hint}")
        if path.suffix == ".json":
            json.loads(path.read_bytes())
        if path.suffix == ".mp4":
            videos += 1
            if decode:
                frames += decode_video(path, record["frames"])
    print(f"Verified {len(files)} files, {videos} videos")
    if decode:
        print(f"Decoded {frames} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode", action="store_true")
    verify(ROOT, decode=parser.parse_args().decode)
