"""Construct a second post-grind stock height on the same closed mesh correspondence."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from .company_dataset import _atomic_json
from .thin_stock_capture import seed_for


def vary_stock(pre, thin, caps_mm):
    """Interpolate positive vertices along their recorded removal, preserving the substrate."""
    faces = pre["faces"]
    instances = pre["face_instance"]
    if not np.array_equal(faces, thin["faces"]) or not np.array_equal(
        instances, thin["face_instance"]
    ):
        raise ValueError("Pre and post surface identities differ")
    whole = pre["vertices_m"]
    current = thin["vertices_m"]
    h = pre["residual_mm"]
    t = thin["residual_mm"]
    vertices = current.copy()
    residual = t.copy()
    evidence = {}
    for identity, cap in enumerate(caps_mm, 1):
        subset = faces[instances == identity]
        ids = np.unique(subset.ravel())
        if not len(ids) or not 0 < cap < 1:
            raise ValueError("Missing instance or invalid height cap")
        desired = np.minimum(0.22 * np.maximum(h[ids], 0), cap)
        active = (h[ids] > 1e-8) & (h[ids] - t[ids] > 1e-9)
        i = ids[active]
        ratio = (h[i] - desired[active]) / (h[i] - t[i])
        vertices[i] = whole[i] + (current[i] - whole[i]) * ratio[:, None]
        residual[i] = desired[active]
        original = trimesh.Trimesh(whole, subset, process=False)
        derived = trimesh.Trimesh(vertices, subset, process=False)
        if not derived.is_watertight or not (
            0 < derived.volume < original.volume
        ):
            raise ValueError(
                "Derived stock is not a closed reduced positive shell"
            )
        evidence[str(identity)] = {
            "cap_mm": float(cap),
            "actual_peak_mm": float(residual[ids].max()),
            "pre_volume_mm3": float(original.volume * 1e9),
            "post_volume_mm3": float(derived.volume * 1e9),
        }
    return {
        "vertices_m": vertices,
        "faces": faces,
        "residual_mm": residual,
        "face_semantic": pre["face_semantic"],
        "face_instance": instances,
    }, evidence


def derive(source, output):
    source = Path(source).resolve()
    output = Path(output).resolve()
    output.mkdir(exist_ok=False)
    cases = {}
    for f in sorted((source / "cases").glob("*/manifest.json")):
        case = json.loads(f.read_text())
        cid = case["case_id"]
        d = output / "cases" / cid
        d.mkdir(parents=True)
        names = case["state_geometry_files"]
        caps = [
            (0.055, 0.09, 0.125, 0.20, 0.26)[
                (seed_for(cid + ":height") + i * 2) % 5
            ]
            for i in range(3)
        ]
        with (
            np.load(f.parent / names["pre"], allow_pickle=False) as pre,
            np.load(f.parent / names["thin_stock"], allow_pickle=False) as thin,
        ):
            arrays, proof = vary_stock(pre, thin, caps)
            np.savez_compressed(d / "variable_stock.npz", **arrays)
        case["state_geometry_files"] = {
            k: str((f.parent / n).resolve()) for k, n in names.items()
        }
        case["state_geometry_files"]["thin_stock"] = "variable_stock.npz"
        case["state_volume_mm3"]["thin_stock"] = [
            v["post_volume_mm3"] for v in proof.values()
        ]
        case["variable_height_evidence"] = proof
        for row in case["samples"]:
            row["directory"] = str(source / row["directory"])
        _atomic_json(d / "manifest.json", case)
        cases[cid] = proof
    _atomic_json(
        output / "geometry_audit.json",
        {
            "passed": True,
            "cases": cases,
            "note": "Pre/rough/normal sensor paths refer to the source; variable thin observations are newly rendered separately.",
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    derive(a.source, a.output)


if __name__ == "__main__":
    main()
