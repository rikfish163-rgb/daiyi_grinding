"""Compare the frozen single-frame model to temporal reinspection on identical observations."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .company_evaluation import class_prediction, observation_status
from .learned_defects import LearnedDetector, file_sha256
from .thin_stock_detector import load_frame
from .thin_stock_training import cache_rows, score_rows


def run_baseline(checkpoint, cache, split, output, device):
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows, info = cache_rows(cache, split)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    detector = LearnedDetector(checkpoint, device=device)

    def predictions():
        last_path = None
        pred = None
        status = None
        for row in rows:
            if row["current"] != last_path:
                last_path = row["current"]
                frame = load_frame(last_path)
                status = observation_status(frame.depth, frame.nominal)
                if status["eligible"]:
                    probabilities = detector.probabilities(
                        frame.rgb,
                        frame.depth,
                        frame.nominal,
                        frame.K.astype(np.float32),
                    )
                    pred = (
                        class_prediction(probabilities, detector.threshold) > 0
                    ).astype(np.float32)
                else:
                    pred = np.zeros(frame.depth.shape, np.float32)
            data = np.load(row["cache"], mmap_mode="r", allow_pickle=False)
            yield (
                {**row, "eligible": status["eligible"]},
                pred,
                np.asarray(data[-1]),
            )

    score_rows(
        rows,
        predictions(),
        0.5,
        1,
        output,
        {
            "method": "frozen_single_frame",
            "detector_threshold": detector.threshold,
            "model_sha256": file_sha256(checkpoint),
            "input": info,
            "interpretation": "binary union of the original 3-class argmax and probability gate",
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "cache", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--split", required=True, choices=["val", "test", "confirm"])
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run_baseline(a.checkpoint, a.cache, a.split, a.output, a.device)


if __name__ == "__main__":
    main()
