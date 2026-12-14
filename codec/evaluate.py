#!/usr/bin/env python3
"""
Evaluation script for Phase 2: pipeline comparison (fast, no ablation).
"""

import numpy as np
import tifffile
import json
import time
from pathlib import Path
from collections import defaultdict

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from codec.pipeline import PIPELINES, _encode_image, _decode_image


DATA_DIR = Path("/mnt/c/Users/faust/Desktop/Escola/2º ano/1º Semestre/TI/Codec/data_split/dev")
OUTPUT_DIR = Path("/mnt/c/Users/faust/Desktop/Escola/2º ano/1º Semestre/TI/Codec/test_results")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_image(path):
    img = tifffile.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[-1] == 4:
        img = img[..., :3]
    elif img.shape[-1] > 3:
        img = img[..., :3]
    return img.astype(np.uint8)


def test_pipeline_on_image(img: np.ndarray, pipeline_id: str) -> dict:
    start = time.perf_counter()
    bits, metadata = _encode_image(img, pipeline_id)
    encode_time = time.perf_counter() - start

    start = time.perf_counter()
    decoded = _decode_image(bits, metadata)
    decode_time = time.perf_counter() - start

    lossless = np.array_equal(img, decoded)
    original_size = img.nbytes
    compressed_size = len(bits)
    ratio = original_size / compressed_size if compressed_size > 0 else 0

    return {
        "pipeline": pipeline_id,
        "original_size": int(original_size),
        "compressed_size": int(compressed_size),
        "ratio": float(ratio),
        "lossless": bool(lossless),
        "encode_time": float(encode_time),
        "decode_time": float(decode_time),
        "total_time": float(encode_time + decode_time),
    }


def main():
    image_paths = list(DATA_DIR.rglob("*.tiff"))
    print(f"Found {len(image_paths)} images in dev set")

    all_results = []

    for i, img_path in enumerate(image_paths):
        print(f"\n[{i+1}/{len(image_paths)}] Testing {img_path.relative_to(DATA_DIR)}")
        img = load_image(img_path)
        print(f"  Shape: {img.shape}")

        img_results = []
        for pid in PIPELINES:
            result = test_pipeline_on_image(img, pid)
            result["image"] = str(img_path.relative_to(DATA_DIR))
            img_results.append(result)

            status = "✓" if result["lossless"] else "✗"
            print(f"  {status} {PIPELINES[pid]['name']:<45} {result['ratio']:.2f}x ({result['total_time']:.3f}s)")

        all_results.extend(img_results)

    # Save results
    with open(OUTPUT_DIR / "phase2_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\nResults saved to test_results/")
    print_summary(all_results)


def print_summary(results):
    print("\n" + "=" * 90)
    print("SUMMARY BY PIPELINE (dev set)")
    print("=" * 90)

    pipelines = defaultdict(list)
    for r in results:
        if r["lossless"]:
            pipelines[r["pipeline"]].append(r)

    print(f"\n{'Pipeline':<45} {'Count':>5} {'Avg Ratio':>10} {'Median':>10} {'Best':>8} {'Avg Time':>10}")
    print("-" * 90)

    for pid, vals in sorted(pipelines.items(), key=lambda x: -np.median([v['ratio'] for v in x[1]])):
        ratios = [v['ratio'] for v in vals]
        avg_time = np.mean([v['total_time'] for v in vals])
        print(f"{PIPELINES[pid]['name']:<45} {len(vals):>5} {np.mean(ratios):>10.2f} {np.median(ratios):>10.2f} {max(ratios):>8.2f} {avg_time:>9.3f}s")

    # Statistical significance
    if HAS_SCIPY:
        print("\n" + "=" * 90)
        print("STATISTICAL SIGNIFICANCE (Wilcoxon signed-rank test)")
        print("=" * 90)

        by_image = defaultdict(dict)
        for r in results:
            if r["lossless"]:
                by_image[r["image"]][r["pipeline"]] = r["ratio"]

        pipeline_ids = list(PIPELINES.keys())
        for i, p1 in enumerate(pipeline_ids):
            for p2 in pipeline_ids[i+1:]:
                ratios1 = []
                ratios2 = []
                for img, ratios in by_image.items():
                    if p1 in ratios and p2 in ratios:
                        ratios1.append(ratios[p1])
                        ratios2.append(ratios[p2])
                if len(ratios1) >= 5:
                    stat, pval = stats.wilcoxon(ratios1, ratios2, alternative='two-sided')
                    sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
                    better = p1 if np.mean(ratios1) > np.mean(ratios2) else p2
                    print(f"  {PIPELINES[p1]['name']} vs {PIPELINES[p2]['name']}: {sig} (p={pval:.4f}, {PIPELINES[better]['name']} better)")
    else:
        print("\n[SciPy not available - skipping statistical tests]")


if __name__ == "__main__":
    main()