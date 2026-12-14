#!/usr/bin/env python3
"""
Comprehensive pipeline testing script for the codec.
Tests all predictor + entropy coder combinations on real TIFF images.
"""

import numpy as np
import tifffile
import time
import os
import json
from pathlib import Path
from collections import defaultdict

# Import all codec components
from codec.color_transforms import RCT
from codec.predictors import MED, GAP, Average
from codec.entropy_coders.huffman import Huffman
from codec.entropy_coders.golomb_rice import GolombRice
from codec.entropy_coders.aritmeticos import Aritmetico


# Configuration
DATA_DIR = Path("/mnt/c/Users/faust/Desktop/Escola/2º ano/1º Semestre/TI/Codec/data_split")
OUTPUT_DIR = Path("/mnt/c/Users/faust/Desktop/Escola/2º ano/1º Semestre/TI/Codec/test_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Limit for testing - remove or increase for full run
MAX_IMAGES = 20
MAX_PIXELS = 1280 * 1280  # Allow 512x512 images
CROP_SIZE = 256  # Crop large images to this size for testing

PREDICTORS = {
    "MED": MED,
    "GAP": GAP,
    "Average": Average,
}

ENTROPY_CODERS = {
    "Huffman": "huffman",
    "GolombRice_k2": "golomb_rice_k2",
    "GolombRice_k4": "golomb_rice_k4",
    "GolombRice_auto": "golomb_rice_auto",
    "Arithmetic": "arithmetic",
}


def load_image(path):
    """Load TIFF image as uint8 RGB array, optionally cropping to CROP_SIZE."""
    img = tifffile.imread(path)
    if img.ndim == 2:
        # Grayscale -> replicate to 3 channels
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[-1] == 4:
        # RGBA -> drop alpha
        img = img[..., :3]
    elif img.shape[-1] > 3:
        # Multi-channel -> take first 3
        img = img[..., :3]

    # Crop to center if larger than CROP_SIZE
    h, w = img.shape[:2]
    if h > CROP_SIZE or w > CROP_SIZE:
        y0 = (h - CROP_SIZE) // 2
        x0 = (w - CROP_SIZE) // 2
        img = img[y0:y0+CROP_SIZE, x0:x0+CROP_SIZE]
        print(f"  Cropped to {CROP_SIZE}x{CROP_SIZE}")

    return img.astype(np.uint8)


def apply_color_transform(r, g, b, inverse=False):
    """Apply RCT color transform."""
    rct = RCT()
    if inverse:
        return rct.inverse(r, g, b)
    return rct.forward(r, g, b)


def apply_predictor(channel, predictor_class, minimo=0, maximo=255, inverse=False):
    """Apply predictor to a channel."""
    p = predictor_class(minimo=minimo, maximo=maximo)
    if inverse:
        return p.descodificar(channel)
    return p.codificar(channel)


def encode_huffman(data):
    """Encode with Huffman. Returns (compressed_size_bytes, bits, coder)."""
    coder = Huffman()
    bits, tree, n = coder.encode(data.flatten())
    return len(bits), bits, (coder, n)


def decode_huffman(bits, state, shape):
    """Decode with Huffman."""
    coder, n = state
    decoded = coder.decode(bits, n)
    return np.array(decoded, dtype=np.int32).reshape(shape)


def encode_golomb_rice(data, k):
    """Encode with Golomb-Rice. Returns (compressed_size_bytes, bits, k_used)."""
    coder = GolombRice(k=k)
    bits, k_used, n = coder.encode_residuo(data.flatten())
    return len(bits), bits, k_used


def decode_golomb_rice(bits, state, shape):
    """Decode with Golomb-Rice."""
    k, n = state
    coder = GolombRice(k=k)
    decoded = coder.decode_residuo(bits, n, k=k)
    return np.array(decoded, dtype=np.int32).reshape(shape)


def encode_golomb_rice(data, k):
    """Encode with Golomb-Rice. Returns (compressed_size_bytes, bits, k_used)."""
    coder = GolombRice(k=k)
    bits, k_used, n = coder.encode_residuo(data.flatten())
    return len(bits), bits, (k_used, n)


def encode_arithmetic(data):
    """Encode with Arithmetic coding. Returns (compressed_size_bytes, bits, freq)."""
    coder = Aritmetico()
    bits, freq, n = coder.encode(data.flatten())
    return len(bits), bits, freq


def decode_arithmetic(bits, freq, shape):
    """Decode with Arithmetic coding."""
    coder = Aritmetico()
    n = np.prod(shape)
    decoded = coder.decode(bits, n, freq)
    return np.array(decoded, dtype=np.int32).reshape(shape)


def test_single_pipeline(image, predictor_name, entropy_name):
    """Test one predictor + entropy coder combination on an image."""
    r, g, b = image[..., 0], image[..., 1], image[..., 2]
    orig_size = r.nbytes + g.nbytes + b.nbytes

    start_time = time.perf_counter()

    try:
        # Color transform
        y, cb, cr = apply_color_transform(r, g, b)

        # Predictors
        Pred = PREDICTORS[predictor_name]
        p = Pred()
        p_cb = Pred(minimo=-255, maximo=255)
        p_cr = Pred(minimo=-255, maximo=255)

        ry = apply_predictor(y, Pred)
        rcb = apply_predictor(cb, Pred, minimo=-255, maximo=255)
        rcr = apply_predictor(cr, Pred, minimo=-255, maximo=255)

        all_residuals = np.concatenate([ry.flatten(), rcb.flatten(), rcr.flatten()])

        # Entropy coding
        if entropy_name == "huffman":
            comp_size, bits, coder = encode_huffman(all_residuals)
            decoded = decode_huffman(bits, coder, all_residuals.shape)
            ry2 = decoded[:ry.size].reshape(ry.shape)
            rcb2 = decoded[ry.size:ry.size+rcb.size].reshape(rcb.shape)
            rcr2 = decoded[ry.size+rcb.size:].reshape(rcr.shape)

        elif entropy_name == "golomb_rice_k2":
            comp_size, bits, state = encode_golomb_rice(all_residuals, k=2)
            decoded = decode_golomb_rice(bits, state, all_residuals.shape)
            ry2 = decoded[:ry.size].reshape(ry.shape)
            rcb2 = decoded[ry.size:ry.size+rcb.size].reshape(rcb.shape)
            rcr2 = decoded[ry.size+rcb.size:].reshape(rcr.shape)

        elif entropy_name == "golomb_rice_k4":
            comp_size, bits, state = encode_golomb_rice(all_residuals, k=4)
            decoded = decode_golomb_rice(bits, state, all_residuals.shape)
            ry2 = decoded[:ry.size].reshape(ry.shape)
            rcb2 = decoded[ry.size:ry.size+rcb.size].reshape(rcb.shape)
            rcr2 = decoded[ry.size+rcb.size:].reshape(rcr.shape)

        elif entropy_name == "golomb_rice_auto":
            comp_size, bits, state = encode_golomb_rice(all_residuals, k=None)
            decoded = decode_golomb_rice(bits, state, all_residuals.shape)
            ry2 = decoded[:ry.size].reshape(ry.shape)
            rcb2 = decoded[ry.size:ry.size+rcb.size].reshape(rcb.shape)
            rcr2 = decoded[ry.size+rcb.size:].reshape(rcr.shape)

        elif entropy_name == "arithmetic":
            comp_size, bits, freq = encode_arithmetic(all_residuals)
            decoded = decode_arithmetic(bits, freq, all_residuals.shape)
            ry2 = decoded[:ry.size].reshape(ry.shape)
            rcb2 = decoded[ry.size:ry.size+rcb.size].reshape(rcb.shape)
            rcr2 = decoded[ry.size+rcb.size:].reshape(rcr.shape)

        else:
            return None

        # Inverse predictors
        y2 = apply_predictor(ry2, Pred, inverse=True)
        cb2 = apply_predictor(rcb2, Pred, minimo=-255, maximo=255, inverse=True)
        cr2 = apply_predictor(rcr2, Pred, minimo=-255, maximo=255, inverse=True)

        # Inverse color transform
        r2, g2, b2 = apply_color_transform(y2, cb2, cr2, inverse=True)

        # Verify lossless
        lossless = (np.array_equal(r, r2) and
                   np.array_equal(g, g2) and
                   np.array_equal(b, b2))

        elapsed = time.perf_counter() - start_time
        ratio = orig_size / comp_size if comp_size > 0 else 0

        return {
            "predictor": predictor_name,
            "entropy": entropy_name,
            "original_size": orig_size,
            "compressed_size": comp_size,
            "ratio": ratio,
            "lossless": lossless,
            "time_sec": elapsed,
            "error": None
        }

    except Exception as e:
        elapsed = time.perf_counter() - start_time
        return {
            "predictor": predictor_name,
            "entropy": entropy_name,
            "original_size": orig_size,
            "compressed_size": 0,
            "ratio": 0,
            "lossless": False,
            "time_sec": elapsed,
            "error": str(e)
        }


def main():
    # Find all TIFF images
    image_paths = list(DATA_DIR.rglob("*.tiff"))
    print(f"Found {len(image_paths)} TIFF images")

    # Limit for quick testing (remove limit for full run)
    # image_paths = image_paths[:20]

    all_results = []

    for i, img_path in enumerate(image_paths):
        if i >= MAX_IMAGES:
            print(f"\nReached MAX_IMAGES limit ({MAX_IMAGES}), stopping.")
            break

        print(f"\n[{i+1}/{min(len(image_paths), MAX_IMAGES)}] Testing {img_path.relative_to(DATA_DIR)}")

        try:
            image = load_image(img_path)
            print(f"  Shape: {image.shape}, Range: {image.min()}-{image.max()}")
        except Exception as e:
            print(f"  Failed to load: {e}")
            continue

        img_results = []
        for pred_name in PREDICTORS:
            for ent_display, ent_name in ENTROPY_CODERS.items():
                result = test_single_pipeline(image, pred_name, ent_name)
                if result is None:
                    print(f"  ✗ {pred_name:<10} {ent_display:<15} SKIPPED")
                    continue
                result["image"] = str(img_path.relative_to(DATA_DIR))
                img_results.append(result)

                status = "✓" if result["lossless"] else "✗"
                err = f" ({result['error']})" if result["error"] else ""
                print(f"  {status} {pred_name:<10} {ent_display:<15} {result['ratio']:.2f}x {result['time_sec']:.3f}s{err}")

        all_results.extend(img_results)

    # Save results
    output_file = OUTPUT_DIR / "pipeline_results.json"
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_file}")

    # Print summary
    print_summary(all_results)


def print_summary(results):
    """Print aggregate statistics."""
    print("\n" + "=" * 80)
    print("SUMMARY BY PIPELINE")
    print("=" * 80)

    # Group by pipeline
    pipelines = defaultdict(list)
    for r in results:
        if r["error"] is None:
            key = f"{r['predictor']} + {r['entropy']}"
            pipelines[key].append(r)

    print(f"\n{'Pipeline':<30} {'Count':>6} {'Avg Ratio':>10} {'Median Ratio':>12} {'Lossless%':>10} {'Avg Time':>10}")
    print("-" * 80)

    for pipe, vals in sorted(pipelines.items(), key=lambda x: -np.median([v['ratio'] for v in x[1]])):
        ratios = [v['ratio'] for v in vals]
        lossless_pct = sum(v['lossless'] for v in vals) / len(vals) * 100
        avg_time = np.mean([v['time_sec'] for v in vals])
        print(f"{pipe:<30} {len(vals):>6} {np.mean(ratios):>10.2f} {np.median(ratios):>12.2f} {lossless_pct:>9.1f}% {avg_time:>9.3f}s")

    # Best per image
    print("\n" + "=" * 80)
    print("BEST PIPELINE PER IMAGE")
    print("=" * 80)

    by_image = defaultdict(list)
    for r in results:
        if r["error"] is None:
            by_image[r["image"]].append(r)

    for img, vals in sorted(by_image.items()):
        best = max(vals, key=lambda x: x["ratio"])
        print(f"{img:<50} {best['predictor']:<8} + {best['entropy']:<15} {best['ratio']:.2f}x")


if __name__ == "__main__":
    main()