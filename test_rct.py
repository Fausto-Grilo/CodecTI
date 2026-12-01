#!/usr/bin/env python3
"""
Test RCT (Reversible Color Transform) on real images from data_split/dev/

Tests:
1. Forward + Inverse reconstruction accuracy (perfect reversibility)
2. Multiple images
3. Different bit depths (8, 10, 12, 16)
4. Edge cases (synthetic images)
5. Statistics on transformed components
6. Performance timing

Usage:
    python test_rct.py                    # Run all tests on dev images (bit_depth=8)
    python test_rct.py --bit-depth 16     # Test with 16-bit depth
    python test_rct.py --all-depths       # Test all bit depths
    python test_rct.py --synthetic        # Include synthetic edge case tests
    python test_rct.py --verbose          # Detailed output
    python test_rct.py --timing           # Show performance timing
    python -m pytest test_rct.py -v       # Run as pytest
"""

import sys
import os
import argparse
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import tifffile
    HAS_TIFFFILE = True
except ImportError:
    HAS_TIFFFILE = False

import numpy as np
from codec.color_transforms import RCT


def load_tiff(path: str) -> np.ndarray:
    """Load TIFF image as numpy array."""
    if HAS_TIFFFILE:
        img = tifffile.imread(path)
        return img
    elif HAS_PIL:
        with Image.open(path) as im:
            return np.array(im)
    else:
        raise RuntimeError("Need either tifffile or Pillow to read TIFF images")


def _test_reconstruction(rct: RCT, rgb: np.ndarray, name: str, verbose: bool = False) -> dict:
    """Test forward + inverse reconstruction on an image."""
    start = time.perf_counter()

    # Ensure 3 channels
    if rgb.ndim == 2:
        # Grayscale - convert to RGB by replicating
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    elif rgb.shape[-1] == 4:
        # RGBA - drop alpha
        rgb = rgb[..., :3]

    # Forward transform
    transformed = rct.forward_block(rgb)
    forward_time = time.perf_counter() - start

    # Inverse transform
    start_inv = time.perf_counter()
    reconstructed = rct.inverse_block(transformed)
    inverse_time = time.perf_counter() - start_inv

    # Check perfect reconstruction
    diff = np.abs(rgb.astype(np.int32) - reconstructed.astype(np.int32))
    max_diff = diff.max()
    mean_diff = diff.mean()
    perfect = max_diff == 0

    # Stats on components
    y, cb, cr = transformed[..., 0], transformed[..., 1], transformed[..., 2]

    result = {
        'name': name,
        'shape': rgb.shape,
        'perfect': perfect,
        'max_diff': int(max_diff),
        'mean_diff': float(mean_diff),
        'y_range': (int(y.min()), int(y.max())),
        'cb_range': (int(cb.min()), int(cb.max())),
        'cr_range': (int(cr.min()), int(cr.max())),
        'y_mean': float(y.mean()),
        'cb_mean': float(cb.mean()),
        'cr_mean': float(cr.mean()),
        'forward_time_ms': forward_time * 1000,
        'inverse_time_ms': inverse_time * 1000,
        'total_time_ms': (forward_time + inverse_time) * 1000,
    }

    if verbose:
        print(f"  {name}: perfect={perfect}, max_diff={max_diff:.4f}, "
              f"Y[{y.min():4d},{y.max():4d}] Cb[{cb.min():5d},{cb.max():5d}] "
              f"Cr[{cr.min():5d},{cr.max():5d}] "
              f"({forward_time*1000:.2f}+{inverse_time*1000:.2f}ms)")

    return result


def generate_synthetic_tests(rct: RCT, verbose: bool = False) -> list:
    """Generate synthetic test cases for edge conditions."""
    results = []

    # Test 1: Constant color (all same value)
    for val in [0, 128, 255]:
        rgb = np.full((16, 16, 3), val, dtype=np.uint8)
        result = _test_reconstruction(rct, rgb, f"constant_{val}", verbose)
        result['synthetic'] = True
        results.append(result)

    # Test 2: Gradient
    h, w = 32, 32
    r_grad = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
    g_grad = np.tile(np.linspace(0, 255, h, dtype=np.uint8), (w, 1)).T
    b_grad = 255 - r_grad
    rgb = np.stack([r_grad, g_grad, b_grad], axis=-1)
    result = _test_reconstruction(rct, rgb, "gradient_rgb", verbose)
    result['synthetic'] = True
    results.append(result)

    # Test 3: Checkerboard pattern
    checker = np.zeros((32, 32), dtype=np.uint8)
    checker[::2, ::2] = 255
    checker[1::2, 1::2] = 255
    rgb = np.stack([checker, checker, checker], axis=-1)
    result = _test_reconstruction(rct, rgb, "checkerboard", verbose)
    result['synthetic'] = True
    results.append(result)

    # Test 4: Single pixel variations
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[0, 0] = [255, 0, 0]
    rgb[0, 1] = [0, 255, 0]
    rgb[1, 0] = [0, 0, 255]
    rgb[1, 1] = [255, 255, 255]
    result = _test_reconstruction(rct, rgb, "corner_pixels", verbose)
    result['synthetic'] = True
    results.append(result)

    # Test 5: Max dynamic range
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.arange(64).reshape(8, 8) * 4  # 0-252
    rgb[:, :, 1] = 255 - rgb[:, :, 0]
    rgb[:, :, 2] = 128
    result = _test_reconstruction(rct, rgb, "max_dynamic_range", verbose)
    result['synthetic'] = True
    results.append(result)

    return results


def _test_bit_depth(bit_depth: int, dev_dir: Path, verbose: bool = False,
                    timing: bool = False, synthetic: bool = False) -> dict:
    """Test RCT at a specific bit depth."""
    rct = RCT(bit_depth=bit_depth)

    # Find all TIFF files
    tiff_files = sorted(dev_dir.glob("*.tiff")) + sorted(dev_dir.glob("*.tif"))

    if not tiff_files:
        return {'bit_depth': bit_depth, 'error': 'No TIFF files found'}

    print(f"\n{'='*70}")
    print(f"Testing RCT (bit_depth={bit_depth}) on {len(tiff_files)} images from {dev_dir}")
    print(f"{'='*70}")

    results = []
    for fname in tiff_files:
        try:
            rgb = load_tiff(str(fname))
            result = _test_reconstruction(rct, rgb, fname.name, verbose)
            results.append(result)

            if not verbose:
                status = "✓ PERFECT" if result['perfect'] else "✗ FAILED"
                timing_str = ""
                if timing:
                    timing_str = f" | {result['forward_time_ms']:.1f}+{result['inverse_time_ms']:.1f}ms"
                print(f"{fname.name:20s} {status:12s} | shape={str(result['shape']):20s} "
                      f"| Y∈[{result['y_range'][0]:3d},{result['y_range'][1]:3d}] "
                      f"Cb∈[{result['cb_range'][0]:4d},{result['cb_range'][1]:4d}] "
                      f"Cr∈[{result['cr_range'][0]:4d},{result['cr_range'][1]:4d}]{timing_str}")

        except Exception as e:
            print(f"{fname.name:20s} ERROR: {e}")
            results.append({'name': fname.name, 'error': str(e)})

    # Synthetic tests
    if synthetic:
        print(f"\n  Running synthetic edge case tests...")
        synth_results = generate_synthetic_tests(rct, verbose)
        results.extend(synth_results)
        for r in synth_results:
            status = "✓ PERFECT" if r['perfect'] else "✗ FAILED"
            print(f"  {r['name']:25s} {status:12s}")

    # Summary
    valid_results = [r for r in results if 'perfect' in r]
    perfect_count = sum(1 for r in valid_results if r['perfect'])

    total_forward = sum(r.get('forward_time_ms', 0) for r in valid_results)
    total_inverse = sum(r.get('inverse_time_ms', 0) for r in valid_results)
    total_pixels = sum(np.prod(r['shape'][:2]) for r in valid_results)

    summary = {
        'bit_depth': bit_depth,
        'total_images': len(valid_results),
        'perfect': perfect_count,
        'failed': len(valid_results) - perfect_count,
        'total_pixels': total_pixels,
        'total_forward_ms': total_forward,
        'total_inverse_ms': total_inverse,
        'throughput_mpix_s': (total_pixels / 1e6) / ((total_forward + total_inverse) / 1000) if (total_forward + total_inverse) > 0 else 0,
    }

    print(f"\n  Summary: {perfect_count}/{len(valid_results)} images perfectly reconstructed")
    if timing and valid_results:
        print(f"  Performance: {total_forward:.1f}ms forward + {total_inverse:.1f}ms inverse "
              f"= {summary['throughput_mpix_s']:.1f} MPix/s")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Test RCT (Reversible Color Transform) on images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--bit-depth', type=int, default=8, choices=[8, 10, 12, 16],
                        help='Bit depth to test (default: 8)')
    parser.add_argument('--all-depths', action='store_true',
                        help='Test all bit depths (8, 10, 12, 16)')
    parser.add_argument('--dev-dir', type=Path, default=Path("data_split/dev"),
                        help='Directory with dev TIFF images (default: data_split/dev)')
    parser.add_argument('--synthetic', action='store_true',
                        help='Include synthetic edge case tests')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output per image')
    parser.add_argument('--timing', '-t', action='store_true',
                        help='Show performance timing')
    parser.add_argument('--pytest', action='store_true',
                        help='Exit with code suitable for pytest (0=pass, 1=fail)')

    args = parser.parse_args()

    dev_dir = args.dev_dir
    if not dev_dir.is_dir():
        print(f"Directory not found: {dev_dir}")
        return 1

    bit_depths = [8, 10, 12, 16] if args.all_depths else [args.bit_depth]

    all_summaries = []
    overall_perfect = True

    for bd in bit_depths:
        summary = _test_bit_depth(bd, dev_dir, args.verbose, args.timing, args.synthetic)
        if 'error' in summary:
            print(f"  ERROR: {summary['error']}")
            overall_perfect = False
        else:
            all_summaries.append(summary)
            if summary['failed'] > 0:
                overall_perfect = False

    # Overall summary
    if len(bit_depths) > 1:
        print(f"\n{'='*70}")
        print("OVERALL SUMMARY")
        print(f"{'='*70}")
        for s in all_summaries:
            print(f"  bit_depth={s['bit_depth']:2d}: {s['perfect']:3d}/{s['total_images']:3d} perfect, "
                  f"{s['throughput_mpix_s']:.1f} MPix/s")
        print(f"{'='*70}")

    if args.pytest:
        return 0 if overall_perfect else 1

    if overall_perfect:
        print("ALL TESTS PASSED ✓")
        return 0
    else:
        print("SOME TESTS FAILED ✗")
        return 1


if __name__ == "__main__":
    sys.exit(main())


# Pytest test functions
def test_rct_perfect_reconstruction_8bit():
    """Test RCT perfect reconstruction at 8-bit depth on dev images."""
    dev_dir = Path("data_split/dev")
    if not dev_dir.is_dir():
        pytest.skip("data_split/dev not found")
    summary = _test_bit_depth(8, dev_dir, verbose=False, timing=False, synthetic=False)
    assert 'error' not in summary
    assert summary['failed'] == 0
    assert summary['perfect'] > 0


def test_rct_perfect_reconstruction_all_depths():
    """Test RCT perfect reconstruction at all bit depths."""
    dev_dir = Path("data_split/dev")
    if not dev_dir.is_dir():
        pytest.skip("data_split/dev not found")
    for bd in [8, 10, 12, 16]:
        summary = _test_bit_depth(bd, dev_dir, verbose=False, timing=False, synthetic=False)
        assert 'error' not in summary, f"bit_depth={bd}: {summary.get('error')}"
        assert summary['failed'] == 0, f"bit_depth={bd}: {summary['failed']} failed"
        assert summary['perfect'] > 0


def test_rct_synthetic_edge_cases():
    """Test RCT on synthetic edge case images."""
    rct = RCT(bit_depth=8)
    synth_results = generate_synthetic_tests(rct, verbose=False)
    for r in synth_results:
        assert r['perfect'], f"Synthetic test {r['name']} failed: max_diff={r['max_diff']}"


def test_rct_roundtrip_single_pixel():
    """Test RCT roundtrip on single pixel values."""
    rct = RCT(bit_depth=8)
    # Test all combinations of 0, 128, 255
    for r in [0, 128, 255]:
        for g in [0, 128, 255]:
            for b in [0, 128, 255]:
                y, cb, cr = rct.forward(r, g, b)
                r2, g2, b2 = rct.inverse(y, cb, cr)
                assert r == r2 and g == g2 and b == b2, f"Failed for ({r},{g},{b}) -> ({r2},{g2},{b2})"


def test_rct_forward_inverse_shapes():
    """Test that forward/inverse preserve array shapes."""
    rct = RCT(bit_depth=8)
    # Test HWC format
    rgb_hwc = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    transformed = rct.forward_block(rgb_hwc)
    reconstructed = rct.inverse_block(transformed)
    assert transformed.shape == rgb_hwc.shape
    assert reconstructed.shape == rgb_hwc.shape
    # Test CHW format
    rgb_chw = np.random.randint(0, 256, (3, 64, 64), dtype=np.uint8)
    transformed = rct.forward_block(rgb_chw)
    reconstructed = rct.inverse_block(transformed)
    assert transformed.shape == rgb_chw.shape
    assert reconstructed.shape == rgb_chw.shape


# Import pytest at module level for the test functions
import pytest