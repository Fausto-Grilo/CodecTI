#!/usr/bin/env python3
"""
Test BWT (Burrows-Wheeler Transform) on real images from data_split/dev/

Tests:
1. Forward + Inverse reconstruction accuracy (perfect reversibility)
2. Multiple images
3. Different bit depths (8, 16)
4. Synthetic edge cases
5. Performance timing
6. Compression potential analysis (MTF + RLE after BWT)

Usage:
    python test_bwt_images.py                    # Run all tests on dev images (bit_depth=8)
    python test_bwt_images.py --bit-depth 16     # Test with 16-bit depth
    python test_bwt_images.py --all-depths       # Test all bit depths
    python test_bwt_images.py --synthetic        # Include synthetic edge case tests
    python test_bwt_images.py --verbose          # Detailed output
    python test_bwt_images.py --timing           # Show performance timing
    python test_bwt_images.py --compression      # Show BWT compression potential
    python -m pytest test_bwt_images.py -v       # Run as pytest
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
from codec.entropy_coders.bwt import bwt_encode, bwt_decode, bwt_decode_fast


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


def image_to_bytes(img: np.ndarray, bit_depth: int = 8) -> bytes:
    """Convert image to bytes for BWT processing."""
    if bit_depth == 8:
        return img.astype(np.uint8).tobytes()
    elif bit_depth == 16:
        return img.astype(np.uint16).tobytes()
    else:
        raise ValueError(f"Unsupported bit depth: {bit_depth}")


def bytes_to_image(data: bytes, shape: tuple, bit_depth: int = 8) -> np.ndarray:
    """Convert bytes back to image array."""
    if bit_depth == 8:
        return np.frombuffer(data, dtype=np.uint8).reshape(shape)
    elif bit_depth == 16:
        return np.frombuffer(data, dtype=np.uint16).reshape(shape)
    else:
        raise ValueError(f"Unsupported bit depth: {bit_depth}")


def compute_compression_potential(bwt_bytes: bytes) -> dict:
    """Analyze BWT output for compression potential (MTF + RLE)."""
    # Move-to-Front transform
    alphabet = list(range(256))
    mtf_output = []

    for b in bwt_bytes:
        idx = alphabet.index(b)
        mtf_output.append(idx)
        # Move to front
        alphabet.pop(idx)
        alphabet.insert(0, b)

    mtf_output = np.array(mtf_output, dtype=np.uint16)

    # Run-length encoding on MTF output
    rle_runs = []
    if len(mtf_output) > 0:
        current = mtf_output[0]
        count = 1
        for val in mtf_output[1:]:
            if val == current:
                count += 1
            else:
                rle_runs.append((current, count))
                current = val
                count = 1
        rle_runs.append((current, count))

    # Statistics
    unique_mtf = len(np.unique(mtf_output))
    zero_ratio = np.sum(mtf_output == 0) / len(mtf_output)
    rle_ratio = len(rle_runs) / len(mtf_output)

    return {
        'mtf_unique_symbols': unique_mtf,
        'mtf_zero_ratio': zero_ratio,
        'mtf_max_value': int(mtf_output.max()),
        'rle_num_runs': len(rle_runs),
        'rle_avg_run_length': len(mtf_output) / len(rle_runs) if rle_runs else 0,
        'rle_compression_ratio': rle_ratio,
    }


def _test_reconstruction(img: np.ndarray, name: str, bit_depth: int = 8,
                         verbose: bool = False, timing: bool = False,
                         compression: bool = False) -> dict:
    """Test forward + inverse reconstruction on an image."""
    shape = img.shape
    original_bytes = image_to_bytes(img, bit_depth)

    # Forward BWT
    start = time.perf_counter()
    bwt_bytes, primary_index = bwt_encode(original_bytes)
    forward_time = time.perf_counter() - start

    # Inverse BWT (standard)
    start_inv = time.perf_counter()
    decoded_bytes = bwt_decode(bwt_bytes, primary_index)
    inverse_time = time.perf_counter() - start_inv

    # Also test fast decoder
    start_fast = time.perf_counter()
    decoded_fast = bwt_decode_fast(bwt_bytes, primary_index)
    fast_time = time.perf_counter() - start_fast

    # Check perfect reconstruction
    perfect = original_bytes == decoded_bytes
    perfect_fast = original_bytes == decoded_fast

    # Compute diff if not perfect
    if not perfect:
        orig_arr = np.frombuffer(original_bytes, dtype=np.uint8 if bit_depth == 8 else np.uint16)
        dec_arr = np.frombuffer(decoded_bytes, dtype=np.uint8 if bit_depth == 8 else np.uint16)
        diff = np.abs(orig_arr.astype(np.int32) - dec_arr.astype(np.int32))
        max_diff = int(diff.max())
        mean_diff = float(diff.mean())
    else:
        max_diff = 0
        mean_diff = 0.0

    # Compression analysis
    comp_stats = {}
    if compression:
        comp_stats = compute_compression_potential(bwt_bytes)

    result = {
        'name': name,
        'shape': shape,
        'bit_depth': bit_depth,
        'size_bytes': len(original_bytes),
        'bwt_size_bytes': len(bwt_bytes),
        'primary_index': primary_index,
        'perfect': perfect,
        'perfect_fast': perfect_fast,
        'max_diff': max_diff,
        'mean_diff': mean_diff,
        'forward_time_ms': forward_time * 1000,
        'inverse_time_ms': inverse_time * 1000,
        'fast_time_ms': fast_time * 1000,
        'total_time_ms': (forward_time + inverse_time) * 1000,
        **comp_stats,
    }

    if verbose:
        comp_str = ""
        if compression:
            comp_str = (f" | MTF zeros: {comp_stats.get('mtf_zero_ratio', 0)*100:.1f}% "
                       f"| RLE runs: {comp_stats.get('rle_num_runs', 0)} "
                       f"| RLE ratio: {comp_stats.get('rle_compression_ratio', 0):.3f}")
        print(f"  {name}: perfect={perfect}, max_diff={max_diff}, "
              f"size={len(original_bytes)}->{len(bwt_bytes)} bytes "
              f"({forward_time*1000:.2f}+{inverse_time*1000:.2f}ms){comp_str}")

    return result


def generate_synthetic_tests(bit_depth: int = 8, verbose: bool = False) -> list:
    """Generate synthetic test cases for edge conditions."""
    results = []
    shape = (32, 32, 3)

    # Test 1: Constant color (all same value)
    for val in [0, 128, 255]:
        rgb = np.full(shape, val, dtype=np.uint8 if bit_depth == 8 else np.uint16)
        result = _test_reconstruction(rgb, f"constant_{val}", bit_depth, verbose)
        result['synthetic'] = True
        results.append(result)

    # Test 2: Gradient
    h, w = 32, 32
    r_grad = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
    g_grad = np.tile(np.linspace(0, 255, h, dtype=np.uint8), (w, 1)).T
    b_grad = 255 - r_grad
    rgb = np.stack([r_grad, g_grad, b_grad], axis=-1)
    if bit_depth == 16:
        rgb = rgb.astype(np.uint16)
    result = _test_reconstruction(rgb, "gradient_rgb", bit_depth, verbose)
    result['synthetic'] = True
    results.append(result)

    # Test 3: Checkerboard pattern
    checker = np.zeros((32, 32), dtype=np.uint8)
    checker[::2, ::2] = 255
    checker[1::2, 1::2] = 255
    rgb = np.stack([checker, checker, checker], axis=-1)
    if bit_depth == 16:
        rgb = rgb.astype(np.uint16)
    result = _test_reconstruction(rgb, "checkerboard", bit_depth, verbose)
    result['synthetic'] = True
    results.append(result)

    # Test 4: Single pixel variations
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[0, 0] = [255, 0, 0]
    rgb[0, 1] = [0, 255, 0]
    rgb[1, 0] = [0, 0, 255]
    rgb[1, 1] = [255, 255, 255]
    if bit_depth == 16:
        rgb = rgb.astype(np.uint16)
    result = _test_reconstruction(rgb, "corner_pixels", bit_depth, verbose)
    result['synthetic'] = True
    results.append(result)

    # Test 5: Max dynamic range
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.arange(64).reshape(8, 8) * 4  # 0-252
    rgb[:, :, 1] = 255 - rgb[:, :, 0]
    rgb[:, :, 2] = 128
    if bit_depth == 16:
        rgb = rgb.astype(np.uint16)
    result = _test_reconstruction(rgb, "max_dynamic_range", bit_depth, verbose)
    result['synthetic'] = True
    results.append(result)

    # Test 6: Random noise
    np.random.seed(42)
    rgb = np.random.randint(0, 256, shape, dtype=np.uint8)
    if bit_depth == 16:
        rgb = rgb.astype(np.uint16)
    result = _test_reconstruction(rgb, "random_noise", bit_depth, verbose)
    result['synthetic'] = True
    results.append(result)

    return results


def _test_bit_depth(bit_depth: int, dev_dir: Path, verbose: bool = False,
                    timing: bool = False, synthetic: bool = False,
                    compression: bool = False) -> dict:
    """Test BWT at a specific bit depth."""
    # Find all TIFF files
    tiff_files = sorted(dev_dir.glob("*.tiff")) + sorted(dev_dir.glob("*.tif"))

    if not tiff_files:
        return {'bit_depth': bit_depth, 'error': 'No TIFF files found'}

    print(f"\n{'='*70}")
    print(f"Testing BWT (bit_depth={bit_depth}) on {len(tiff_files)} images from {dev_dir}")
    print(f"{'='*70}")

    results = []
    for fname in tiff_files:
        try:
            img = load_tiff(str(fname))
            result = _test_reconstruction(img, fname.name, bit_depth, verbose, timing, compression)
            results.append(result)

            if not verbose:
                status = "✓ PERFECT" if result['perfect'] else "✗ FAILED"
                timing_str = ""
                if timing:
                    timing_str = f" | {result['forward_time_ms']:.1f}+{result['inverse_time_ms']:.1f}ms"
                comp_str = ""
                if compression and 'mtf_zero_ratio' in result:
                    comp_str = f" | MTF zeros: {result['mtf_zero_ratio']*100:.1f}%"
                print(f"{fname.name:20s} {status:12s} | shape={str(result['shape']):20s} "
                      f"| {result['size_bytes']:>8d} -> {result['bwt_size_bytes']:>8d} bytes{timing_str}{comp_str}")

        except Exception as e:
            print(f"{fname.name:20s} ERROR: {e}")
            results.append({'name': fname.name, 'error': str(e)})

    # Synthetic tests
    if synthetic:
        print(f"\n  Running synthetic edge case tests...")
        synth_results = generate_synthetic_tests(bit_depth, verbose)
        results.extend(synth_results)
        for r in synth_results:
            status = "✓ PERFECT" if r['perfect'] else "✗ FAILED"
            print(f"  {r['name']:25s} {status:12s}")

    # Summary
    valid_results = [r for r in results if 'perfect' in r]
    perfect_count = sum(1 for r in valid_results if r['perfect'])
    perfect_fast_count = sum(1 for r in valid_results if r['perfect_fast'])

    total_forward = sum(r.get('forward_time_ms', 0) for r in valid_results)
    total_inverse = sum(r.get('inverse_time_ms', 0) for r in valid_results)
    total_fast = sum(r.get('fast_time_ms', 0) for r in valid_results)
    total_size = sum(r.get('size_bytes', 0) for r in valid_results)
    total_bwt_size = sum(r.get('bwt_size_bytes', 0) for r in valid_results)
    total_pixels = sum(np.prod(r['shape'][:2]) * r['shape'][2] if len(r['shape']) == 3 else np.prod(r['shape'][:2]) for r in valid_results)

    summary = {
        'bit_depth': bit_depth,
        'total_images': len(valid_results),
        'perfect': perfect_count,
        'perfect_fast': perfect_fast_count,
        'failed': len(valid_results) - perfect_count,
        'total_pixels': total_pixels,
        'total_size_bytes': total_size,
        'total_bwt_size_bytes': total_bwt_size,
        'size_ratio': total_bwt_size / total_size if total_size > 0 else 1.0,
        'total_forward_ms': total_forward,
        'total_inverse_ms': total_inverse,
        'total_fast_ms': total_fast,
        'throughput_mpix_s': (total_pixels / 1e6) / ((total_forward + total_inverse) / 1000) if (total_forward + total_inverse) > 0 else 0,
    }

    print(f"\n  Summary: {perfect_count}/{len(valid_results)} images perfectly reconstructed (std)")
    print(f"           {perfect_fast_count}/{len(valid_results)} images perfectly reconstructed (fast)")
    if timing and valid_results:
        print(f"  Performance: {total_forward:.1f}ms forward + {total_inverse:.1f}ms inverse (std)")
        print(f"               {total_fast:.1f}ms inverse (fast)")
        print(f"               = {summary['throughput_mpix_s']:.1f} MPix/s")
    if compression and valid_results:
        avg_mtf_zero = np.mean([r.get('mtf_zero_ratio', 0) for r in valid_results if 'mtf_zero_ratio' in r])
        avg_rle_ratio = np.mean([r.get('rle_compression_ratio', 0) for r in valid_results if 'rle_compression_ratio' in r])
        print(f"  Compression potential: MTF zero ratio: {avg_mtf_zero*100:.1f}% | RLE ratio: {avg_rle_ratio:.3f}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Test BWT (Burrows-Wheeler Transform) on images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--bit-depth', type=int, default=8, choices=[8, 16],
                        help='Bit depth to test (default: 8)')
    parser.add_argument('--all-depths', action='store_true',
                        help='Test all bit depths (8, 16)')
    parser.add_argument('--dev-dir', type=Path, default=Path("data_split/dev"),
                        help='Directory with dev TIFF images (default: data_split/dev)')
    parser.add_argument('--synthetic', action='store_true',
                        help='Include synthetic edge case tests')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output per image')
    parser.add_argument('--timing', '-t', action='store_true',
                        help='Show performance timing')
    parser.add_argument('--compression', '-c', action='store_true',
                        help='Show BWT compression potential analysis (MTF + RLE)')
    parser.add_argument('--pytest', action='store_true',
                        help='Exit with code suitable for pytest (0=pass, 1=fail)')

    args = parser.parse_args()

    dev_dir = args.dev_dir
    if not dev_dir.is_dir():
        print(f"Directory not found: {dev_dir}")
        return 1

    bit_depths = [8, 16] if args.all_depths else [args.bit_depth]

    all_summaries = []
    overall_perfect = True

    for bd in bit_depths:
        summary = _test_bit_depth(bd, dev_dir, args.verbose, args.timing, args.synthetic, args.compression)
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
                  f"size ratio: {s['size_ratio']:.3f}, "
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
import pytest

def test_bwt_perfect_reconstruction_8bit():
    """Test BWT perfect reconstruction at 8-bit depth on dev images."""
    dev_dir = Path("data_split/dev")
    if not dev_dir.is_dir():
        pytest.skip("data_split/dev not found")
    summary = _test_bit_depth(8, dev_dir, verbose=False, timing=False, synthetic=False, compression=False)
    assert 'error' not in summary
    assert summary['failed'] == 0
    assert summary['perfect'] > 0
    assert summary['perfect_fast'] > 0


def test_bwt_perfect_reconstruction_16bit():
    """Test BWT perfect reconstruction at 16-bit depth on dev images."""
    dev_dir = Path("data_split/dev")
    if not dev_dir.is_dir():
        pytest.skip("data_split/dev not found")
    summary = _test_bit_depth(16, dev_dir, verbose=False, timing=False, synthetic=False, compression=False)
    assert 'error' not in summary
    assert summary['failed'] == 0
    assert summary['perfect'] > 0
    assert summary['perfect_fast'] > 0


def test_bwt_perfect_reconstruction_all_depths():
    """Test BWT perfect reconstruction at all bit depths."""
    dev_dir = Path("data_split/dev")
    if not dev_dir.is_dir():
        pytest.skip("data_split/dev not found")
    for bd in [8, 16]:
        summary = _test_bit_depth(bd, dev_dir, verbose=False, timing=False, synthetic=False, compression=False)
        assert 'error' not in summary, f"bit_depth={bd}: {summary.get('error')}"
        assert summary['failed'] == 0, f"bit_depth={bd}: {summary['failed']} failed"
        assert summary['perfect'] > 0
        assert summary['perfect_fast'] > 0


def test_bwt_synthetic_edge_cases():
    """Test BWT on synthetic edge case images."""
    for bd in [8, 16]:
        synth_results = generate_synthetic_tests(bd, verbose=False)
        for r in synth_results:
            assert r['perfect'], f"Synthetic test {r['name']} (bit_depth={bd}) failed: max_diff={r['max_diff']}"
            assert r['perfect_fast'], f"Fast decoder failed for {r['name']} (bit_depth={bd})"


def test_bwt_roundtrip_empty():
    """Test BWT roundtrip on empty data."""
    encoded, idx = bwt_encode(b"")
    decoded = bwt_decode(encoded, idx)
    decoded_fast = bwt_decode_fast(encoded, idx)
    assert encoded == b""
    assert idx == 0
    assert decoded == b""
    assert decoded_fast == b""


def test_bwt_roundtrip_single_byte():
    """Test BWT roundtrip on single byte."""
    for val in [0, 1, 128, 255]:
        data = bytes([val])
        encoded, idx = bwt_encode(data)
        decoded = bwt_decode(encoded, idx)
        decoded_fast = bwt_decode_fast(encoded, idx)
        assert decoded == data, f"Failed for byte {val}"
        assert decoded_fast == data, f"Fast failed for byte {val}"


def test_bwt_roundtrip_known():
    """Test BWT with known BANANA example."""
    test_data = b"BANANA"
    encoded, idx = bwt_encode(test_data)
    decoded = bwt_decode(encoded, idx)
    decoded_fast = bwt_decode_fast(encoded, idx)
    assert decoded == test_data
    assert decoded_fast == test_data
    # BWT of BANANA (standard, no $ terminator) = ANNBAA, primary_index = 3
    assert encoded == b"ANNBAA"
    assert idx == 3