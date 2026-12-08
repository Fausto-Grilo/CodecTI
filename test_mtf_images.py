#!/usr/bin/env python3
"""
Test MTF transform on images from data_split/dev

Pipeline: Image -> BWT -> MTF -> inverse MTF -> inverse BWT -> verify
"""

import sys
import os
import time

sys.path.insert(0, '/mnt/c/Users/faust/Desktop/Escola/2º ano/1º Semestre/TI/Codec')

from codec.entropy_coders import bwt_encode, bwt_decode, mtf_encode, mtf_decode

DEV_DIR = '/mnt/c/Users/faust/Desktop/Escola/2º ano/1º Semestre/TI/Codec/data_split/dev'


def test_image(image_path: str) -> dict:
    """Test BWT+MTF pipeline on a single image."""
    with open(image_path, 'rb') as f:
        data = f.read()

    name = os.path.basename(image_path)
    original_size = len(data)

    # BWT - use single block (pydivsufsort handles large inputs efficiently)
    start = time.perf_counter()
    bwt_data, idx = bwt_encode(data)
    bwt_time = time.perf_counter() - start

    # MTF
    start = time.perf_counter()
    mtf_data = mtf_encode(bwt_data)
    mtf_time = time.perf_counter() - start

    # Inverse MTF
    start = time.perf_counter()
    mtf_dec = mtf_decode(mtf_data)
    imtf_time = time.perf_counter() - start

    # Inverse BWT
    start = time.perf_counter()
    bwt_dec = bwt_decode(mtf_dec, idx)
    ibwt_time = time.perf_counter() - start

    # Verify
    match = data == bwt_dec
    mtf_ratio = len(mtf_data) / original_size * 100
    bwt_ratio = len(bwt_data) / original_size * 100

    return {
        'name': name,
        'original_size': original_size,
        'bwt_size': len(bwt_data),
        'mtf_size': len(mtf_data),
        'bwt_ratio': bwt_ratio,
        'mtf_ratio': mtf_ratio,
        'match': match,
        'bwt_time': bwt_time * 1000,
        'mtf_time': mtf_time * 1000,
        'imtf_time': imtf_time * 1000,
        'ibwt_time': ibwt_time * 1000,
    }


def main():
    print("Testing MTF on images from data_split/dev")
    print("=" * 80)
    print(f"{'Image':<20} {'Size':>10} {'BWT%':>7} {'MTF%':>7} {'Match':>6} {'BWT(ms)':>8} {'MTF(ms)':>8} {'iMTF(ms)':>8} {'iBWT(ms)':>8}")
    print("-" * 80)

    images = sorted(os.listdir(DEV_DIR))
    results = []

    for img in images:
        if img.endswith('.tiff') or img.endswith('.tif'):
            path = os.path.join(DEV_DIR, img)
            try:
                r = test_image(path)
                results.append(r)
                match_str = "✓" if r['match'] else "✗"
                print(f"{r['name']:<20} {r['original_size']:>10} {r['bwt_ratio']:>6.1f}% {r['mtf_ratio']:>6.1f}% {match_str:>6} {r['bwt_time']:>8.1f} {r['mtf_time']:>8.1f} {r['imtf_time']:>8.1f} {r['ibwt_time']:>8.1f}")
            except Exception as e:
                print(f"{img:<20} ERROR: {e}")

    print("-" * 80)

    # Summary
    if results:
        all_match = all(r['match'] for r in results)
        avg_bwt_ratio = sum(r['bwt_ratio'] for r in results) / len(results)
        avg_mtf_ratio = sum(r['mtf_ratio'] for r in results) / len(results)
        total_orig = sum(r['original_size'] for r in results)
        total_mtf = sum(r['mtf_size'] for r in results)

        print(f"\nSummary:")
        print(f"  All images round-trip correct: {'✓' if all_match else '✗'}")
        print(f"  Average BWT ratio: {avg_bwt_ratio:.1f}%")
        print(f"  Average MTF ratio: {avg_mtf_ratio:.1f}%")
        print(f"  Overall MTF ratio: {total_mtf/total_orig*100:.1f}%")
        print(f"  Images tested: {len(results)}")

    return 0 if all(r['match'] for r in results) else 1


if __name__ == '__main__':
    sys.exit(main())