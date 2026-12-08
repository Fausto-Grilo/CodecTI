#!/usr/bin/env python3
"""
Test RLE transform on images from data_split/dev

Pipeline: Image -> BWT -> MTF -> RLE -> inverse RLE -> inverse MTF -> inverse BWT -> verify
"""

import sys
import os
import time

sys.path.insert(0, '/mnt/c/Users/faust/Desktop/Escola/2º ano/1º Semestre/TI/Codec')

from codec.entropy_coders import bwt_encode, bwt_decode, mtf_encode, mtf_decode, rle_encode, rle_decode

DEV_DIR = '/mnt/c/Users/faust/Desktop/Escola/2º ano/1º Semestre/TI/Codec/data_split/dev'


def test_image(image_path: str) -> dict:
    """Test BWT+MTF+RLE pipeline on a single image."""
    with open(image_path, 'rb') as f:
        data = f.read()

    name = os.path.basename(image_path)
    original_size = len(data)

    # BWT
    start = time.perf_counter()
    bwt_data, idx = bwt_encode(data)
    bwt_time = time.perf_counter() - start

    # MTF
    start = time.perf_counter()
    mtf_data = mtf_encode(bwt_data)
    mtf_time = time.perf_counter() - start

    # RLE
    start = time.perf_counter()
    rle_data = rle_encode(mtf_data)
    rle_time = time.perf_counter() - start

    # Inverse RLE
    start = time.perf_counter()
    rle_dec = rle_decode(rle_data)
    irle_time = time.perf_counter() - start

    # Inverse MTF
    start = time.perf_counter()
    mtf_dec = mtf_decode(rle_dec)
    imtf_time = time.perf_counter() - start

    # Inverse BWT
    start = time.perf_counter()
    bwt_dec = bwt_decode(mtf_dec, idx)
    ibwt_time = time.perf_counter() - start

    # Verify
    match = data == bwt_dec
    bwt_ratio = len(bwt_data) / original_size * 100
    mtf_ratio = len(mtf_data) / original_size * 100
    rle_ratio = len(rle_data) / original_size * 100

    return {
        'name': name,
        'original_size': original_size,
        'bwt_size': len(bwt_data),
        'mtf_size': len(mtf_data),
        'rle_size': len(rle_data),
        'bwt_ratio': bwt_ratio,
        'mtf_ratio': mtf_ratio,
        'rle_ratio': rle_ratio,
        'match': match,
        'bwt_time': bwt_time * 1000,
        'mtf_time': mtf_time * 1000,
        'rle_time': rle_time * 1000,
        'irle_time': irle_time * 1000,
        'imtf_time': imtf_time * 1000,
        'ibwt_time': ibwt_time * 1000,
    }


def main():
    print("Testing RLE on images from data_split/dev")
    print("=" * 90)
    print(f"{'Image':<20} {'Size':>10} {'BWT%':>7} {'MTF%':>7} {'RLE%':>7} {'Match':>6} {'BWT(ms)':>8} {'MTF(ms)':>8} {'RLE(ms)':>8} {'iRLE(ms)':>8} {'iMTF(ms)':>8} {'iBWT(ms)':>8}")
    print("-" * 90)

    images = sorted([f for f in os.listdir(DEV_DIR) if f.endswith('.tiff') or f.endswith('.tif')])
    results = []

    for img in images:
        path = os.path.join(DEV_DIR, img)
        try:
            r = test_image(path)
            results.append(r)
            match_str = "✓" if r['match'] else "✗"
            print(f"{r['name']:<20} {r['original_size']:>10} {r['bwt_ratio']:>6.1f}% {r['mtf_ratio']:>6.1f}% {r['rle_ratio']:>6.1f}% {match_str:>6} {r['bwt_time']:>8.1f} {r['mtf_time']:>8.1f} {r['rle_time']:>8.1f} {r['irle_time']:>8.1f} {r['imtf_time']:>8.1f} {r['ibwt_time']:>8.1f}")
        except Exception as e:
            print(f"{img:<20} ERROR: {e}")

    print("-" * 90)

    # Summary
    if results:
        all_match = all(r['match'] for r in results)
        avg_bwt_ratio = sum(r['bwt_ratio'] for r in results) / len(results)
        avg_mtf_ratio = sum(r['mtf_ratio'] for r in results) / len(results)
        avg_rle_ratio = sum(r['rle_ratio'] for r in results) / len(results)
        total_orig = sum(r['original_size'] for r in results)
        total_rle = sum(r['rle_size'] for r in results)

        print(f"\nSummary:")
        print(f"  All images round-trip correct: {'✓' if all_match else '✗'}")
        print(f"  Average BWT ratio: {avg_bwt_ratio:.1f}%")
        print(f"  Average MTF ratio: {avg_mtf_ratio:.1f}%")
        print(f"  Average RLE ratio: {avg_rle_ratio:.1f}%")
        print(f"  Overall RLE ratio: {total_rle/total_orig*100:.1f}%")
        print(f"  Images tested: {len(results)}")

        # Time breakdown
        avg_bwt = sum(r['bwt_time'] for r in results) / len(results)
        avg_mtf = sum(r['mtf_time'] for r in results) / len(results)
        avg_rle = sum(r['rle_time'] for r in results) / len(results)
        avg_irle = sum(r['irle_time'] for r in results) / len(results)
        avg_imtf = sum(r['imtf_time'] for r in results) / len(results)
        avg_ibwt = sum(r['ibwt_time'] for r in results) / len(results)
        print(f"\nAverage times:")
        print(f"  BWT:  {avg_bwt:.1f}ms encode / {avg_ibwt:.1f}ms decode")
        print(f"  MTF:  {avg_mtf:.1f}ms encode / {avg_imtf:.1f}ms decode")
        print(f"  RLE:  {avg_rle:.1f}ms encode / {avg_irle:.1f}ms decode")

    return 0 if all(r['match'] for r in results) else 1


if __name__ == '__main__':
    sys.exit(main())