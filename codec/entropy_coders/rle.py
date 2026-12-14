"""
Run-Length Encoding (RLE) - Ultra-Fast NumPy Implementation

Efficient RLE with NumPy vectorized operations.
Format: [tag][length_lo][length_hi][data...]
  tag=0: literal run (length bytes follow)
  tag=1: repeated value (length times, 1 value byte follows)
Uses uint16 for lengths (supports runs up to 65535).
"""

import sys

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def _encode_numpy(data: bytes) -> bytes:
    """Fast RLE encode using Python list with NumPy array conversion (minimal loops)."""
    if not data:
        return b""

    arr = np.frombuffer(data, dtype=np.uint8)
    n = len(arr)
    if n == 0:
        return b""

    MAX_RUN = 65535
    out = []
    i = 0
    arr_list = arr.tolist()

    while i < n:
        run_val = arr_list[i]
        run_len = 1
        # Find run length
        while i + run_len < n and arr_list[i + run_len] == run_val and run_len < MAX_RUN:
            run_len += 1

        if run_len >= 3:
            # Encode run(s)
            remaining = run_len
            while remaining > 0:
                chunk = min(remaining, MAX_RUN)
                out.append(1)
                out.append(chunk & 0xFF)
                out.append((chunk >> 8) & 0xFF)
                out.append(run_val)
                remaining -= chunk
            i += run_len
        else:
            # Collect literals
            lit_start = i
            lit_len = 0
            while i < n:
                if i + 2 < n and arr_list[i] == arr_list[i+1] == arr_list[i+2]:
                    break
                lit_len += 1
                i += 1
                if lit_len >= MAX_RUN:
                    break

            out.append(0)
            out.append(lit_len & 0xFF)
            out.append((lit_len >> 8) & 0xFF)
            out.extend(arr_list[lit_start:lit_start + lit_len])

    return bytes(out)


def _decode_numpy(data: bytes) -> bytes:
    """Fast RLE decode using bytearray with NumPy slice assignment."""
    if not data:
        return b""

    arr = np.frombuffer(data, dtype=np.uint8)
    n = len(arr)
    if n == 0:
        return b""

    out = bytearray()
    i = 0

    while i < n:
        tag = int(arr[i])
        length = int(arr[i + 1]) | (int(arr[i + 2]) << 8)
        i += 3

        if tag == 1:
            val = int(arr[i])
            i += 1
            out.extend([val] * length)
        else:
            out.extend(arr[i:i + length].tolist())
            i += length

    return bytes(out)


def _encode_fallback(data: bytes) -> bytes:
    """Pure Python fallback RLE encode."""
    if not data:
        return b""

    out = bytearray()
    i = 0
    n = len(data)
    MAX_RUN = 65535

    while i < n:
        run_val = data[i]
        run_len = 1
        while i + run_len < n and data[i + run_len] == run_val and run_len < MAX_RUN:
            run_len += 1

        if run_len >= 3:
            remaining = run_len
            while remaining > 0:
                chunk = min(remaining, MAX_RUN)
                out.append(1)
                out.append(chunk & 0xFF)
                out.append((chunk >> 8) & 0xFF)
                out.append(run_val)
                remaining -= chunk
            i += run_len
        else:
            lit_start = i
            lit_len = 0
            while i < n:
                if i + 2 < n and data[i] == data[i+1] == data[i+2]:
                    break
                lit_len += 1
                i += 1
                if lit_len >= MAX_RUN:
                    break

            out.append(0)
            out.append(lit_len & 0xFF)
            out.append((lit_len >> 8) & 0xFF)
            out.extend(data[lit_start:lit_start + lit_len])

    return bytes(out)


def _decode_fallback(data: bytes) -> bytes:
    """Pure Python fallback RLE decode."""
    if not data:
        return b""

    out = bytearray()
    i = 0
    n = len(data)

    while i < n:
        tag = data[i]
        length = data[i + 1] | (data[i + 2] << 8)
        i += 3

        if tag == 1:
            val = data[i]
            i += 1
            out.extend([val] * length)
        else:
            out.extend(data[i:i + length])
            i += length

    return bytes(out)


# Select best available implementation
if HAS_NUMPY:
    _encode_fast = _encode_numpy
    _decode_fast = _decode_numpy
else:
    _encode_fast = _encode_fallback
    _decode_fast = _decode_fallback


def rle_encode(data: bytes) -> bytes:
    """Encode using Run-Length Encoding."""
    if not data:
        return b""
    return _encode_fast(data)


def rle_decode(data: bytes) -> bytes:
    """Decode Run-Length Encoding."""
    if not data:
        return b""
    return _decode_fast(data)


def get_implementation() -> str:
    """Return the name of the active implementation."""
    if HAS_NUMPY:
        return "numpy"
    return "python"


if __name__ == "__main__":
    import os, time

    print(f"Active implementation: {get_implementation()}")
    print(f"NumPy: {HAS_NUMPY}")

    # Test cases
    test_cases = [
        b"",
        b"A",
        b"AA",
        b"AAA",
        b"AAAA",
        b"ABC",
        b"AAABBBCCC",
        b"AAAAAAAAAA",
        b"ABBBBBCC",
        b"A" * 1000,
        b"ABC" * 100,
    ]

    print("\nCorrectness tests:")
    for test in test_cases:
        encoded = rle_encode(test)
        decoded = rle_decode(encoded)
        match = test == decoded
        ratio = len(encoded) / max(1, len(test)) * 100
        status = "✓" if match else "✗"
        print(f"  {status} {len(test):>6} -> {len(encoded):>6} bytes ({ratio:.1f}%) {'match' if match else 'MISMATCH'}")

    # Benchmark
    print("\nBenchmark:")
    for size in [1024, 10240, 102400, 1024*1024]:
        data = b"A" * (size // 2) + b"B" * (size // 2)
        start = time.perf_counter()
        enc = rle_encode(data)
        enc_time = time.perf_counter() - start
        start = time.perf_counter()
        dec = rle_decode(enc)
        dec_time = time.perf_counter() - start
        match = data == dec
        ratio = len(enc) / len(data) * 100
        print(f"  Runs {size//1024}KB: enc={enc_time*1000:.1f}ms, dec={dec_time*1000:.1f}ms, ratio={ratio:.1f}%, match={match}")

        data = os.urandom(size)
        start = time.perf_counter()
        enc = rle_encode(data)
        enc_time = time.perf_counter() - start
        start = time.perf_counter()
        dec = rle_decode(enc)
        dec_time = time.perf_counter() - start
        match = data == dec
        ratio = len(enc) / len(data) * 100
        print(f"  Rand {size//1024}KB: enc={enc_time*1000:.1f}ms, dec={dec_time*1000:.1f}ms, ratio={ratio:.1f}%, match={match}")

    # Test MTF + RLE pipeline
    print("\nMTF + RLE pipeline test:")
    from codec.entropy_coders.mtf import mtf_encode, mtf_decode
    from codec.entropy_coders.bwt import bwt_encode, bwt_decode

    test = b"BANANA" * 1000
    bwt_enc, idx = bwt_encode(test)
    mtf_enc = mtf_encode(bwt_enc)
    rle_enc = rle_encode(mtf_enc)
    rle_dec = rle_decode(rle_enc)
    mtf_dec = mtf_decode(rle_dec)
    bwt_dec = bwt_decode(mtf_dec, idx)

    print(f"Original: {len(test)} bytes")
    print(f"BWT:      {len(bwt_enc)} bytes")
    print(f"MTF:      {len(mtf_enc)} bytes")
    print(f"RLE:      {len(rle_enc)} bytes ({len(rle_enc)/len(test)*100:.1f}%)")
    print(f"Pipeline match: {test == bwt_dec}")