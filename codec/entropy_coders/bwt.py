"""
Burrows-Wheeler Transform (BWT) - Optimized Implementation

Uses pydivsufsort (libdivsufsort C library) for O(n) suffix array construction.
Falls back to pure Python LF-mapping decoder for compatibility.

Performance: ~30ms encode / 40ms decode for 1MB (vs hours for pure Python).
"""

from typing import Tuple, Optional
import sys

try:
    import pydivsufsort
    HAS_DIVSUFSORT = True
except ImportError:
    HAS_DIVSUFSORT = False

# Block size for large inputs (balance memory vs speed)
DEFAULT_BLOCK_SIZE = 1024 * 1024  # 1 MB


def _encode_divsufsort(data: bytes) -> Tuple[bytes, int]:
    """Encode using pydivsufsort (returns standard primary_index)."""
    if not data:
        return b"", 0
    # pydivsufsort.bw_transform returns (idx, bwt_array)
    # idx is 1-based position of $ in full BWT column (with $)
    # Standard primary_index (without $) = idx - 1
    idx, bwt_arr = pydivsufsort.bw_transform(data)
    bwt_bytes = bytes(bwt_arr)
    primary_index = idx - 1
    return bwt_bytes, primary_index


def _decode_divsufsort(bwt_bytes: bytes, primary_index: int) -> bytes:
    """Decode using pydivsufsort."""
    if not bwt_bytes:
        return b""
    # Workaround for pydivsufsort bug with single-byte input
    if len(bwt_bytes) == 1:
        return bwt_bytes
    # pydivsufsort.inverse_bw_transform expects idx (1-based with $)
    idx = primary_index + 1
    decoded_arr = pydivsufsort.inverse_bw_transform(idx, bwt_bytes)
    return bytes(decoded_arr)


def _encode_fallback(data: bytes) -> Tuple[bytes, int]:
    """Fallback O(n^2) encoder for when pydivsufsort not available."""
    if not data:
        return b"", 0
    n = len(data)
    rotations = [data[i:] + data[:i] for i in range(n)]
    rotations.sort()
    bwt_bytes = bytes(rot[-1] for rot in rotations)
    primary_index = rotations.index(data)
    return bwt_bytes, primary_index


def _decode_fallback(bwt_bytes: bytes, primary_index: int) -> bytes:
    """Fallback O(n) LF-mapping decoder."""
    if not bwt_bytes:
        return b""

    n = len(bwt_bytes)

    # Count occurrences of each byte value (0-255)
    counts = [0] * 256
    for b in bwt_bytes:
        counts[b] += 1

    # Build first column: sorted version of BWT bytes
    first_col = []
    for byte_val in range(256):
        first_col.extend([byte_val] * counts[byte_val])

    # Build LF-mapping: last_col[i] -> first_col[LF[i]]
    occ = [0] * 256
    lf = [0] * n

    for i, b in enumerate(bwt_bytes):
        occ[b] += 1
        rank = occ[b] - 1           # 0-based occurrence index
        offset = sum(counts[:b])    # bytes smaller than b
        lf[i] = offset + rank

    # Reconstruct by walking LF-mapping backwards from primary_index
    result = bytearray(n)
    idx = primary_index
    for i in range(n - 1, -1, -1):
        result[i] = bwt_bytes[idx]
        idx = lf[idx]

    return bytes(result)


def bwt_encode(data: bytes, block_size: Optional[int] = 0) -> Tuple[bytes, int]:
    """
    Encode using Burrows-Wheeler Transform (optimized with pydivsufsort).

    Args:
        data: Input bytes
        block_size: Process in blocks of this size (0 = no blocking, default)

    Returns:
        Tuple of (transformed_bytes, primary_index)
        For blocked encoding, primary_index is for the first block only;
        subsequent blocks are encoded independently.
    """
    if not data:
        return b"", 0

    if block_size is None:
        block_size = 0
    if block_size == 0:
        block_size = len(data)

    if block_size > 0 and len(data) > block_size:
        # Block-based encoding for large inputs
        blocks = []
        indices = []
        for i in range(0, len(data), block_size):
            block = data[i:i + block_size]
            if HAS_DIVSUFSORT:
                bwt_block, idx = _encode_divsufsort(block)
            else:
                bwt_block, idx = _encode_fallback(block)
            blocks.append(bwt_block)
            indices.append(idx)
        # Concatenate blocks, store primary indices (only first used for full decode)
        return b"".join(blocks), indices[0]

    # Single block
    if HAS_DIVSUFSORT:
        return _encode_divsufsort(data)
    else:
        return _encode_fallback(data)


def bwt_decode(bwt_bytes: bytes, primary_index: int) -> bytes:
    """
    Decode Burrows-Wheeler Transform using LF-mapping (O(n) time, O(n) space).

    Uses pydivsufsort if available, otherwise pure Python fallback.
    """
    if not bwt_bytes:
        return b""

    if HAS_DIVSUFSORT:
        return _decode_divsufsort(bwt_bytes, primary_index)
    else:
        return _decode_fallback(bwt_bytes, primary_index)


def bwt_decode_blocked(bwt_bytes: bytes, primary_indices: list, block_size: int) -> bytes:
    """Decode blocked BWT output."""
    if not bwt_bytes:
        return b""

    blocks = []
    for i, idx in enumerate(primary_indices):
        start = i * block_size
        end = min(start + block_size, len(bwt_bytes))
        block = bwt_bytes[start:end]
        blocks.append(bwt_decode(block, idx))
    return b"".join(blocks)


# Compatibility aliases
bwt_decode_fast = bwt_decode


# Simple test
if __name__ == "__main__":
    test_data = b"BANANA"
    encoded, idx = bwt_encode(test_data)
    decoded = bwt_decode(encoded, idx)

    print(f"Original:  {test_data}")
    print(f"BWT:       {encoded} (index={idx})")
    print(f"Decoded:   {decoded}")
    print(f"Match:     {test_data == decoded}")

    # Verify fast decoder gives same result
    decoded_fast = bwt_decode_fast(encoded, idx)
    print(f"Fast match: {test_data == decoded_fast}")

    # Test with larger data
    import os, time
    for size in [1024, 10240, 102400, 1024*1024]:
        data = os.urandom(size)
        start = time.perf_counter()
        enc, idx = bwt_encode(data)
        enc_time = time.perf_counter() - start
        start = time.perf_counter()
        dec = bwt_decode(enc, idx)
        dec_time = time.perf_counter() - start
        match = data == dec
        print(f"{size//1024}KB: enc={enc_time*1000:.1f}ms, dec={dec_time*1000:.1f}ms, match={match}")