#!/usr/bin/env python3
"""
Codec Pipeline - Phase 2 Implementation
4 lossless compression pipelines with encode/decode API.
"""

import numpy as np
import tifffile
import json
import struct
from pathlib import Path
from typing import Tuple, Dict, Any, List
from dataclasses import dataclass

from codec.color_transforms import RCT
from codec.predictors import Average, Identity, MED, GAP, CrossChannel
from codec.entropy_coders.huffman import Huffman
from codec.entropy_coders.golomb_rice import GolombRice
from codec.entropy_coders.aritmeticos import Aritmetico
from codec.entropy_coders.bwt import bwt_encode, bwt_decode
from codec.entropy_coders.mtf import mtf_encode, mtf_decode
from codec.entropy_coders.rle import rle_encode, rle_decode


# =============================================================================
# Pipeline Definitions
# =============================================================================

PIPELINES = {
    "pipeline1": {
        "name": "Pipeline 1: Average + Huffman + RCT",
        "description": "Baseline: Average predictor (melhor preditor fixo JPEG-LS, 5.25 bits/chan) + Huffman + RCT (remove redundância inter-canal, -0.255 bits/chan). Teoria: ~4.99 bits/chan.",
        "predictor": "Average",
        "entropy": "huffman",
        "color_transform": True,
    },
    "pipeline2": {
        "name": "Pipeline 2: CrossChannel + Golomb-Rice + RCT",
        "description": "Cross-channel predictor (R, B previstos a partir de G reconstruído; correlação G-B 0.911, R-G 0.778) + Golomb-Rice (quase ótimo para resíduos Laplacianos) + RCT. Teoria: ~5.06 bits/chan.",
        "predictor": "CrossChannel",
        "entropy": "golomb_rice_auto",
        "color_transform": True,
    },
    "pipeline3": {
        "name": "Pipeline 3: GAP + Arithmetic + RCT",
        "description": "CALIC-style: GAP predictor (context adaptivo) + arithmetic coding + RCT. Máxima compressão teórica.",
        "predictor": "GAP",
        "entropy": "arithmetic",
        "color_transform": True,
    },
    "pipeline4": {
        "name": "Pipeline 4: Average + BWT + MTF + RLE + RCT",
        "description": "Average predictor + BWT→MTF→RLE (transformação de sequência, estilo bzip2) + RCT. BWT agrupa símbolos similares nos resíduos, MTF cria índices pequenos, RLE comprime runs.",
        "predictor": "Average",
        "entropy": "bwt_mtf_rle",
        "color_transform": True,
    },
    "p1": {
        "name": "P1: Average + Aritmético",
        "description": "Preditor Average (JPEG lossless, modo 7) + codificação aritmética, sem transformação de cor.",
        "predictor": "Average",
        "entropy": "arithmetic",
        "color_transform": False,
    },
    "p2": {
        "name": "P2: MED + Golomb-Rice",
        "description": "Preditor MED (JPEG-LS / LOCO-I) + Golomb-Rice com k ótimo calculado automaticamente, sem transformação de cor.",
        "predictor": "MED",
        "entropy": "golomb_rice_auto",
        "color_transform": False,
    },
    "p3": {
        "name": "P3: RCT + MED + Aritmético",
        "description": "RCT (transformação de cor reversível) + preditor MED + codificação aritmética.",
        "predictor": "MED",
        "entropy": "arithmetic",
        "color_transform": True,
    },
    "p4": {
        "name": "P4: RCT + Average + BWT + MTF + Huffman",
        "description": "RCT + preditor Average + BWT→MTF (transformação de sequência) + Huffman sobre os índices MTF.",
        "predictor": "Average",
        "entropy": "mtf_huffman",
        "color_transform": True,
    },
}

PREDICTOR_CLASSES = {"Average": Average, "Identity": Identity, "MED": MED, "GAP": GAP,
                      "CrossChannel": CrossChannel}


# =============================================================================
# Header / Bitstream Format
# =============================================================================

MAGIC = b"CODEC1"
VERSION = 1

def write_header(f, pipeline_id: str, shape: Tuple[int, int, int], metadata: Dict[str, Any]):
    """Write file header with pipeline info and metadata."""
    f.write(MAGIC)
    f.write(struct.pack(">B", VERSION))
    f.write(struct.pack(">B", len(pipeline_id)))
    f.write(pipeline_id.encode("ascii"))
    # Shape: height, width, channels
    f.write(struct.pack(">III", *shape))
    # Metadata as JSON
    meta_bytes = json.dumps(metadata).encode("utf-8")
    f.write(struct.pack(">I", len(meta_bytes)))
    f.write(meta_bytes)


def read_header(f) -> Tuple[str, Tuple[int, int, int], Dict[str, Any]]:
    """Read file header, return (pipeline_id, shape, metadata)."""
    magic = f.read(6)
    if magic != MAGIC:
        raise ValueError("Invalid file format: not a CODEC file")
    version = struct.unpack(">B", f.read(1))[0]
    if version != VERSION:
        raise ValueError(f"Unsupported version: {version}")
    pid_len = struct.unpack(">B", f.read(1))[0]
    pipeline_id = f.read(pid_len).decode("ascii")
    shape = struct.unpack(">III", f.read(12))
    meta_len = struct.unpack(">I", f.read(4))[0]
    metadata = json.loads(f.read(meta_len).decode("utf-8"))
    return pipeline_id, shape, metadata


# =============================================================================
# Core Encode/Decode Functions
# =============================================================================

def _get_predictor(name: str, minimo: int = 0, maximo: int = 255):
    return PREDICTOR_CLASSES[name](minimo=minimo, maximo=maximo)


def _encode_residuals_huffman(residuals: np.ndarray) -> Tuple[bytes, Dict, int]:
    coder = Huffman()
    bits, tree, n = coder.encode(residuals.flatten())
    # Store the actual arvore tree structure for decoding
    arvore = _convert_to_python(coder.arvore)
    return bits, arvore, n


def _decode_residuals_huffman(bits: bytes, arvore: Dict, n: int, shape: Tuple[int, ...]) -> np.ndarray:
    coder = Huffman()
    coder.arvore = arvore
    decoded = coder.decode(bits, n)
    return np.array(decoded, dtype=np.int32).reshape(shape)


def _encode_residuals_golomb_rice(residuals: np.ndarray, k=None) -> Tuple[bytes, int, int]:
    coder = GolombRice(k=k)
    bits, k_used, n = coder.encode_residuo(residuals.flatten())
    return bits, k_used, n


def _decode_residuals_golomb_rice(bits: bytes, k: int, n: int, shape: Tuple[int, ...]) -> np.ndarray:
    coder = GolombRice(k=k)
    decoded = coder.decode_residuo(bits, n, k=k)
    return np.array(decoded, dtype=np.int32).reshape(shape)


def _encode_residuals_arithmetic(residuals: np.ndarray) -> Tuple[bytes, Dict, int]:
    coder = Aritmetico()
    bits, freq, n = coder.encode(residuals.flatten())
    return bits, freq, n


def _decode_residuals_arithmetic(bits: bytes, freq: Dict, n: int, shape: Tuple[int, ...]) -> np.ndarray:
    coder = Aritmetico()
    # JSON serializes int keys as strings, convert back
    freq_int = {int(k): v for k, v in freq.items()}
    decoded = coder.decode(bits, n, freq_int)
    return np.array(decoded, dtype=np.int32).reshape(shape)


def _zigzag_encode(arr: np.ndarray) -> np.ndarray:
    """Zig-zag encode int32 → uint32: small signed values become small unsigned."""
    arr_i = arr.astype(np.int32)
    # Shift aritmético em int32 para obter máscara de sinal (>> 31 = -1 para negativos)
    return ((arr_i << 1) ^ (arr_i >> 31)).astype(np.uint32)


def _zigzag_decode(arr_u: np.ndarray) -> np.ndarray:
    """Zig-zag decode uint32 → int32."""
    arr = arr_u.astype(np.int32)
    return (arr >> 1) ^ -(arr & 1)


def _encode_residuals_bwt_mtf_rle(residuals: np.ndarray) -> Tuple[bytes, Dict]:
    """Encode residuals with BWT → MTF → RLE stage."""
    zz = _zigzag_encode(residuals.astype(np.int32))
    data = zz.tobytes()
    bwt_data, primary_index = bwt_encode(data)
    mtf_data = mtf_encode(bwt_data)
    rle_data = rle_encode(mtf_data)
    return rle_data, {"primary_index": primary_index, "n": residuals.size, "shape": residuals.shape}


def _encode_residuals_mtf_huffman(residuals: np.ndarray) -> Tuple[bytes, Dict]:
    """Encode residuals with BWT → MTF → Huffman stage."""
    zz = _zigzag_encode(residuals.astype(np.int32))
    data = zz.tobytes()
    bwt_data, primary_index = bwt_encode(data)
    mtf_data = mtf_encode(bwt_data)
    symbols = np.frombuffer(mtf_data, dtype=np.uint8).astype(np.int32)
    bits, tree, n = _encode_residuals_huffman(symbols)
    return bits, {"type": "mtf_huffman", "tree": tree, "n": n, "primary_index": primary_index}


def _decode_residuals_mtf_huffman(bits: bytes, meta: Dict, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode residuals from BWT → MTF → Huffman stage."""
    coder = Huffman()
    coder.arvore = meta["tree"]
    symbols = coder.decode(bits, meta["n"])
    mtf_data = bytes(np.asarray(symbols, dtype=np.uint8))
    bwt_data = mtf_decode(mtf_data)
    data = bwt_decode(bwt_data, meta["primary_index"])
    zz = np.frombuffer(data, dtype=np.uint32)
    residuals = _zigzag_decode(zz).astype(np.int32)
    return residuals.reshape(shape)


def _decode_residuals_bwt_mtf_rle(bits: bytes, meta: Dict, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode residuals from BWT → MTF → RLE stage."""
    mtf_data = rle_decode(bits)
    bwt_data = mtf_decode(mtf_data)
    data = bwt_decode(bwt_data, meta["primary_index"])
    zz = np.frombuffer(data, dtype=np.uint32)
    residuals = _zigzag_decode(zz).astype(np.int32)
    return residuals.reshape(shape)


def _encode_residuals(residuals: np.ndarray, entropy: str) -> Tuple[bytes, Dict]:
    """Encode residuals with specified entropy coder. Returns (bits, metadata)."""
    if entropy == "huffman":
        bits, tree, n = _encode_residuals_huffman(residuals)
        return bits, {"type": "huffman", "tree": tree, "n": n}
    elif entropy == "golomb_rice_auto":
        bits, k_used, n = _encode_residuals_golomb_rice(residuals, k=None)
        return bits, {"type": "golomb_rice", "k": k_used, "n": n}
    elif entropy == "arithmetic":
        bits, freq, n = _encode_residuals_arithmetic(residuals)
        return bits, {"type": "arithmetic", "freq": freq, "n": n}
    elif entropy == "bwt_mtf_rle":
        bits, meta = _encode_residuals_bwt_mtf_rle(residuals)
        return bits, {"type": "bwt_mtf_rle", **meta}
    elif entropy == "mtf_huffman":
        bits, meta = _encode_residuals_mtf_huffman(residuals)
        return bits, meta
    else:
        raise ValueError(f"Unknown entropy coder: {entropy}")


def _decode_residuals(bits: bytes, meta: Dict, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode residuals using metadata from encode."""
    ctype = meta["type"]
    if ctype == "huffman":
        return _decode_residuals_huffman(bits, meta["tree"], meta["n"], shape)
    elif ctype == "golomb_rice":
        return _decode_residuals_golomb_rice(bits, meta["k"], meta["n"], shape)
    elif ctype == "arithmetic":
        return _decode_residuals_arithmetic(bits, meta["freq"], meta["n"], shape)
    elif ctype == "bwt_mtf_rle":
        return _decode_residuals_bwt_mtf_rle(bits, meta, shape)
    elif ctype == "mtf_huffman":
        return _decode_residuals_mtf_huffman(bits, meta, shape)
    else:
        raise ValueError(f"Unknown entropy type in metadata: {ctype}")


def _convert_to_python(obj):
    """Recursively convert numpy types to Python native types for JSON."""
    if isinstance(obj, dict):
        return {str(k): _convert_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_to_python(v) for v in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def _encode_image(img: np.ndarray, pipeline_id: str, predictor: str = None,
                  entropy: str = None, color_transform: bool = None) -> Tuple[bytes, Dict]:
    """Encode image using specified pipeline. Returns (compressed_bytes, metadata).

    predictor / entropy / color_transform optionally override the pipeline's
    defaults (used by ablation studies; bitstream format is identical).
    """
    pipeline = PIPELINES[pipeline_id]
    pred_name = predictor or pipeline["predictor"]
    entropy = entropy or pipeline["entropy"]
    use_rct = pipeline["color_transform"] if color_transform is None else color_transform

    h, w, c = img.shape

    metadata = {
        "pipeline": pipeline_id,
        "predictor": pred_name,
        "entropy": entropy,
        "color_transform": use_rct,
        "channels": c,
    }

    # Color transform or per-channel
    if use_rct:
        rct = RCT()
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        y, cb, cr = rct.forward(r, g, b)
        channels_data = {"y": y, "cb": cb, "cr": cr}
        pred_min = {"y": 0, "cb": -255, "cr": -255}
        pred_max = {"y": 255, "cb": 255, "cr": 255}
    else:
        # Per-channel RGB (no color transform)
        channels_data = {f"ch{i}": img[..., i] for i in range(c)}
        pred_min = {f"ch{i}": 0 for i in range(c)}
        pred_max = {f"ch{i}": 255 for i in range(c)}

    # Predict + entropy encode each channel
    all_residuals = []
    channel_shapes = {}
    anterior = None  # canal já reconstruído, usado como "outro canal" na predição

    for ch_name, ch_data in channels_data.items():
        # Primeiro canal sem "outro": CrossChannel cai em "meio" (predição fraca);
        # usa Average em vez disso para ter um preditor espacial real no 1.º canal.
        if pred_name == "CrossChannel" and anterior is None:
            pred = Average(minimo=pred_min[ch_name], maximo=pred_max[ch_name])
            outro = None
        else:
            pred = _get_predictor(pred_name, pred_min[ch_name], pred_max[ch_name])
            outro = anterior if getattr(pred, "usa_outro", False) and anterior is not None else None
        residuals = pred.codificar(ch_data, outro=outro)
        channel_shapes[ch_name] = residuals.shape
        all_residuals.append(residuals.flatten())
        anterior = pred.descodificar(residuals, outro=outro)  # igual ao que o descodificador terá

    # Concatenate all residuals for single entropy coding pass
    combined = np.concatenate(all_residuals)
    bits, entropy_meta = _encode_residuals(combined, entropy)

    metadata["channel_shapes"] = {k: list(v) for k, v in channel_shapes.items()}
    metadata["entropy_meta"] = _convert_to_python(entropy_meta)
    metadata["original_shape"] = [int(h), int(w), int(c)]

    return bits, metadata


def _decode_image(bits: bytes, metadata: Dict) -> np.ndarray:
    """Decode image from compressed bits and metadata."""
    pipeline_id = metadata["pipeline"]
    pipeline = PIPELINES[pipeline_id]
    # Ablation variants store their own component choices in the metadata;
    # fall back to the pipeline definition for backwards compatibility.
    pred_name = metadata.get("predictor") or pipeline["predictor"]
    use_rct = metadata.get("color_transform", pipeline["color_transform"])
    channels = metadata.get("channels", 3)

    # Decode all residuals
    entropy_meta = metadata["entropy_meta"]
    combined_shape = sum(np.prod(s) for s in metadata["channel_shapes"].values())
    combined = _decode_residuals(bits, entropy_meta, (combined_shape,))

    # Split back into channels
    channel_data = {}
    offset = 0
    for ch_name, shape in metadata["channel_shapes"].items():
        size = np.prod(shape)
        channel_data[ch_name] = combined[offset:offset+size].reshape(shape)
        offset += size

    # Inverse predictor
    if use_rct:
        pred_min = {"y": 0, "cb": -255, "cr": -255}
        pred_max = {"y": 255, "cb": 255, "cr": 255}
    else:
        # Per-channel RGB
        pred_min = {f"ch{i}": 0 for i in range(channels)}
        pred_max = {f"ch{i}": 255 for i in range(channels)}

    decoded_channels = {}
    anterior = None  # mesmo canal reconstruído usado pelo codificador
    for ch_name, residuals in channel_data.items():
        # Mesma regra do codificador: 1.º canal sem "outro" usa Average.
        if pred_name == "CrossChannel" and anterior is None:
            pred = Average(minimo=pred_min.get(ch_name, 0), maximo=pred_max.get(ch_name, 255))
            decoded_channels[ch_name] = pred.descodificar(residuals)
        else:
            pred = _get_predictor(pred_name, pred_min.get(ch_name, 0), pred_max.get(ch_name, 255))
            if getattr(pred, "usa_outro", False) and anterior is not None:
                decoded_channels[ch_name] = pred.descodificar(residuals, outro=anterior)
            else:
                decoded_channels[ch_name] = pred.descodificar(residuals)
        anterior = decoded_channels[ch_name]

    # Inverse color transform or reconstruct RGB
    if use_rct:
        rct = RCT()
        y, cb, cr = decoded_channels["y"], decoded_channels["cb"], decoded_channels["cr"]
        r, g, b = rct.inverse(y, cb, cr)
        img = np.stack([r, g, b], axis=-1)
    else:
        # Reconstruct RGB from per-channel
        img = np.stack([decoded_channels[f"ch{i}"] for i in range(channels)], axis=-1)

    # Restore original shape
    orig_shape = metadata.get("original_shape", [img.shape[0], img.shape[1], 3])
    if img.shape != tuple(orig_shape):
        img = img[:orig_shape[0], :orig_shape[1], :orig_shape[2]]

    return img.astype(np.uint8)


# =============================================================================
# Public API
# =============================================================================

def encode(input_path: str, output_path: str, pipeline_id: str = "pipeline2"):
    """
    Encode (compress) an image file.

    Args:
        input_path: Path to input TIFF image
        output_path: Path to output compressed file
        pipeline_id: One of 'pipeline1', 'pipeline2', 'pipeline3', 'pipeline4',
                      'p1', 'p2', 'p3', 'p4'
    """
    if pipeline_id not in PIPELINES:
        raise ValueError(f"Unknown pipeline: {pipeline_id}. Available: {list(PIPELINES.keys())}")

    img = tifffile.imread(input_path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[-1] == 4:
        img = img[..., :3]

    bits, metadata = _encode_image(img, pipeline_id)

    with open(output_path, "wb") as f:
        write_header(f, pipeline_id, img.shape, metadata)
        f.write(bits)

    print(f"Encoded {input_path} -> {output_path} using {PIPELINES[pipeline_id]['name']}")
    print(f"  Original: {img.nbytes} bytes, Compressed: {len(bits)} bytes, Ratio: {img.nbytes/len(bits):.2f}x")


def encode_p3(input_path: str, output_path: str):
    """
    Encode (compress) an image file using pipeline p3 (RCT + MED + Aritmético).

    Args:
        input_path: Path to input TIFF image
        output_path: Path to output compressed file
    """
    encode(input_path, output_path, "p3")


def decode(input_path: str, output_path: str):
    """
    Decode (decompress) a CODEC file.

    Args:
        input_path: Path to input compressed file
        output_path: Path to output TIFF image
    """
    with open(input_path, "rb") as f:
        pipeline_id, shape, metadata = read_header(f)
        bits = f.read()

    img = _decode_image(bits, metadata)
    tifffile.imwrite(output_path, img)
    print(f"Decoded {input_path} -> {output_path} using {PIPELINES[pipeline_id]['name']}")


def decode_p3(input_path: str, output_path: str):
    """
    Decode (decompress) a CODEC file using pipeline p3 (RCT + MED + Aritmético).

    Args:
        input_path: Path to input compressed file
        output_path: Path to output TIFF image
    """
    decode(input_path, output_path)


def list_pipelines():
    """Print available pipelines."""
    print("Available pipelines:")
    for pid, info in PIPELINES.items():
        print(f"  {pid}: {info['name']}")
        print(f"    {info['description']}")


# =============================================================================
# CLI Entry Points
# =============================================================================

def _get_cli_args():
    """Extract CLI args handling both direct script and module execution."""
    import sys
    # When run as `python -m codec.pipeline encode ...`, sys.argv = ['-m', 'codec.pipeline', 'encode', ...]
    # When run as `python codec/pipeline.py encode ...`, sys.argv = ['codec/pipeline.py', 'encode', ...]
    if sys.argv[0] == '-m' or sys.argv[0].endswith('__main__.py'):
        return sys.argv[2:]  # Skip -m and module name
    elif sys.argv[0].endswith('pipeline.py'):
        return sys.argv[1:]  # Skip script name
    else:
        return sys.argv[1:]  # Default


def encode_cli():
    """CLI entry point: encode input output [pipeline]"""
    args = _get_cli_args()
    if len(args) < 3 or args[0] != 'encode':
        print("Usage: encode <input> <output> [pipeline]")
        print("Pipelines:", ", ".join(PIPELINES.keys()))
        sys.exit(1)
    input_file = args[1]
    output_file = args[2]
    pipeline = args[3] if len(args) > 3 else "pipeline2"
    encode(input_file, output_file, pipeline)


def decode_cli():
    """CLI entry point: decode input output"""
    args = _get_cli_args()
    if len(args) < 3 or args[0] != 'decode':
        print("Usage: decode <input> <output>")
        sys.exit(1)
    input_file = args[1]
    output_file = args[2]
    decode(input_file, output_file)


if __name__ == "__main__":
    import sys
    args = _get_cli_args()
    if len(args) < 1:
        print("Usage: python -m codec.pipeline <encode|decode|list> ...")
        sys.exit(1)
    cmd = args[0]
    if cmd == "encode":
        encode_cli()
    elif cmd == "decode":
        decode_cli()
    elif cmd == "list":
        list_pipelines()
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)