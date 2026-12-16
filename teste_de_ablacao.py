#!/usr/bin/env python3
"""
Estudo de ablação da pipeline p3 (RCT + MED + Aritmético) — método de 4 passos:

1. Medição de referência (baseline): sistema completo com todos os componentes ativados.
2. Remoção (ablação): retira-se uma única funcionalidade de cada vez.
3. Reavaliação: testa-se o sistema modificado exatamente nas mesmas condições.
4. Comparação: mede-se a variação de desempenho para perceber a importância do elemento removido.

Configurações testadas (medidas repetidas nas mesmas imagens):
  BASELINE        : RCT + MED + Aritmético      (p3 completo)
  -RCT            : RGB      + MED + Aritmético  (sem transformação de cor)
  -MED            : RCT      + Identidade + Aritmético (sem predição espacial)
  -ARITMETICO     : RCT + MED + bytes crus       (sem codificação entrópica)

Tamanho total = header (MAGIC + versão + ID + shape + metadados JSON) + dados.
Para "-ARITMETICO" os dados são os resíduos em zig-zag + tobytes (sem Huffman/aritmético).

Mostra output no terminal e guarda tudo em test_results/ablacao_p3_resultados.json.
"""
import io
import json
import struct
import time
from pathlib import Path

import numpy as np
import tifffile
from scipy import stats

from codec.pipeline import write_header, _zigzag_encode, _zigzag_decode
from codec.color_transforms import RCT
from codec.predictors import Identity, MED
from codec.entropy_coders.aritmeticos import Aritmetico

DATA_DIR = Path("data_split/dev")
OUT = Path("test_results")
OUT.mkdir(exist_ok=True)


def load_image(path):
    img = tifffile.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[-1] == 4:
        img = img[..., :3]
    return img.astype(np.uint8)


def run_config(img, config):
    h, w, c = img.shape
    use_rct = config["use_rct"]
    pred_name = config["pred_name"]
    use_arith = config["use_arithmetic"]

    if use_rct:
        rct = RCT()
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        y, cb, cr = rct.forward(r, g, b)
        channels_data = {"y": y, "cb": cb, "cr": cr}
        pred_min = {"y": 0, "cb": -255, "cr": -255}
        pred_max = {"y": 255, "cb": 255, "cr": 255}
        ch_names = ["y", "cb", "cr"]
    else:
        channels_data = {f"ch{i}": img[..., i] for i in range(c)}
        pred_min = {f"ch{i}": 0 for i in range(c)}
        pred_max = {f"ch{i}": 255 for i in range(c)}
        ch_names = [f"ch{i}" for i in range(c)]

    all_residuals = []
    channel_shapes = {}
    anterior = None

    for ch_name in ch_names:
        ch_data = channels_data[ch_name]
        if pred_name == "Identity":
            pred = Identity(minimo=pred_min[ch_name], maximo=pred_max[ch_name])
        else:
            pred = MED(minimo=pred_min[ch_name], maximo=pred_max[ch_name])

        outro = anterior if getattr(pred, "usa_outro", False) and anterior is not None else None
        residuals = pred.codificar(ch_data, outro=outro)
        channel_shapes[ch_name] = residuals.shape
        all_residuals.append(residuals.flatten())
        anterior = pred.descodificar(residuals, outro=outro)

    combined = np.concatenate(all_residuals)

    if use_arith:
        coder = Aritmetico()
        bits, freq, n = coder.encode(combined)
        entropy_meta = {"type": "arithmetic", "freq": {int(k): v for k, v in freq.items()}, "n": n}
        data_bytes = len(bits)
        data_payload = bits
    else:
        zz = _zigzag_encode(combined.astype(np.int32))
        data_payload = zz.tobytes()
        data_bytes = len(data_payload)
        entropy_meta = {"type": "none", "n": int(combined.size)}

    metadata = {
        "pipeline": "p3_ablation",
        "predictor": pred_name,
        "entropy": "arithmetic" if use_arith else "none",
        "color_transform": use_rct,
        "channels": c,
        "channel_shapes": {k: list(v) for k, v in channel_shapes.items()},
        "entropy_meta": entropy_meta,
        "original_shape": [int(h), int(w), int(c)],
    }
    buf = io.BytesIO()
    write_header(buf, "p3_ablation", img.shape, metadata)
    header_bytes = buf.tell()
    total = header_bytes + data_bytes

    # Decode para verificação de lossless
    if use_arith:
        coder = Aritmetico()
        freq_int = {int(k): v for k, v in entropy_meta["freq"].items()}
        decoded_combined = coder.decode(bits, entropy_meta["n"], freq_int)
        decoded_combined = np.array(decoded_combined, dtype=np.int32)
    else:
        zz_back = np.frombuffer(data_payload, dtype=np.uint32)
        decoded_combined = _zigzag_decode(zz_back).astype(np.int32)

    offset = 0
    decoded_channels = {}
    anterior = None
    for ch_name in ch_names:
        shape = channel_shapes[ch_name]
        size = np.prod(shape)
        res = decoded_combined[offset:offset + size].reshape(shape)
        offset += size

        if pred_name == "Identity":
            pred = Identity(minimo=pred_min[ch_name], maximo=pred_max[ch_name])
        else:
            pred = MED(minimo=pred_min[ch_name], maximo=pred_max[ch_name])

        outro = anterior if getattr(pred, "usa_outro", False) and anterior is not None else None
        decoded_channels[ch_name] = pred.descodificar(res, outro=outro)
        anterior = decoded_channels[ch_name]

    if use_rct:
        rct = RCT()
        r2, g2, b2 = rct.inverse(decoded_channels["y"], decoded_channels["cb"], decoded_channels["cr"])
        dec = np.stack([r2, g2, b2], axis=-1)
    else:
        dec = np.stack([decoded_channels[f"ch{i}"] for i in range(c)], axis=-1)

    orig_shape = metadata["original_shape"]
    if dec.shape != tuple(orig_shape):
        dec = dec[:orig_shape[0], :orig_shape[1], :orig_shape[2]]

    dec = dec.astype(np.uint8)
    lossless = bool(np.array_equal(img, dec))

    return total, header_bytes, data_bytes, lossless


def main():
    images = sorted(DATA_DIR.rglob("*.tiff"))

    CONFIGS = [
        ("BASELINE",   "p3 completo: RCT + MED + Aritmético",  dict(use_rct=True,  pred_name="MED",       use_arithmetic=True)),
        ("-RCT",       "sem RCT: RGB + MED + Aritmético",      dict(use_rct=False, pred_name="MED",       use_arithmetic=True)),
        ("-MED",       "sem MED: RCT + Identidade + Aritmético",dict(use_rct=True,  pred_name="Identity", use_arithmetic=True)),
        ("-ARITMETICO","sem Aritmético: RCT + MED + bytes crus",dict(use_rct=True,  pred_name="MED",       use_arithmetic=False)),
    ]

    rows = []
    for img_path in images:
        img = load_image(img_path)
        name = img_path.name
        original = img.nbytes
        for cid, label, cfg in CONFIGS:
            t0 = time.perf_counter()
            total, hdr, data, lossless = run_config(img, cfg)
            elapsed = time.perf_counter() - t0
            ratio = original / total if total > 0 else 0.0
            rows.append({
                "image": name,
                "config": cid,
                "label": label,
                "original": int(original),
                "total": int(total),
                "header": int(hdr),
                "data": int(data),
                "ratio": float(ratio),
                "lossless": lossless,
            })

    by_img = {}
    for r in rows:
        if r["lossless"]:
            by_img.setdefault(r["image"], {})[r["config"]] = r

    config_order = ["BASELINE", "-RCT", "-MED", "-ARITMETICO"]
    labels = {cid: label for cid, label, _ in CONFIGS}

    print(f"Imagens testadas: {len(by_img)}")
    print(f"Todas lossless: {all(r['lossless'] for r in rows)}\n")

    print(f"{'Config':<14} {'Label':<45} {'Ratio médio':>12} {'Ratio mediana':>14} {'Total médio (B)':>16} {'Data (B)':>12}")
    print("-" * 120)
    stats_map = {}
    for cid in config_order:
        vals = [by_img[im][cid]["ratio"] for im in sorted(by_img)]
        totals = [by_img[im][cid]["total"] for im in sorted(by_img)]
        hdrs = [by_img[im][cid]["header"] for im in sorted(by_img)]
        datas = [by_img[im][cid]["data"] for im in sorted(by_img)]
        stats_map[cid] = {
            "ratio_mean": float(np.mean(vals)),
            "ratio_med": float(np.median(vals)),
            "ratio_std": float(np.std(vals)),
            "total_mean": float(np.mean(totals)),
            "header_mean": float(np.mean(hdrs)),
            "data_mean": float(np.mean(datas)),
            "ratios": vals,
            "totals": totals,
        }
        print(f"{cid:<14} {labels[cid]:<45} {np.mean(vals):>12.4f} {np.median(vals):>14.4f} "
              f"{np.mean(totals):>16.1f} {np.mean(datas):>12.1f}")

    print("\n--- Comparações pareadas (Wilcoxon signed-rank): BASELINE vs ablação ---")
    baseline = stats_map["BASELINE"]["ratios"]
    wilcoxon_results = {}
    for cid in ["-RCT", "-MED", "-ARITMETICO"]:
        a = np.array(baseline)
        b = np.array(stats_map[cid]["ratios"])
        w, p = stats.wilcoxon(a, b, alternative="two-sided")
        melhor = "BASELINE" if a.mean() > b.mean() else cid
        perda_pct = (a.mean() - b.mean()) / a.mean() * 100
        mark = "*" if p < 0.05 else "ns"
        print(f"BASELINE vs {cid:<11}: W={w:6.1f}, p={p:.6f} {mark} -> "
              f"melhor={melhor:<11} | perda de taxa={perda_pct:+.2f}%")
        wilcoxon_results[cid] = {
            "w": float(w),
            "p": float(p),
            "melhor": melhor,
            "perda_pct": float(perda_pct),
            "significativo": bool(p < 0.05),
        }

    # --- Guardar tudo em JSON ---
    out = {
        "metodo": "ablacao_4_passos",
        "pipeline_estudada": "p3 (RCT + MED + Aritmético)",
        "n_images": len(by_img),
        "todas_lossless": all(r["lossless"] for r in rows),
        "configs": {cid: label for cid, label, _ in CONFIGS},
        "summary": {
            cid: {k: v for k, v in stats_map[cid].items() if k not in ("ratios", "totals")}
            for cid in config_order
        },
        "wilcoxon_vs_baseline": wilcoxon_results,
        "rows": rows,
    }
    out_path = OUT / "ablacao_p3_resultados.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResultados guardados em {out_path}")


if __name__ == "__main__":
    main()
