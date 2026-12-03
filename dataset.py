"""Build documented, sample-level EIS dataset from paired DA / glucose XLSX sheets.

This exports *unscaled* model features; scaling must be fitted after the split.
Each row is a Cartesian pairing of separately recorded DA and glucose spectra
from one matching channel, not proof of a simultaneous mixed-solution measurement.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def load_sheets(path, fmin=1.0, fmax=1000.0):
    z = pd.read_excel(path, sheet_name="Z")
    ph = pd.read_excel(path, sheet_name="phase")
    for df in (z, ph):
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "frequency" not in df:
            raise ValueError(f"Missing frequency column in {path}")
    z = z.loc[z.frequency.between(fmin, fmax)].reset_index(drop=True)
    ph = ph.loc[ph.frequency.between(fmin, fmax)].reset_index(drop=True)
    if z.empty or ph.empty or len(z) != len(ph) or not np.allclose(z.frequency, ph.frequency, rtol=1e-6, atol=1e-6):
        raise ValueError(f"Z and phase frequency axes do not align in {path}")
    return z, ph


def spectra_by_channel(z, ph):
    refs_z, refs_p = {}, {}
    for col in z.columns:
        if col == "frequency" or col not in ph:
            continue
        parts = col.split("-")
        if len(parts) != 2:
            continue
        try:
            concentration, channel = float(parts[0]), int(parts[1])
        except ValueError:
            continue
        if concentration == 0:
            refs_z[channel] = z[col].to_numpy(dtype=float)
            refs_p[channel] = ph[col].to_numpy(dtype=float)
    readings = {}
    for col in z.columns:
        if col == "frequency" or col not in ph:
            continue
        parts = col.split("-")
        if len(parts) != 2:
            continue
        try:
            concentration, channel = float(parts[0]), int(parts[1])
        except ValueError:
            continue
        if channel not in refs_z or channel not in refs_p:
            continue
        v = np.r_[z[col].to_numpy(dtype=float) - refs_z[channel],
                  ph[col].to_numpy(dtype=float) - refs_p[channel]]
        readings.setdefault(channel, {})[concentration] = v
    return readings


def preprocess(dop_file, glu_file, out_dir, fmin=1.0, fmax=1000.0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dz, dp = load_sheets(dop_file, fmin, fmax)
    gz, gp = load_sheets(glu_file, fmin, fmax)
    if not np.allclose(dz.frequency, gz.frequency, rtol=1e-6, atol=1e-6):
        raise ValueError("DA and Glucose frequency grids must match for consistent features")
    da = spectra_by_channel(dz, dp)
    glu = spectra_by_channel(gz, gp)
    channels = sorted(set(da) & set(glu))
    if not channels:
        raise ValueError("No common channel IDs with zero baselines in DA and glucose sheets")
    freq = dz.frequency.to_numpy(dtype=float)
    labels = [f"DA_Z_{i:03d}" for i in range(len(freq))]
    labels += [f"DA_phase_{i:03d}" for i in range(len(freq))]
    labels += [f"Glu_Z_{i:03d}" for i in range(len(freq))]
    labels += [f"Glu_phase_{i:03d}" for i in range(len(freq))]
    rows = []
    for ch in channels:
        for dc in sorted(da[ch]):
            for gc in sorted(glu[ch]):
                vec = np.r_[da[ch][dc], glu[ch][gc]]
                role, group = (ch-1) % 8, (ch-1)//8
                # Fixed across all splits, no labels used to set one-hot dimension.
                vals = dict(zip(labels, vec))
                vals.update({f"role_{k}": float(role == k) for k in range(8)})
                vals.update({f"group_{k}": float(group == k) for k in range(max((max(channels)-1)//8+1, 1))})
                rows.append({"sample_id": len(rows), "channel": ch, "DA_nM": dc, "Glu_mg_dL": gc, **vals})
    df = pd.DataFrame(rows)
    if not np.isfinite(df.select_dtypes(include='number').to_numpy()).all():
        raise ValueError("Non-finite values in preprocessed data")
    df.to_csv(out_dir/'preprocessed_dataset.csv', index=False)
    (out_dir/'frequency_hz.json').write_text(json.dumps(freq.tolist(), indent=2), encoding='utf-8')
    meta = {"source_files": [Path(dop_file).name, Path(glu_file).name], "frequencies_hz": len(freq),
            "frequency_min_hz": float(freq.min()), "frequency_max_hz": float(freq.max()),
            "num_samples": len(df), "num_channels": len(channels), "feature_count": len(df.columns)-4,
            "note": "Sample pairs are synthetic Cartesian pairings of separately acquired DA and Glu EIS spectra; features are unscaled."}
    (out_dir/'dataset_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(json.dumps(meta, indent=2))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dop', required=True, help='DA Excel with Z and phase sheets')
    parser.add_argument('--glu', required=True, help='Glucose Excel with Z and phase sheets')
    parser.add_argument('--out', default='data')
    args = parser.parse_args()
    preprocess(args.dop, args.glu, args.out)
