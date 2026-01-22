#!/usr/bin/env python3
import argparse
import json
import pathlib

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
import torchaudio

from emo_predictor.emo_prober import EMOProber
from utils.config_utils import load_config


def load_audio_fixed(path: str, target_sr: int, target_len: int) -> torch.Tensor:
    """
    return: tensor [1, T] (mono), resampled to target_sr and padded/cropped to target_len
    """
    w, sr = torchaudio.load(path)          # [C, T]
    w = w.mean(dim=0, keepdim=True)        # [1, T] ここが重要

    if sr != target_sr:
        w = torchaudio.functional.resample(w, sr, target_sr)  # [1, T]

    cur = w.shape[1]
    if cur < target_len:
        w = F.pad(w, (0, target_len - cur))
    else:
        w = w[:, :target_len]

    return w



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--de_zscore", action="store_true")
    ap.add_argument("--config", default="ckpt/config.yaml")
    ap.add_argument("--ckpt_dir", default="ckpt")
    ap.add_argument("--seconds", type=int, default=8)
    ap.add_argument("--sr", type=int, default=24000)
    args = ap.parse_args()

    # --- load cfg / model ---
    cfg = load_config(args.config, namespace=True)
    cfg._runtime = argparse.Namespace()
    cfg._runtime.task_type = "regression"

    pl.seed_everything(cfg.trainer.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = EMOProber(cfg).to(device)

    ckpt_dir = pathlib.Path(args.ckpt_dir)
    ckpt_list = sorted(list(ckpt_dir.glob("*.ckpt")))
    if not ckpt_list:
        raise FileNotFoundError(f"no ckpt found in {ckpt_dir}")
    eval_ckpt_path = ckpt_list[0]
    print(f"eval_ckpt_path: {eval_ckpt_path}")

    ckpt = torch.load(eval_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    # --- read manifest ---
    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]

    # audio path key を吸収
    audio_paths = []
    for r in rows:
        p = r.get("audio_path") or r.get("path") or r.get("wav") or r.get("file") or r.get("audio")
        if p is None:
            raise KeyError(f"no audio path key in row keys={list(r.keys())}")
        audio_paths.append(p)

    # --- build [B, T] tensors (IMPORTANT) ---
    target_len = args.sr * args.seconds
    tensors = [load_audio_fixed(p, args.sr, target_len) for p in audio_paths]
    audio_tensors = torch.stack(tensors, dim=0)   # [B, T] ここが重要
    print("audio_tensors:", tuple(audio_tensors.shape), audio_tensors.dtype)

    # --- predict ---
    with torch.no_grad():
        y_pred = model.predict(audio_paths=None, audio_tensors=audio_tensors, de_zscore=args.de_zscore)

    # --- write output ---
    out_rows = []
    for r, yp in zip(rows, y_pred):
        r = dict(r)
        r["arousal_pred"] = float(yp[0])
        r["valence_pred"] = float(yp[1])
        out_rows.append(r)

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("saved:", args.out, "n=", len(out_rows))


if __name__ == "__main__":
    main()
