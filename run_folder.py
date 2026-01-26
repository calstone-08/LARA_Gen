import argparse
import json
from pathlib import Path
import torch
import pytorch_lightning as pl

from emo_predictor.emo_prober import EMOProber
from utils.config_utils import load_config

import torch.nn.functional as F
import torchaudio

def load_model(config_file: str, ckpt_path: str, device="cuda"):
    cfg = load_config(config_file, namespace=True)
    cfg._runtime = argparse.Namespace()
    cfg._runtime.task_type = "regression"

    pl.seed_everything(cfg.trainer.seed)

    model = EMOProber(cfg).to(torch.device(device))
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="ckpt/config.yaml")
    ap.add_argument("--ckpt", type=str, default=None, help="例: ckpt/xxxx.ckpt（省略時はckpt配下の先頭を使う）")
    ap.add_argument("--audio_dir", type=str, required=True)
    ap.add_argument("--glob", type=str, default="*.wav")
    ap.add_argument("--de_zscore", action="store_true")
    ap.add_argument("--out_json", type=str, default="pred_va.json")
    args = ap.parse_args()

    audio_dir = Path(args.audio_dir).resolve()
    audio_paths = sorted(str(p) for p in audio_dir.rglob(args.glob))
    print(f"audio_dir={audio_dir}")
    print(f"Found {len(audio_paths)} files")

    ckpt_path = args.ckpt
    if ckpt_path is None:
        ckpt_list = sorted(Path("ckpt").glob("*.ckpt"))
        assert len(ckpt_list) > 0, "ckpt/*.ckpt が見つからない"
        ckpt_path = str(ckpt_list[0])
    print(f"eval_ckpt_path: {ckpt_path}")

    model = load_model(args.config, ckpt_path, device="cuda")

    def load_as_24k_mono_pad(path: str, target_sr=24000, min_sec=5.1):
        wav, sr = torchaudio.load(path)          # wav: [C, T]
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)  # mono: [1, T]
        if sr != target_sr:
            wav = torchaudio.transforms.Resample(sr, target_sr)(wav)
        target_len = int(target_sr * min_sec)

        # pad or crop to exactly target_len
        T = wav.size(-1)
        if T < target_len:
            wav = F.pad(wav, (0, target_len - T))
        else:
            wav = wav[..., :target_len]
        return wav  # [1, target_len]

    results = []

    for p in audio_paths:
        x = load_as_24k_mono_pad(p, target_sr=24000, min_sec=5.1)
        x = x.unsqueeze(0)  # [1,1,T]

        y = model.predict(audio_paths=None, audio_tensors=x, de_zscore=args.de_zscore)
        if y is None or (hasattr(y, "numel") and y.numel() == 0) or (hasattr(y, "__len__") and len(y) == 0):
            print(f"[WARN] empty pred -> skip: {p}")
            continue

        a = float(y[0][0])
        v = float(y[0][1])

        results.append({"path": str(p), "arousal": a, "valence": v})

    print("[INFO] results:", len(results))

    out_path = Path(args.out_json).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        import json
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("saved:", out_path)


if __name__ == "__main__":
    main()
