import argparse
import json
import pathlib

import torch
import pytorch_lightning as pl
from tqdm import tqdm

from emo_predictor.emo_prober import EMOProber
from utils.config_utils import load_config


MANIFEST_IN = "data/testset_mead_subset_updated.jsonl"
MANIFEST_OUT = "data/testset_mead_subset_predicted.jsonl"
CONFIG_PATH = "ckpt/config.yaml"          # run.py と同じ
CKPT_DIR = "./ckpt"                       # run.py と同じ
DE_ZSCORE = True                          # README/run.py と同じ


def build_model():
    cfg = load_config(CONFIG_PATH, namespace=True)
    cfg._runtime = argparse.Namespace()
    cfg._runtime.task_type = "regression"

    pl.seed_everything(cfg.trainer.seed)

    model = EMOProber(cfg).to(torch.device("cuda"))

    ckpt_dir = pathlib.Path(CKPT_DIR)
    ckpt_list = sorted(list(ckpt_dir.glob("*.ckpt")))
    if not ckpt_list:
        raise FileNotFoundError(f"No .ckpt found under {CKPT_DIR}")
    eval_ckpt_path = ckpt_list[0]
    print(f"eval_ckpt_path: {eval_ckpt_path}")

    ckpt = torch.load(eval_ckpt_path, map_location="cuda", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def main():
    rows = []
    with open(MANIFEST_IN, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    audio_paths = [r["audio_path"] for r in rows]
    model = build_model()

    # まとめて推定（run.py の model.predict は list を受け取れる）
    with torch.no_grad():
        y_pred = model.predict(audio_paths=audio_paths, audio_tensors=None, de_zscore=DE_ZSCORE)

    # 書き戻し
    for r, p in zip(rows, y_pred):
        r["arousal_pred"] = float(p[0])
        r["valence_pred"] = float(p[1])

    with open(MANIFEST_OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("saved:", MANIFEST_OUT, "n=", len(rows))


if __name__ == "__main__":
    main()
