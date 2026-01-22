import argparse
import torch
import pytorch_lightning as pl
import pathlib
import torchaudio


from emo_predictor.emo_prober import EMOProber
from utils.config_utils import load_config

from pathlib import Path
import argparse

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", type=str, default="musicgen_wavs")
    ap.add_argument("--glob", type=str, default="*.wav")
    return ap.parse_args()

def main(config_file, audio_paths=None, audio_tensors=None, de_zscore=False):
    cfg = load_config(config_file, namespace=True)
    cfg._runtime = argparse.Namespace()  # runtime info
    cfg._runtime.task_type = 'regression'

    pl.seed_everything(cfg.trainer.seed)

    model = EMOProber(cfg).to(torch.device('cuda'))

    ckpt_dir = pathlib.Path('./ckpt')
    ckpt_list = list(ckpt_dir.glob('*.ckpt'))
    eval_ckpt_path = ckpt_list[0]
    print(f'eval_ckpt_path: {eval_ckpt_path}')
    ckpt = torch.load(eval_ckpt_path, map_location='cuda', weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)

    model.eval()

    y_pred = model.predict(
        audio_paths=audio_paths,
        audio_tensors=audio_tensors,
        de_zscore=de_zscore
    )  # [n,2]
    if audio_paths:
        for i in range(len(y_pred)):
            print(
                f"path:{audio_paths[i].split('/')[-1]}:     arousal:{y_pred[i][0]},valence:{y_pred[i][1]}"
            )
        print('done')
    else:
        for i in range(len(y_pred)):
            print(f"arousal:{y_pred[i][0]},valence:{y_pred[i][1]}")
        print('done')


if __name__ == "__main__":
    config_path = 'ckpt/config.yaml'
    args = parse_args()
    
    base = Path(__file__).resolve().parent 
    audio_dir = (base / args.audio_dir).resolve()
    audio_paths = sorted(str(p) for p in audio_dir.glob(args.glob))

    print(f"audio_dir={audio_dir}")
    print(f"Found {len(audio_paths)} files")

    #The duration of each audio file in a batch must be the same and longer than 5 seconds during inference.
    """
    audio_paths = [
        "musicgen_wavs/g0000_seed1234.wav",
    ]
    """
    
    #audio path input
    main(config_path, audio_paths=audio_paths, de_zscore=True)
    
    # # audio tensor input
    # audio_tensors = []
    # # resample to 24000Hz
    # for path in audio_paths:
    #     audio, sr = torchaudio.load(path)
    #     audio = torchaudio.transforms.Resample(sr, 24000)(audio)
    #     audio_tensors.append(audio)
    # audio_tensors = torch.stack(audio_tensors)
    # main(config_path, audio_tensors=audio_tensors, de_zscore=True)
