
# UniFlow-Audio: Unified Flow Matching for Audio Generation from Omni-Modalities

[![arXiv](https://img.shields.io/badge/arXiv-2509.24391-brightgreen.svg?style=flat-square)](https://arxiv.org/abs/2510.05875)  [![githubio](https://img.shields.io/badge/GitHub.io-Audio_Samples-blue?logo=Github&style=flat-square)](https://nieeim.github.io/LARA-Gen/) <!-- [![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/haoheliu/audioldm-text-to-audio-generation) -->




This is the official repository for the paper "[LARA-Gen: Enabling Continuous Emotion Control for Music Generation Models via Latent Affective Representation Alignment](https://arxiv.org/abs/2510.05875)". LARA-Gen is a music generation model capable of producing high-quality music conditioned on continuous valence–arousal emotion labels (e.g., valence: 2.9, arousal: 4.6).

We provide the emotion evaluation part of LARA-Gen, including the Emotion Predictor and the emotion test set.
The Emotion Predictor estimates continuous valence–arousal values for a given music sample. 

# Emotion Predictor

The Emotion Predictor predicts continuous valence-arousal emotional values for instrumental music inputs.

First, create the inference environment.

```
 conda create -n laragen python=3.10
 pip install -r requirement.txt
```

Run the following command for prediction. The `de_zscore` parameter determines whether to restore the predicted scores to the range 1 to 9.

```
 python run.py
```

As analyzed in the LARA-Gen paper, emotion perception varies significantly across different annotator groups. The emotion predictor can capture emotional trends on out-of-domain datasets, but the absolute predicted values may have a large deviation. We recommend you adjust the z-score restoration parameters in `./ckpt/zscore.json` based on your own test data.

# Testset

The [DEAM](https://cvml.unige.ch/databases/DEAM/) dataset consists of 1802 excerpts and full songs annotated with valence and arousal values, both continuously (per-second) and over the whole song.

LARA-Gen removed vocal music from DEAM and created a dataset of 986 continuous valence-arousal annotations by extracting 30-second clips starting at the 15-second mark of each track. This dataset, located at **`data/testset_mead_subset.jsonl`, can be used to evaluate a model's ability to generate music corresponding to continuous emotional values input.

You can download the [DEAM](https://cvml.unige.ch/databases/DEAM/) dataset and run the `MEAD_preprocess.py` script to quickly create the test set.


# Acknowledgements

We would like to express our gratitude to the following projects and their contributors, from which we have borrowed code or drawn inspiration:

- **[AudioCraft](https://github.com/facebookresearch/audiocraft)**
- **[Marble](https://github.com/a43992899/MARBLE)**
