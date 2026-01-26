import torch
import argparse
import os
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import typing as tp

from emo_predictor.musichubert_hf.hf_pretrains import HuBERTFeature
from utils.audio_utils import load_audio, find_audios

class MertExtractor:
    """
    A class to extract features from audio files using a MERT model.

    This class encapsulates the model loading, audio processing, and feature
    extraction logic.
    """
    def __init__(self, config):
        """
        Initializes the MertExtractor with a given configuration.

        Args:
            config: A configuration object (e.g., from a YAML file or an
                    argparse.Namespace) containing all necessary parameters.
        """
        # Set up device
        if config.dataset.pre_extract.accelerator == 'gpu' and torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device(config.dataset.pre_extract.accelerator)
        print(f"Using device: {self.device}")

        # Store configuration parameters as attributes
        self.target_sr = config.dataset.pre_extract.feature_extractor.pretrain.target_sr
        self.is_mono = config.dataset.pre_extract.audio_loader.is_mono
        self.is_normalize = config.dataset.pre_extract.audio_loader.is_normalize
        self.start = config.dataset.pre_extract.audio_loader.start
        self.sliding_window_size_in_sec = config.dataset.pre_extract.audio_loader.sliding_window_size_in_sec
        self.sliding_window_overlap_in_percent = config.dataset.pre_extract.audio_loader.sliding_window_overlap_in_percent
        self.discard_seconds = config.dataset.pre_extract.audio_loader.discard_seconds
        self.reduction = config.dataset.pre_extract.feature_extractor.reduction

        # Load the pre-trained feature extractor model
        model_name = config.dataset.pre_extract.feature_extractor.pretrain.name
        # FeatureExtractorClass = eval(bench.NAME_TO_PRETRAIN_CLASS[model_name])
        FeatureExtractorClass=HuBERTFeature
        pre_trained_path = (
            config.dataset.pre_extract.feature_extractor.pretrain.pre_trained_folder or
            config.dataset.pre_extract.feature_extractor.pretrain.huggingface_model_name
        )

        self.feature_extractor = FeatureExtractorClass(
            pre_trained_path,
            self.target_sr,
            force_half=config.dataset.pre_extract.feature_extractor.force_half,
            processor_normalize=config.dataset.pre_extract.feature_extractor.pretrain.processor_normalize,
        )
        if not hasattr(self, "_dbg_once"):
            self._dbg_once = True
            fe = self.feature_extractor
            # print("[DBG] feature_extractor type:", type(fe))
            # print("[DBG] has config:", hasattr(fe, "config"))
            # print("[DBG] has cfg:", hasattr(fe, "cfg"))
            for a in ("model", "hubert", "net", "encoder"):
                m = getattr(fe, a, None)
                # if m is not None:
                    # print(f"[DBG] has {a}.config:", hasattr(m, "config"))
            # print("[DBG] hidden_size resolved:", self._get_hidden_size())

        self.feature_extractor.to(self.device)
        self.feature_extractor.eval()

    def _process_audio(self, audio_path=None,audio_tensor=None, crop_to_length_in_sec=None):
        """Internal helper to load and chunk an audio file."""
        # Load audio
        waveform, _ = load_audio(
            file_path=audio_path,
            audio_tensor=audio_tensor,
            target_sr=self.target_sr,
            is_mono=self.is_mono,
            is_normalize=self.is_normalize,
            crop_to_length_in_sec=crop_to_length_in_sec,
            crop_randomly=False,  # Typically false for deterministic extraction
            device=self.device,
            start=self.start,
            return_start=True
        )

        # Preprocess wav (e.g., normalization)
        wav = self.feature_extractor.process_wav(waveform)
        wav = wav.to(self.device)
        # Chunk audio using a sliding window
        if self.sliding_window_size_in_sec and self.sliding_window_size_in_sec > 0:
            overlap_in_sec = self.sliding_window_size_in_sec * self.sliding_window_overlap_in_percent / 100
            step_size_samples = int(self.target_sr * (self.sliding_window_size_in_sec - overlap_in_sec))
            window_size_samples = int(self.target_sr * self.sliding_window_size_in_sec)
            
            wavs = []
            for i in range(0, wav.shape[-1], step_size_samples):
                wavs.append(wav[:, i : i + window_size_samples])
            
            # Discard the last chunk if it is shorter than the specified threshold
            if wavs and wavs[-1].shape[-1] < self.target_sr * self.discard_seconds:
                wavs = wavs[:-1]
            
            return wavs
        else:
            # If no sliding window, return the whole audio as a single chunk
            return [wav]
            
    @torch.no_grad()
    def extract(self, audio_path: str=None,audio_tensor=None) -> torch.Tensor:
        """
        Extracts features for all 13 layers from a single audio file.

        Args:
            audio_path: Path to the audio file.

        Returns:
            A tensor of shape [13, seq, 768], where seq is the number of
            feature frames from the concatenated sliding windows.  
        """
        try:
            wav_chunks = self._process_audio(audio_path=audio_path,audio_tensor=audio_tensor)
            """
            print("feature_extractor:", type(self.feature_extractor))
            print("has .config ?", hasattr(self.feature_extractor, "config"))
            print("dir(feature_extractor) sample:", [x for x in dir(self.feature_extractor) if "config" in x or "model" in x or "hidden" in x][:50])

            print("has self.model ?", hasattr(self, "model"))
            if hasattr(self, "model"):
                print("self.model type:", type(self.model))
                print("self.model has config?", hasattr(self.model, "config"))
                if hasattr(self.model, "config"):
                    print("self.model.config.hidden_size:", getattr(self.model.config, "hidden_size", None))
            """
            if not wav_chunks:
                return torch.empty(13, 0, self._get_hidden_size)
            wavs_tensor=torch.stack(wav_chunks).squeeze()#[bs,sr*t]

            if wavs_tensor.ndim == 3:
            # (B, T, C) など -> とりあえずバッチ潰す
                wavs_tensor = wavs_tensor.squeeze(0)

            if wavs_tensor.ndim == 2:
                # (C, T) か (T, C) を判定して mono にする
                if wavs_tensor.shape[0] in (1, 2) and wavs_tensor.shape[1] > wavs_tensor.shape[0]:
                    # (C, T)
                    wavs_tensor = wavs_tensor.mean(dim=0)  # -> (T,)
                else:
                    # (T, C)
                    wavs_tensor = wavs_tensor.mean(dim=1)  # -> (T,)


            # 最終的に (T,) -> (1, T)
            wavs_tensor = wavs_tensor.squeeze()
            wavs_tensor = wavs_tensor.unsqueeze(0)

            features = self.feature_extractor(wavs_tensor, layer=None, reduction='mean') # [13,seq,768]
            return features


            # # To store features for each layer across all chunks
            # # List of lists: outer is layer, inner is features from each chunk
            # layer_features_chunks = [[] for _ in range(13)]

            # for chunk in wav_chunks:
            #     # Get features for all layers for the current chunk
            #     # Returns a list of 13 tensors of shape [1, chunk_seq, 768]
            #     all_layers_output = self.feature_extractor(chunk, layer=None, reduction=self.reduction)
            #     for i, layer_output in enumerate(all_layers_output):
            #         layer_features_chunks[i].append(layer_output)
            
            # # Concatenate chunks for each layer and stack layers together
            # final_layer_tensors = []
            # for i in range(13):
            #     # Concatenate along the sequence dimension (dim=1)
            #     concatenated_layer = torch.cat(layer_features_chunks[i], dim=1)
            #     final_layer_tensors.append(concatenated_layer)
            
            # # Stack all layer tensors to get the final shape [13, 1, seq, 768]
            # # and squeeze the batch dimension.
            # return torch.stack(final_layer_tensors, dim=0).squeeze(1)

        except Exception as e:
            print(f"Could not process {audio_path}: {e}")
            # Return an empty tensor on failure
            return torch.empty(13, 0, self._get_hidden_size())

    @torch.no_grad()
    def extract_batch(self, audio_paths: list[str]=None,audio_tensors=None, select_layer: int = 5) -> torch.Tensor:
        """
        Extracts features for a selected layer from a batch of audio files.
        Assumes all audio files in the batch have the same duration.

        Args:
            audio_paths: A list of paths to audio files.
            audio_tensors:[bs,ch,sr*t]
            select_layer: The index of the MERT layer to extract (0-12). Defaults to 5.

        Returns:
            A tensor of shape [n, seq, 768], where n is the number of audios,
            and seq is the sequence length (which is the same for all audios).
        """
        batch_wavs = []
        try:
            # Since duration is the same, we can process them together.
            # We assume crop_to_length_in_sec is set to enforce same duration.
            if audio_tensors is not None:
                # Here we assume _process_audio returns a single chunk for simplicity,
                # as batching with sliding windows adds complexity.
                # A more robust implementation would handle windowing within the batch.
                for audio_tensor in audio_tensors:
                    wav_tensor = self.extract(audio_tensor=audio_tensor)#[13,seq,768]
                    batch_wavs.append(wav_tensor[select_layer])#
            else:
                for audio_path in audio_paths:
                    wav_tensor = self.extract(audio_path=audio_path)#[13,seq,768]
                    batch_wavs.append(wav_tensor[select_layer])#
            
            # Stack individual waveforms into a batch tensor
            batch_tensor = torch.stack(batch_wavs)#[n,seq,768]
            return batch_tensor

        except Exception as e:
            print(f"Could not process batch: {e}")
            return torch.empty(len(audio_paths), 0, self._get_hidden_size())

    def collate(self, batch_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Collates a batch of features into a flat sequence and provides an index map.

        Args:
            batch_tensor: A tensor of shape [n, seq, 768] from extract_batch.

        Returns:
            A tuple containing:
            - x (torch.Tensor): A tensor of shape [n * seq, 768].
            - index (torch.Tensor): A tensor of shape [n * seq] mapping each
                                    embedding back to its original audio index.
        """
        if batch_tensor.dim() != 3:
            raise ValueError(f"Input tensor must have 3 dimensions [n, seq, d], but got {batch_tensor.dim()}")
        
        n, seq, d = batch_tensor.shape
        
        # Reshape the tensor to [n * seq, 768]
        x = batch_tensor.reshape(n * seq, d)
        
        # Create an index tensor: [0, 0, ..., 1, 1, ..., n-1, n-1, ...]
        index = torch.arange(n, device=batch_tensor.device).repeat_interleave(seq)
        
        return x, index
    
    def _get_hidden_size(self) -> int:
        fe = self.feature_extractor

        # 1) fe.config が dict / オブジェクト両対応
        cfg = getattr(fe, "config", None)
        if cfg is not None:
            if isinstance(cfg, dict):
                if "hidden_size" in cfg:
                    return int(cfg["hidden_size"])
                if "encoder_embed_dim" in cfg:
                    return int(cfg["encoder_embed_dim"])
            else:
                if hasattr(cfg, "hidden_size"):
                    return int(cfg.hidden_size)
                if hasattr(cfg, "encoder_embed_dim"):
                    return int(cfg.encoder_embed_dim)
        # 2) fe.cfg (fairseq/s3prl系でありがち)
        cfg = getattr(fe, "cfg", None)
        if cfg is not None:
            if isinstance(cfg, dict):
                if "hidden_size" in cfg:
                    return int(cfg["hidden_size"])
                if "encoder_embed_dim" in cfg:
                    return int(cfg["encoder_embed_dim"])
            else:
                if hasattr(cfg, "hidden_size"):
                    return int(cfg.hidden_size)
                if hasattr(cfg, "encoder_embed_dim"):
                    return int(cfg.encoder_embed_dim)
            if hasattr(cfg, "hidden_size"):
                return int(cfg.hidden_size)
            if hasattr(cfg, "encoder_embed_dim"):
                return int(cfg.encoder_embed_dim)

        # 3) 内部に本体モデルがぶら下がってるパターン
        for attr in ("model", "hubert", "net", "encoder"):
            m = getattr(fe, attr, None)
            if m is None:
                continue
            mc = getattr(m, "config", None)
            if mc is None:
                continue
            if isinstance(mc, dict):
                if "hidden_size" in mc:
                    return int(mc["hidden_size"])
                if "encoder_embed_dim" in mc:
                    return int(mc["encoder_embed_dim"])
            else:
                if hasattr(mc, "hidden_size"):
                    return int(mc.hidden_size)
                if hasattr(mc, "encoder_embed_dim"):
                    return int(mc.encoder_embed_dim)
        # 4) 最後の保険：MERT/HuBERT 系の典型値
        # ここに来るなら実装の想定とズレてるので、一旦 768 で落とさず進める
        # print("[DBG]Zureteru")
        return 768
        



# --- Example Usage ---
if __name__ == '__main__':
    # 1. Create a mock config object
    # Using OmegaConf or a simple Namespace for demonstration
    from argparse import Namespace

    # We build the nested structure similar to how a YAML config would be loaded
    config = Namespace(
        dataset=Namespace(
            pre_extract=Namespace(
                accelerator='cpu', # or 'gpu' if available
                feature_extractor=Namespace(
                    pretrain=Namespace(
                        name='MERT-v1-95M',
                        huggingface_model_name='m-a-p/MERT-v1-95M',
                        pre_trained_folder=None,
                        target_sr=24000,
                        processor_normalize=False
                    ),
                    layer=12,
                    reduction='mean',
                    force_half=False,
                ),
                audio_loader=Namespace(
                    is_mono=True,
                    is_normalize=True,
                    crop_to_length_in_sec=None, # Set to a value for extract_batch
                    crop_randomly=False,
                    sliding_window_size_in_sec=5.0,
                    sliding_window_overlap_in_percent=50,
                    start=0,
                    discard_seconds=1.0
                )
            )
        )
    )

    # 2. Instantiate the extractor
    extractor = MertExtractor(config)

    # 3. Create dummy audio file paths for demonstration
    dummy_audio_path = 'dummy_audio.wav'
    with open(dummy_audio_path, 'w') as f: f.write("dummy") # create file

    # --- Test extract() method ---
    print("\n--- Testing extract() method ---")
    # This will use the sliding window settings from the config
    features_all_layers = extractor.extract(dummy_audio_path)
    print(f"Shape of extracted features (all layers): {features_all_layers.shape}")
    # Expected shape: [13, seq, 768] where seq depends on audio length and windowing

    # --- Test extract_batch() and collate() methods ---
    print("\n--- Testing extract_batch() and collate() methods ---")
    # To test batching, we need audios of the same length.
    # We'll modify the config to enforce a fixed crop length and disable sliding window for this test.
    config.dataset.pre_extract.audio_loader.crop_to_length_in_sec = 10.0
    config.dataset.pre_extract.audio_loader.sliding_window_size_in_sec = None
    
    # Re-instantiate with the new config for this test
    batch_extractor = MertExtractor(config)

    dummy_audio_paths = ['dummy1.wav', 'dummy2.wav', 'dummy3.wav']
    for p in dummy_audio_paths:
        with open(p, 'w') as f: f.write("dummy")
    
    batch_features = batch_extractor.extract_batch(dummy_audio_paths, select_layer=5)
    print(f"Shape of batch extracted features (layer 5): {batch_features.shape}")
    # Expected shape: [3, seq, 768]

    if batch_features.nelement() > 0:
        # --- Test collate() method ---
        print("\n--- Testing collate() method ---")
        x_flat, index_map = batch_extractor.collate(batch_features)
        print(f"Shape of collated features 'x': {x_flat.shape}")
        print(f"Shape of index map 'index': {index_map.shape}")
        print(f"First few elements of index map: {index_map[:10]}...")
        print(f"Last few elements of index map: ...{index_map[-10:]}")
        # Expected x shape: [3 * seq, 768]
        # Expected index shape: [3 * seq]
        
    # Clean up dummy files
    os.remove(dummy_audio_path)
    for p in dummy_audio_paths:
        os.remove(p)

