import argparse
from argparse import Namespace
from copy import deepcopy
import json
import pathlib

import torch
from torch import nn
import torch.nn.functional as F

import pytorch_lightning as pl
from pytorch_lightning.utilities import parsing as plparsing
from pytorch_lightning.utilities.parsing import lightning_getattr

import torchmetrics
from torchmetrics import MetricCollection

from utils.config_utils import to_dict

from .mert_extractor import MertExtractor

from .poolings import *


class MLPProberBase(pl.LightningModule):
    """Base MLP prober
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        selected_cfg = self.select_cfg()
        self.save_hyperparameters(selected_cfg)

        d = self.hparams.num_features
        self.hidden_layer_sizes = eval(self.hparams.hidden_layer_sizes)
        self.num_layers = len(self.hidden_layer_sizes)
        for i, ld in enumerate(self.hidden_layer_sizes):
            setattr(self, f"hidden_{i}", nn.Linear(d, ld))
            d = ld
        self.output = nn.Linear(d, self.hparams.num_outputs)
        self.dropout = nn.Dropout(p=self.hparams.dropout_p)
        self.loss = self.get_loss()  # can return a dict of losses
        self.init_metrics()
        self.monitor_mode = 'min' if 'loss' in self.hparams.monitor else 'max'

    def select_cfg(self):
        """ Select a subset of cfg and save them in hparams.

        This allows easier access to the config when probing, and also allows
        to logging and checkpointing the config.
        
        TODO: 
        dataset.dataset 改成 dataset.name
        处理不同pretrain的预训练参数不一致的问题
        checkpoint里有一些参数未暴露出来,比如save_top_k,save_last,save_weights_only
        sequence task, finetune的时候, 有些args未支持, 看deprecated__main__.py
        add resume from checkpoint
        """
        _cfg = self.cfg
        cfg = argparse.Namespace()
        # # backup full config into checkpoint and log
        # cfg._backup_cfg = _cfg
        self.select_runtime_cfg(cfg, _cfg)
        self.select_dataset_cfg(cfg, _cfg)
        self.select_upstream_cfg(cfg, _cfg)
        self.select_downstream_cfg(cfg, _cfg)
        self.select_training_cfg(cfg, _cfg)
        self.select_logger_cfg(cfg, _cfg)
        return cfg

    def select_runtime_cfg(self, cfg, _cfg):
        cfg.task_type = _cfg._runtime.task_type

    def select_dataset_cfg(self, cfg, _cfg):
        cfg.dataset = _cfg.dataset.dataset
        cfg.metadata_dir = _cfg.dataset.metadata_dir
        cfg.input_type = _cfg.dataset.input_type
        cfg.input_dir = _cfg.dataset.input_dir

    def select_upstream_cfg(self, cfg, _cfg):
        if hasattr(_cfg.dataset, 'pre_extract'):
            pretrained_extractor = _cfg.dataset.pre_extract.feature_extractor.pretrain
        else:
            pretrained_extractor = _cfg.model.feature_extractor.pretrain
        cfg.pretrained_extractor = pretrained_extractor
        cfg.pre_trained_model_name = pretrained_extractor.name
        cfg.num_features = pretrained_extractor.num_features
        cfg.target_sr = pretrained_extractor.target_sr
        # check if it is a transformer
        if hasattr(pretrained_extractor, 'n_tranformer_layer'):
            cfg.n_tranformer_layer = pretrained_extractor.n_tranformer_layer
            cfg.token_rate = pretrained_extractor.token_rate

    def select_downstream_cfg(self, cfg, _cfg):
        downstream_structure_components = _cfg.model.downstream_structure.components
        for component in downstream_structure_components:
            if component.name == 'feature_selector':
                cfg.layer = component.layer
                cfg.normalized_weight_sum = component.normalized_weight_sum
            if component.name == 'mlp':
                cfg.hidden_layer_sizes = str(component.hidden_layer_sizes)
                cfg.dropout_p = component.dropout_p
                cfg.num_outputs = component.num_outputs

    def select_training_cfg(self, cfg, _cfg):
        # cfg.auto_lr_find = _cfg.trainer.auto_lr_find
        cfg.accelerator = _cfg.trainer.accelerator
        cfg.devices = _cfg.trainer.devices
        cfg.strategy = _cfg.trainer.strategy
        cfg.precision = _cfg.trainer.precision
        cfg.accumulate_grad_batches = _cfg.trainer.accumulate_grad_batches
        cfg.max_epochs = _cfg.trainer.max_epochs
        cfg.seed = _cfg.trainer.seed
        cfg.paradigm = _cfg.trainer.paradigm

        cfg.num_workers = _cfg.dataloader.num_workers
        cfg.batch_size = _cfg.dataloader.batch_size
        cfg.optimizer = _cfg.optimizer.name
        cfg.lr = eval(
            _cfg.optimizer.lr
        ) if isinstance(_cfg.optimizer.lr, str) else _cfg.optimizer.lr
        cfg.l2_weight_decay = _cfg.optimizer.l2_weight_decay

        cfg.lr_scheduler_patience = _cfg.scheduler.lr_scheduler_patience
        cfg.earlystop_patience = _cfg.scheduler.earlystop_patience

        cfg.loss_weight = _cfg.loss.loss_weight

    def select_logger_cfg(self, cfg, _cfg):
        cfg.wandb_sweep = _cfg.logger.wandb_sweep
        cfg.wandb_off = _cfg.logger.wandb_off
        cfg.monitor = _cfg.logger.monitor

    def forward(self, x):
        for i in range(self.num_layers):
            x = getattr(self, f"hidden_{i}")(x)
            x = self.dropout(x)
            x = F.relu(x)
        output = self.output(x)
        return output

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        loss = self.loss(y_pred, y)
        self.log('train_loss', loss, prog_bar=True, sync_dist=True)
        self.update_metrics('train', y, y_pred)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        loss = self.loss(y_pred, y)
        self.log('valid_loss', loss, prog_bar=True, sync_dist=True)
        self.update_metrics('valid', y, y_pred)

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        loss = self.loss(y_pred, y)
        self.log('test_loss', loss, prog_bar=True, sync_dist=True)
        self.update_metrics('test', y, y_pred)

    def predict_step(self, batch, batch_idx):
        x, _ = batch
        y_pred = self(x)
        return y_pred

    def configure_optimizers(self):
        lr = float(lightning_getattr(self, 'lr'))
        l2_weight_decay = float(lightning_getattr(self, 'l2_weight_decay'))
        Optimizer = eval(self.hparams.optimizer)
        optimizer = Optimizer(
            self.parameters(), lr=lr, weight_decay=l2_weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=self.monitor_mode,
            factor=0.5,
            patience=self.hparams.lr_scheduler_patience,
            verbose=True
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
            "monitor": self.hparams.monitor
        }

    def get_loss(self):
        raise NotImplementedError(
            f"get_loss() not implemented in {self.__class__.__name__}"
        )

    def init_metrics(self):
        raise NotImplementedError(
            f"init_metrics() not implemented in {self.__class__.__name__}"
        )

    @torch.no_grad()
    def update_metrics(self, split, y, y_pred):
        raise NotImplementedError(
            f"update_metrics() not implemented in {self.__class__.__name__}"
        )

    @torch.no_grad()
    def log_metrics(self, split):
        raise NotImplementedError(
            f"log_metrics() not implemented in {self.__class__.__name__}"
        )


class ProberForBertUtterCLS(MLPProberBase):
    """MLP Prober for utterance-level classification tasks with BERT like 12 layer features (HuBERT, Data2vec).

    Note that this class assumes that the features are pre-extracted and (chunk) time averaged.
    This class supports learnable weighted sum over different layers of features.

    You should reimplement get_loss(), init_metrics(), update_metrics(), log_metrics() if your task is
    diferent from standard classification tasks, or you want to do multitask learning.
    """
    def __init__(self, cfg):
        super().__init__(cfg)
        self.init_aggregator()
        self.init_scatter_mean()
        self.cfg = cfg

    def forward(self, x):
        """
        x: (B, L, T, H) [384,768]
        T=#chunks, can be 1 or several chunks
        """
        if self.hparams.layer == "all":
            if isinstance(self.aggregator, nn.Conv1d):
                x = self.aggregator(x).squeeze()
            else:
                weights = F.softmax(self.aggregator, dim=1)
                x = (x * weights).sum(dim=1)

        for i in range(self.num_layers):
            # hidden_{i} 是线性层，(x)即forward
            x = getattr(self, f"hidden_{i}")(x)
            #激活函数
            x = F.relu(x)

            x = self.dropout(x)
        return self.output(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        loss = self.loss(y_pred, y)
        # print(f'train batch index: {batch_idx}, loss: {loss:.4f}\n')
        self.log('train_loss', loss, prog_bar=True, sync_dist=True)

        # 记录 lr
        opt = self.optimizers()
        lr = opt.param_groups[0]["lr"]
        self.log("lr", lr)

        self.update_metrics('train', y, y_pred)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y, index = batch  # x: [batch_size, n_layer_features, hidden_dim]
        y_pred = self(x)  # [batch_size, n_class]
        y_pred = self.scatter_mean(y_pred, index, dim=0)
        loss = self.loss(y_pred, y)
        # print(f'val batch index: {batch_idx}, loss: {loss:.4f}\n')
        self.log(
            'valid_loss',
            loss,
            batch_size=y.shape[0],
            prog_bar=True,
            sync_dist=True
        )
        self.update_metrics('valid', y, y_pred)

    def test_step(self, batch, batch_idx):
        x, y, index, audio_ids, audio_paths = batch
        y_pred = self(x)  # [batch_size, n_class]
        y_pred = self.scatter_mean(y_pred, index, dim=0)
        # print(f'batch_idx:{batch_idx},y:{y}')
        # print(f'batch_idx:{batch_idx},y_pred:{y_pred}')
        loss = self.loss(y_pred, y)
        # print(f'test batch index: {batch_idx}, loss: {loss:.4f}\n')
        self.log(
            'test_loss',
            loss,
            batch_size=y.shape[0],
            prog_bar=True,
            sync_dist=True
        )
        self.update_metrics('test', y, y_pred)

        output_file = pathlib.Path(
            './xps'
        ) / self.cfg.xp_name / 'inference' / 'predictions.jsonl'
        with open(output_file, 'a') as f:
            idx = 0
            for y_item, y_pred_item in zip(y.tolist(), y_pred.tolist()):
                # record = {'y': y_item, 'y_pred': y_pred_item}
                record = {
                    'id': audio_ids[idx],
                    'y_pred': y_pred_item,
                    'y': y_item,
                    'd_arousal': abs(y_item[0] - y_pred_item[0]),
                    'd_valence': abs(y_item[1] - y_pred_item[1]),
                    "audio_path": audio_paths[idx],
                }
                f.write(json.dumps(record) + '\n')
                idx += 1



    def get_loss(self):
        if self.hparams.task_type == "multilabel":
            return nn.BCEWithLogitsLoss()
        elif self.hparams.task_type == "multiclass":
            return nn.CrossEntropyLoss()
        else:
            raise NotImplementedError(
                f"get_loss() of {self.hparams.task_type} not implemented in {self.__class__.__name__}"
            )

    def init_metrics(self):
        """supports standard classification metrics"""
        self.all_metrics = set()

        for split in ['train', 'valid', 'test']:
            if self.hparams.task_type == 'multilabel':
                setattr(
                    self, f"{split}_ap",
                    torchmetrics.AveragePrecision(
                        task=self.hparams.task_type,
                        num_labels=self.hparams.num_outputs
                    )
                )
                self.all_metrics.add('ap')

                setattr(
                    self, f"{split}_aucroc",
                    torchmetrics.AUROC(
                        task=self.hparams.task_type,
                        num_labels=self.hparams.num_outputs
                    )
                )
                self.all_metrics.add('aucroc')

                setattr(
                    self, f"{split}_f1",
                    torchmetrics.F1Score(
                        task=self.hparams.task_type,
                        num_labels=self.hparams.num_outputs,
                        average='macro'
                    )
                )
                self.all_metrics.add('f1')

            elif self.hparams.task_type == 'multiclass':
                setattr(
                    self, f"{split}_acc",
                    torchmetrics.Accuracy(
                        task=self.hparams.task_type,
                        num_classes=self.hparams.num_outputs
                    )
                )
                self.all_metrics.add('acc')

                setattr(
                    self, f"{split}_prec",
                    torchmetrics.Precision(
                        task=self.hparams.task_type,
                        num_classes=self.hparams.num_outputs
                    )
                )
                self.all_metrics.add('prec')

            else:
                raise NotImplementedError(
                    f"init_metrics() of {self.hparams.task_type} not implemented in {self.__class__.__name__}"
                )

    @torch.no_grad()
    def update_metrics(self, split, y, y_pred):
        """update metrics during train/valid/test step"""
        y = y.int()
        if self.hparams.task_type == 'multilabel':
            y_pred = torch.sigmoid(y_pred)
        elif self.hparams.task_type == 'multiclass':
            y_pred = torch.softmax(y_pred, dim=1)
        else:
            raise NotImplementedError(
                f"compute_metrics() of {self.hparams.task_type} not implemented in {self.__class__.__name__}"
            )
        y_pred = y_pred.detach()

        if self.hparams.task_type == 'multilabel':
            getattr(self, f"{split}_ap").update(y_pred, y)
            getattr(self, f"{split}_aucroc").update(y_pred, y)
            getattr(self, f"{split}_f1").update(y_pred, y)
        elif self.hparams.task_type == 'multiclass':
            getattr(self, f"{split}_acc").update(y_pred, y)
            getattr(self, f"{split}_prec").update(y_pred, y)
        else:
            raise NotImplementedError(
                f"compute_metrics() of {self.hparams.task_type} not implemented in {self.__class__.__name__}"
            )

    @torch.no_grad()
    def log_metrics(self, split):
        """log metrics on epoch end, manually reset
        """
        if self.hparams.task_type == 'multilabel':
            self.log(
                f"{split}_ap",
                getattr(self, f"{split}_ap").compute(),
                sync_dist=True
            )
            getattr(self, f"{split}_ap").reset()
            self.log(
                f"{split}_aucroc",
                getattr(self, f"{split}_aucroc").compute(),
                sync_dist=True
            )
            getattr(self, f"{split}_aucroc").reset()
            self.log(
                f"{split}_f1",
                getattr(self, f"{split}_f1").compute(),
                sync_dist=True
            )
            getattr(self, f"{split}_f1").reset()
        elif self.hparams.task_type == 'multiclass':
            self.log(
                f"{split}_acc",
                getattr(self, f"{split}_acc").compute(),
                sync_dist=True
            )
            getattr(self, f"{split}_acc").reset()
            self.log(
                f"{split}_prec",
                getattr(self, f"{split}_prec").compute(),
                sync_dist=True
            )
            getattr(self, f"{split}_prec").reset()
        else:
            raise NotImplementedError(
                f"log_metrics() of {self.hparams.task_type} not implemented in {self.__class__.__name__}"
            )

    @torch.no_grad()
    def log_weights(self, split):
        """transformer layer weighted ensemble"""
        weights = F.softmax(self.aggregator,
                            dim=1).squeeze().detach().cpu().numpy()
        log_dict = {
            f"{split}_layer_{i+1}_weight": w.item()
            for i, w in enumerate(weights)
        }
        return log_dict

    def init_aggregator(self):
        """Initialize the aggregator for weighted sum over different layers of features
        """
        if self.hparams.layer == "all":
            # use learned weights to aggregate features
            if self.hparams.normalized_weight_sum:
                self.aggregator = nn.Parameter(
                    torch.randn((1, self.hparams.n_tranformer_layer, 1))
                )
            else:
                self.aggregator = nn.Conv1d(
                    in_channels=self.hparams.n_tranformer_layer,
                    out_channels=1,
                    kernel_size=1
                )

    def init_scatter_mean(self):
        try:
            from torch_scatter import scatter_mean
            self.scatter_mean = scatter_mean
            print(
                "[Info]: torch_scatter is installed, use cuda implementation.\n"
            )
        except ImportError:
            print(
                "[Warning]: torch_scatter is not installed, use non-cuda implementation.\n"
            )

            def scatter_mean(y_pred, index, dim=0):
                """non-cuda implementation of torch_scatter.scatter_mean.

                you can use torch_scatter.scatter_mean if you install torch_scatter
                it is used for chunk level prediction ensemble to obtain song level prediction
                """
                new_y_pred = torch.zeros(
                    (index.unique().shape[0], y_pred.shape[1]),
                    device=y_pred.device
                )
                for i in index.unique():
                    new_y_pred[i] = y_pred[index == i].mean(dim=dim)
                return new_y_pred

            self.scatter_mean = scatter_mean


class CCCLoss(nn.Module):
    """
    Computes the Concordance Correlation Coefficient (CCC) loss.
    The loss is calculated as 1 - CCC, averaged over the two target dimensions (valence and arousal).
    """
    def __init__(self, eps=1e-8):
        super(CCCLoss, self).__init__()
        self.eps = eps

    def forward(self, y_pred, y_true):
        # y_pred and y_true are expected to have shape [batch_size, 2]
        # Dimension 0: Arousal, Dimension 1: vlence

        # Calculate CCC for Valence (dim 0)
        vy_true, vy_pred = y_true[:, 1], y_pred[:, 1]
        ccc_v = self._compute_ccc(vy_pred, vy_true)

        # Calculate CCC for Arousal (dim 1)
        ay_true, ay_pred = y_true[:, 0], y_pred[:, 0]
        ccc_a = self._compute_ccc(ay_pred, ay_true)

        # The loss is 1 - CCC. We want to maximize CCC, so we minimize 1 - CCC.
        loss_v = 1 - ccc_v
        loss_a = 1 - ccc_a

        # Return the average loss of the two dimensions
        return (loss_v + loss_a) / 2

    def _compute_ccc(self, y_pred, y_true):
        """Helper to compute CCC for a single dimension."""
        mean_true = torch.mean(y_true)
        mean_pred = torch.mean(y_pred)

        var_true = torch.var(y_true, unbiased=False)
        var_pred = torch.var(y_pred, unbiased=False)

        # Using torch.mean for covariance calculation
        covariance = torch.mean((y_true - mean_true) * (y_pred - mean_pred))

        # Formula for CCC
        numerator = 2 * covariance
        denominator = var_true + var_pred + (
            mean_true - mean_pred
        )**2 + self.eps

        return numerator / denominator


class EMOProber(ProberForBertUtterCLS):
    def __init__(self, cfg=None, **kwargs):
        if cfg is None and kwargs:
            # 从 hyperparameters 构造 cfg（假设你使用的是 argparse.Namespace 或 dict）
            cfg = Namespace(**kwargs
                           ) if not isinstance(kwargs, Namespace) else kwargs
        super().__init__(cfg)
        self.mert_extractor = MertExtractor(cfg)
        zscore_path = pathlib.Path(cfg.zscore_path)
        if zscore_path.exists():
            with open(zscore_path, 'r') as f:
                self.zscore_cfg = json.load(f)
            self.arousal_mean = self.zscore_cfg["arousal_mean"]
            self.arousal_std = self.zscore_cfg["arousal_std"]
            self.valence_mean = self.zscore_cfg["valence_mean"]
            self.valence_std = self.zscore_cfg["valence_std"]
        else:
            raise FileNotFoundError(f"zscore.json not found at {zscore_path}")

    def apply_zscore(self, av_tensor):
        arousal = (av_tensor[:, 0] - self.arousal_mean) / self.arousal_std
        valence = (av_tensor[:, 1] - self.valence_mean) / self.valence_std
        return torch.stack([arousal, valence], dim=1)

    def apply_de_zscore(self, av_tensor):
        arousal = av_tensor[:, 0] * self.arousal_std + self.arousal_mean
        valence = av_tensor[:, 1] * self.valence_std + self.valence_mean
        return torch.stack([arousal, valence], dim=1)

    def get_loss(self):
        """
        Returns the loss function module based on the configuration.
        """
        if self.cfg.loss_mode == 'mse':
            print("Using MSE loss.")
            return nn.MSELoss()

        elif self.cfg.loss_mode == 'ccc':
            print("Using CCC loss.")
            return CCCLoss()

        else:
            raise ValueError(
                f"Unknown loss mode: {self.cfg.loss_mode}. Please use 'mse' or 'ccc'."
            )

    def init_metrics(self):
        self.all_metrics = set()
        for split in ['train', 'valid', 'test']:
            # r2 score
            setattr(
                self, f"{split}_r2",
                torchmetrics.R2Score(multioutput='uniform_average')
            )
            self.all_metrics.add('r2')
            setattr(self, f"{split}_arousal_r2", torchmetrics.R2Score())
            self.all_metrics.add('arousal_r2')
            setattr(self, f"{split}_valence_r2", torchmetrics.R2Score())
            self.all_metrics.add('valence_r2')

    @torch.no_grad()
    def update_metrics(self, split, y, y_pred):
        y_pred = y_pred.detach()
        getattr(self, f"{split}_r2").update(y_pred, y)
        getattr(self, f"{split}_arousal_r2").update(y_pred[:, 0], y[:, 0])
        getattr(self, f"{split}_valence_r2").update(y_pred[:, 1], y[:, 1])

    @torch.no_grad()
    def log_metrics(self, split):
        self.log(
            f"{split}_r2",
            getattr(self, f"{split}_r2").compute(),
            sync_dist=True
        )
        getattr(self, f"{split}_r2").reset()
        self.log(
            f"{split}_arousal_r2",
            getattr(self, f"{split}_arousal_r2").compute(),
            sync_dist=True
        )
        getattr(self, f"{split}_arousal_r2").reset()
        self.log(
            f"{split}_valence_r2",
            getattr(self, f"{split}_valence_r2").compute(),
            sync_dist=True
        )
        getattr(self, f"{split}_valence_r2").reset()

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        loss = self.loss(y_pred, y)
        self.log('train_loss', loss, prog_bar=True, sync_dist=True)
        opt = self.optimizers()
        lr = opt.param_groups[0]["lr"]
        self.log("lr", lr)
        self.update_metrics('train', y, y_pred)
        # 用于 on_train_epoch_end 汇总
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        x, y, index = batch
        y_pred = self(x)
        y_pred = self.scatter_mean(y_pred, index, dim=0)
        loss = self.loss(y_pred, y)
        self.log(
            'valid_loss',
            loss,
            batch_size=y.shape[0],
            prog_bar=True,
            sync_dist=True
        )
        self.update_metrics('valid', y, y_pred)
        return {"loss": loss}

    def test_step(self, batch, batch_idx):
        x, y, index, audio_ids, audio_paths = batch
        y_pred = self(
            x
        )  # x shape:[n*6,768] y shape:[n*6,2];30s对应6个5s embedding
        y_pred = self.scatter_mean(y_pred, index, dim=0)  # y shape:[n,2]
        loss = self.loss(y_pred, y)
        self.log(
            'test_loss',
            loss,
            batch_size=y.shape[0],
            prog_bar=True,
            sync_dist=True
        )
        self.update_metrics('test', y, y_pred)
        # For logging outputs later (write to file)
        result_list = []
        for idx, (y_item, y_pred_item) in enumerate(
            zip(y.tolist(), y_pred.tolist())
        ):
            record = {
                'id': audio_ids[idx],
                'y_pred': y_pred_item,
                'y': y_item,
                'd_arousal': abs(y_item[0] - y_pred_item[0]),
                'd_valence': abs(y_item[1] - y_pred_item[1]),
                "audio_path": audio_paths[idx],
            }
            result_list.append(record)
        return {"loss": loss, "records": result_list}

    def on_train_epoch_start(self):
        self.train_outputs = []

    def on_validation_epoch_start(self):
        self.valid_outputs = []

    def on_test_epoch_start(self):
        self.test_outputs = []

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.train_outputs.append(outputs)

    def on_validation_batch_end(self, outputs, batch, batch_idx):
        self.valid_outputs.append(outputs)

    def on_test_batch_end(self, outputs, batch, batch_idx):
        self.test_outputs.append(outputs)

    def on_train_epoch_end(self):
        with torch.no_grad():
            self.log_metrics('train')
            if self.hparams.layer == "all":
                if not isinstance(self.aggregator, nn.Conv1d):
                    log_dict = self.log_weights('train')
                    self.log_dict(log_dict, sync_dist=True)
        self.train_outputs.clear()

    def on_validation_epoch_end(self):
        self.log_metrics('valid')
        self.valid_outputs.clear()

    def on_test_epoch_end(self):
        self.log_metrics('test')
        if self.hparams.layer == "all":
            if not isinstance(self.aggregator, nn.Conv1d):
                log_dict = self.log_weights('test')
                self.log_dict(log_dict)
        # 合并所有 batch 的 records 并输出到文件
        output_file = pathlib.Path(
            './xps'
        ) / self.cfg.xp_name / 'inference' / 'predictions.jsonl'
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'a') as f:
            for out in self.test_outputs:
                for record in out.get("records", []):
                    f.write(json.dumps(record) + '\n')
        self.test_outputs.clear()

    def predict_from_mert_feature(
        self, x, index, de_zscore=False, scatter_mean=True
    ):
        """
        Args:
            x (torch.Tensor): 输入特征, shape [n*t, 768] 每条音频对应t条5sembedding
            index (torch.Tensor): 每个5s片段属于哪个音频, shape [n*t]，内容如[0,0,0,1,1,1...]
            de_zscore (bool): 是否将输出反归一化（zscore还原）
        
        Returns:
            y_pred: [n, 2]  # 每条clip的回归预测
            y_pred_dez (optional): 若de_zscore为True，则返回还原后的数值（[n,2]）
        """
        self.eval()
        with torch.no_grad():
            x = x.to(next(self.parameters()).device)
            if not hasattr(self, "_dbg_dev_once"):
                self._dbg_dev_once = True
                # print("[DBG] model device:", next(self.parameters()).device)
                # print("[DBG] x device:", x.device)
                # print("[DBG] x shape:", tuple(x.shape))

            y_pred = self(x)  # shape: [n*t, 2]
            if scatter_mean:
                # 对每个音频的5s片段进行平均，得到每条音频的预测
                # index: [n*t], y_pred: [n*t, 2]
                # index中每个元素表示对应的5s片段属于哪个音频
                y_pred = self.scatter_mean(
                    y_pred, index, dim=0
                )  # shape: [n, 2]

                if de_zscore:
                    # 反标准化 arousal 和 valence
                    # y_pred[:,0]: arousal, y_pred[:,1]: valence
                    arousal = y_pred[:,
                                     0] * self.arousal_std + self.arousal_mean
                    valence = y_pred[:,
                                     1] * self.valence_std + self.valence_mean
                    y_pred_dez = torch.stack([arousal, valence], dim=1)
                    return y_pred_dez
                else:
                    return y_pred
            else:
                # 如果不进行平均，直接返回每个5s片段的预测结果 [n*t, 2]=> [n, t,2] t 可以通过index中0的数量得到
                # 前提是输入音频都是等长的
                n = index.unique().shape[0]
                t = (index == 0).sum().item()
                y_pred = y_pred.view(n, t, 2)
                if de_zscore:
                    # 反标准化 arousal 和 valence
                    arousal = y_pred[:, :,
                                     0] * self.arousal_std + self.arousal_mean
                    valence = y_pred[:, :,
                                     1] * self.valence_std + self.valence_mean
                    y_pred_dez = torch.stack([arousal, valence], dim=-1)
                    return y_pred_dez
                else:
                    return y_pred

    def extract_mert_features(self, audio_paths=None, audio_tensors=None):
        features = self.mert_extractor.extract_batch(
            audio_paths=audio_paths,
            audio_tensors=audio_tensors,
            select_layer=5
        )  #[bs,seq,768]
        flatten_features, index = self.mert_extractor.collate(features)
        return flatten_features, index  #[n*seq,768] [n*seq]

    def predict(
        self,
        audio_paths=None,
        audio_tensors=None,
        de_zscore=False,
        scatter_mean=True,
        return_mert_fature=False
    ):
        """
        audio_tensors:torch.Tensor [bs,ch,sr*t]
        """
        self.eval()
        device = next(self.parameters()).device

        flatten_features, index = self.extract_mert_features(
            audio_paths=audio_paths, audio_tensors=audio_tensors
        )
        if return_mert_fature:
            return flatten_features, index
        
        y_pred = self.predict_from_mert_feature(
            flatten_features, index, de_zscore, scatter_mean
        )
        return y_pred
