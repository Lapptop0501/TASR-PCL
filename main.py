import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime
import logging
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from box import Box
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.common import set_seed
from src.model import TASRPCLModel
from src.preprocess import DataProcessor


def str2bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


class ModelEma:
    def __init__(self, model, decay):
        self.decay = float(decay)
        self.shadow = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }

    def update(self, model):
        for name, tensor in model.state_dict().items():
            source = tensor.detach().cpu()
            if name not in self.shadow:
                self.shadow[name] = source.clone()
                continue
            if source.dtype.is_floating_point:
                self.shadow[name].mul_(self.decay).add_(source, alpha=1.0 - self.decay)
            else:
                self.shadow[name].copy_(source)

    def state_dict(self):
        return {
            name: tensor.clone()
            for name, tensor in self.shadow.items()
        }

    def load_state_dict(self, state_dict):
        self.shadow = {
            name: tensor.detach().cpu().clone()
            for name, tensor in state_dict.items()
        }

    @contextmanager
    def apply_to(self, model):
        backup = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }
        model.load_state_dict(self.shadow, strict=True)
        try:
            yield
        finally:
            model.load_state_dict(backup, strict=True)


class Main:
    def __init__(self, args):
        with open("src/config.yaml", "r", encoding="utf-8") as file:
            config = Box(yaml.load(file, Loader=yaml.FullLoader))
        for key, value in vars(args).items():
            setattr(config, key, value)
        self.config = config

        self.formatted_time = config.time or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.log_dir = f"./result/{self.config.model_type}_{self.formatted_time}/log/"
        self.pred_dir = f"./result/{self.config.model_type}_{self.formatted_time}/pred/"
        self.save_dir = f"./result/{self.config.model_type}_{self.formatted_time}/save/"
        self.pred_file = self.pred_dir + f"{self.config.seed}.csv"
        self.best_model_file = self.save_dir + "best_model.pth"
        self.best_checkpoint_file = self.save_dir + "best_checkpoint.pth"
        self.last_checkpoint_file = self.save_dir + "last_checkpoint.pth"

        for directory in [self.log_dir, self.pred_dir, self.save_dir]:
            os.makedirs(directory, exist_ok=True)

        logging.basicConfig(
            filename=self.log_dir + f"{self.config.seed}.log",
            filemode="w",
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
        )
        set_seed(self.config.seed)
        self.config.device = torch.device(
            f"cuda:{self.config.cuda_index}" if torch.cuda.is_available() else "cpu"
        )
        self.start_epoch = 0
        self.best_epoch = 0
        self.best_dev_f1 = 0.0
        self.best_test_macro_f1 = 0.0
        self.ema = None

    def train_iter(self):
        self.model.train()
        running_loss = 0.0
        for data in tqdm(self.trainLoader):
            loss, _, _ = self.model(**data)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.optimizer.step()
            self.scheduler.step()
            if self.ema is not None:
                self.ema.update(self.model)
            self.model.zero_grad()
            running_loss += loss.item()
        return running_loss / len(self.trainLoader)

    def evaluate_iter(self, data_loader=None, mode=None):
        val_loss = 0.0
        seq_preds = []
        seq_trues = []
        doc_id_lst = []
        if mode == "dev":
            data_loader = self.devLoader
        elif mode == "test":
            data_loader = self.testLoader

        ema_context = self.ema.apply_to(self.model) if self.ema is not None else nullcontext()
        with ema_context:
            self.model.eval()
            with torch.no_grad():
                for data in tqdm(data_loader):
                    loss, seq_output, labels = self.model(**data)
                    val_loss += loss.item()
                    seq_output = seq_output.detach().cpu().numpy()
                    seq_output = np.argmax(seq_output, -1)
                    labels = labels.detach().cpu().numpy().reshape(-1)
                    seq_preds.extend(seq_output)
                    seq_trues.extend(labels)
                    doc_id_lst.extend(data["doc_id"])
        val_loss /= len(data_loader)
        macro_f1, favor, against, neutral, f1_avg, acc = self.get_metrices(seq_trues, seq_preds)
        if mode == "test":
            pd.DataFrame({"doc_id": doc_id_lst, "true": seq_trues, "pred": seq_preds}).to_csv(
                self.pred_file,
                index=False,
            )
        return macro_f1, val_loss, favor, against, neutral, f1_avg, acc

    def train(self):
        for epoch in range(self.start_epoch, self.config.epoch_size):
            train_loss = self.train_iter()
            dev_macro_f1, dev_loss, *_ = self.evaluate_iter(mode="dev")
            logging.info(
                f"Epoch {epoch + 1}, Train Loss: {train_loss:.2f}, "
                f"Val Loss: {dev_loss:.2f}, Val Macro F1: {100 * dev_macro_f1:.2f}"
            )
            improved = dev_macro_f1 >= self.best_dev_f1
            if improved:
                self.best_dev_f1 = dev_macro_f1
                test_macro_f1, test_loss, *_ = self.evaluate_iter(mode="test")
                logging.info(f"Test Loss: {test_loss:.2f}, Test Macro F1: {100 * test_macro_f1:.2f}")
                self.best_epoch = epoch + 1
                self.best_test_macro_f1 = test_macro_f1
                torch.save(self._state_dict_for_eval(), self.best_model_file)
                torch.save(self.build_checkpoint(epoch + 1, eval_checkpoint=True), self.best_checkpoint_file)
            self.save_last_checkpoint(epoch + 1)
        logging.info(
            f"Best epoch: {self.best_epoch}, Best dev macro F1: {100 * self.best_dev_f1:.2f}, "
            f"Best test macro F1: {100 * self.best_test_macro_f1:.2f}"
        )

    def load_param(self):
        param_optimizer = list(self.model.named_parameters())
        no_decay = ["bias", "LayerNorm.weight"]
        bert_lr = float(self.config.bert_lr)
        other_lr = float(self.config.other_lr)
        scheduler_epoch_size = int(getattr(self.config, "scheduler_epoch_size", self.config.epoch_size))
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in param_optimizer if "bert" in n and not any(nd in n for nd in no_decay)],
                "weight_decay": float(self.config.weight_decay),
                "lr": bert_lr,
            },
            {
                "params": [p for n, p in param_optimizer if "bert" in n and any(nd in n for nd in no_decay)],
                "weight_decay": 0,
                "lr": bert_lr,
            },
            {
                "params": [p for n, p in param_optimizer if "bert" not in n and not any(nd in n for nd in no_decay)],
                "weight_decay": float(self.config.weight_decay),
                "lr": other_lr,
            },
            {
                "params": [p for n, p in param_optimizer if "bert" not in n and any(nd in n for nd in no_decay)],
                "weight_decay": 0,
                "lr": other_lr,
            },
        ]
        self.optimizer = AdamW(optimizer_grouped_parameters, eps=float(self.config.adam_epsilon))
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=scheduler_epoch_size * len(self.trainLoader),
        )
        logging.info(
            f"Train epochs: {self.config.epoch_size}, Scheduler epochs: {scheduler_epoch_size}, "
            f"Steps per epoch: {len(self.trainLoader)}"
        )

    def _state_dict_for_eval(self):
        if self.ema is None:
            return {
                name: tensor.detach().cpu().clone()
                for name, tensor in self.model.state_dict().items()
            }
        return self.ema.state_dict()

    def build_checkpoint(self, epoch, eval_checkpoint=False):
        return {
            "epoch": epoch,
            "best_epoch": self.best_epoch,
            "best_dev_f1": self.best_dev_f1,
            "best_test_macro_f1": self.best_test_macro_f1,
            "model_state_dict": self._state_dict_for_eval() if eval_checkpoint else {
                name: tensor.detach().cpu().clone()
                for name, tensor in self.model.state_dict().items()
            },
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "ema_shadow": self.ema.state_dict() if self.ema is not None else None,
        }

    def save_last_checkpoint(self, epoch):
        torch.save(self.build_checkpoint(epoch), self.last_checkpoint_file)

    def load_checkpoint_if_needed(self):
        resume_ckpt = getattr(self.config, "resume_ckpt", "")
        if not resume_ckpt:
            return
        checkpoint = torch.load(resume_ckpt, map_location=self.config.device, weights_only=False)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            if "optimizer_state_dict" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "scheduler_state_dict" in checkpoint:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            self.start_epoch = int(checkpoint.get("epoch", 0))
            self.best_epoch = int(checkpoint.get("best_epoch", 0))
            self.best_dev_f1 = float(checkpoint.get("best_dev_f1", 0.0))
            self.best_test_macro_f1 = float(checkpoint.get("best_test_macro_f1", 0.0))
            if self.ema is not None and checkpoint.get("ema_shadow") is not None:
                self.ema.load_state_dict(checkpoint["ema_shadow"])
            logging.info(
                f"Resumed from checkpoint: {resume_ckpt}, start_epoch={self.start_epoch}, "
                f"best_epoch={self.best_epoch}, best_dev_f1={100 * self.best_dev_f1:.2f}"
            )
        else:
            self.model.load_state_dict(checkpoint)
            logging.info(f"Loaded model weights only from: {resume_ckpt}")

    def get_metrices(self, trues, preds):
        f1_macro = f1_score(y_true=trues, y_pred=preds, average="macro")
        f1_per_class = f1_score(y_true=trues, y_pred=preds, average=None)
        favor = f1_per_class[0]
        against = f1_per_class[1]
        neutral = f1_per_class[2]
        f1_avg = (favor + against) / 2
        accuracy = accuracy_score(y_true=trues, y_pred=preds)
        return f1_macro, favor, against, neutral, f1_avg, accuracy

    def forward(self):
        self.trainLoader, self.devLoader, self.testLoader = DataProcessor(self.config).get_data()
        self.model = TASRPCLModel(self.config).to(self.config.device)
        self.load_param()
        if bool(getattr(self.config, "ema_enabled", False)):
            self.ema = ModelEma(self.model, decay=float(getattr(self.config, "ema_decay", 0.999)))
        self.load_checkpoint_if_needed()
        logging.info("Start training...")
        self.train()
        logging.info("End training...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bert_lr", type=float, default=1e-5)
    parser.add_argument("--other_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--hidden_size", type=int, default=768)
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--epoch_size", type=int, default=20)
    parser.add_argument("--scheduler_epoch_size", type=int, default=20)
    parser.add_argument("--batchsize", type=int, default=16)
    parser.add_argument("--pcl_alpha", type=float, default=1.0)
    parser.add_argument("--pcl_temperature", type=float, default=0.1)
    parser.add_argument("--pcl_loss_scale", type=float, default=1.0)
    parser.add_argument("--cuda_index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--debug", type=str2bool, default=False)
    parser.add_argument("--time", type=str, default="")
    parser.add_argument("--gru_layer", type=int, default=1)
    parser.add_argument("--gru_hidden", type=int, default=768)
    parser.add_argument("--model_type", type=str, default="TASR-PCL")
    parser.add_argument("--plm", type=str, default="roberta")
    parser.add_argument("--bert_dir", type=str, default="hfl/chinese-roberta-wwm-ext")
    parser.add_argument("--resume_ckpt", type=str, default="")
    parser.add_argument("--enable_probe", type=str2bool, default=False)
    parser.add_argument("--ema_enabled", type=str2bool, default=True)
    parser.add_argument("--ema_decay", type=float, default=0.9)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--tcbae_score_mode", type=str, default="tri_linear")
    parser.add_argument("--tcbae_use_c2q", type=str2bool, default=True)
    parser.add_argument("--tcbae_use_q2c", type=str2bool, default=False)
    parser.add_argument("--tcbae_dropout", type=float, default=0.1)
    parser.add_argument("--tcbae_residual_alpha", type=float, default=0.45)
    parser.add_argument("--tcbae_readout_mode", type=str, default="mean_pool")
    parser.add_argument("--tcbae_mask_token_id", type=int, default=103)
    parser.add_argument("--srte_window_past", type=int, default=2)
    parser.add_argument("--srte_window_future", type=int, default=1)
    parser.add_argument("--srte_layers", type=int, default=2)
    parser.add_argument("--srte_num_bases", type=int, default=4)
    parser.add_argument("--srte_dropout", type=float, default=0.1)
    parser.add_argument("--srte_residual_alpha", type=float, default=0.5)
    parser.add_argument("--srte_max_speakers", type=int, default=6)
    parser.add_argument("--srte_density_target", type=float, default=0.82)
    parser.add_argument("--srte_min_window", type=int, default=1)
    parser.add_argument("--srte_distance_decay", type=float, default=0.8)
    parser.add_argument("--srte_edge_dropout", type=float, default=0.0)
    parser.add_argument("--acsr_attention_channels", type=int, default=128)
    parser.add_argument("--acsr_global_context", type=str2bool, default=False)
    parser.add_argument("--acsr_residual_alpha", type=float, default=0.38)
    parser.add_argument("--acsr_dropout", type=float, default=0.0)
    parser.add_argument("--acsr_suffix_len", type=int, default=2)
    parser.add_argument("--acsr_use_anchor_query", type=str2bool, default=True)
    parser.add_argument("--acsr_gate_bias", type=float, default=-1.6)
    parser.add_argument("--acsr_std_weight", type=float, default=1.0)
    parser.add_argument("--acsr_use_dual_span", type=str2bool, default=False)
    parser.add_argument("--acsr_context_gate_bias", type=float, default=1.0)
    parser.add_argument("--acsr_recency_bias_scale", type=float, default=0.25)
    parser.add_argument("--acsr_use_adaptive_recency", type=str2bool, default=True)
    parser.add_argument("--acsr_recency_gate_bias", type=float, default=0.1)
    parser.add_argument("--acsr_attention_temperature", type=float, default=1.0)
    parser.add_argument("--acsr_use_adaptive_temperature", type=str2bool, default=False)
    parser.add_argument("--acsr_temperature_min", type=float, default=0.7)
    parser.add_argument("--acsr_temperature_max", type=float, default=1.3)
    parser.add_argument("--acsr_temperature_gate_bias", type=float, default=0.0)
    parser.add_argument("--acsr_length_gate_power", type=float, default=0.6)
    args = parser.parse_args()
    Main(args).forward()
