"""Teacher-forcing Transformer 训练入口，支持双向独立训练和断点恢复。"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.model.transformer import Transformer, TransformerConfig
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.dataset import (ParallelTokenDataset, StreamingParallelTokenDataset,
                                  collate_parallel)
from src.utils.config import load_config


def choose_batch_size(requested: int, max_memory_gb: float, device: torch.device) -> int:
    """按可用 CUDA 显存保守缩小 batch；CPU 使用指定值。"""
    if device.type != "cuda":
        return requested
    free_bytes, _ = torch.cuda.mem_get_info(device)
    budget = min(free_bytes, int(max_memory_gb * 1024 ** 3))
    if budget < 1.5 * 1024 ** 3:
        return max(1, min(requested, 2))
    if budget < 2.5 * 1024 ** 3:
        return max(1, min(requested, 4))
    return requested


def _run_epoch(model, loader, optimizer, scaler, device, pad_id, accumulation, train):
    model.train(train)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, reduction="sum")
    total_loss = total_tokens = 0
    if train:
        optimizer.zero_grad(set_to_none=True)
    for step, (_, source, target) in enumerate(loader, start=1):
        source, target = source.to(device), target.to(device)
        target_in, target_out = target[:, :-1], target[:, 1:]
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(source, target_in)
            loss_sum = criterion(logits.reshape(-1, logits.size(-1)), target_out.reshape(-1))
            token_count = target_out.ne(pad_id).sum()
            loss = loss_sum / token_count.clamp_min(1)
        if train:
            scaler.scale(loss / accumulation).backward()
            if step % accumulation == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss_sum.detach())
        total_tokens += int(token_count.detach())
    return total_loss / max(total_tokens, 1)


def train(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    batch_size = choose_batch_size(args.batch_size, args.max_memory_gb, device)
    logging.info("device=%s batch_size=%d accumulation=%d", device, batch_size, args.accumulation)
    if device.type == "cuda":
        logging.info("gpu=%s free_memory_mb=%.1f", torch.cuda.get_device_name(device),
                     torch.cuda.mem_get_info(device)[0] / 1024 ** 2)

    train_path = args.data_dir / "train.jsonl"
    validation_path = args.data_dir / "validation.jsonl"
    train_cls = (StreamingParallelTokenDataset if train_path.stat().st_size > 50 * 1024 ** 2
                 else ParallelTokenDataset)
    validation_cls = (StreamingParallelTokenDataset if validation_path.stat().st_size > 50 * 1024 ** 2
                      else ParallelTokenDataset)
    train_set = (train_cls(train_path, args.direction, seed=args.seed)
                 if train_cls is StreamingParallelTokenDataset else train_cls(train_path, args.direction))
    validation_set = (validation_cls(validation_path, args.direction, seed=args.seed)
                      if validation_cls is StreamingParallelTokenDataset else
                      validation_cls(validation_path, args.direction))
    collate = lambda batch: collate_parallel(batch, args.pad_id, args.max_length)
    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=not isinstance(train_set, StreamingParallelTokenDataset),
                              collate_fn=collate, num_workers=0)
    validation_loader = DataLoader(validation_set, batch_size=batch_size, shuffle=False,
                                   collate_fn=collate, num_workers=0)

    config = TransformerConfig(vocab_size=args.vocab_size, d_model=args.d_model,
        num_heads=args.num_heads, encoder_layers=args.encoder_layers,
        decoder_layers=args.decoder_layers, d_ff=args.d_ff, dropout=args.dropout,
        max_length=args.max_length, pad_id=args.pad_id)
    model = Transformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                           factor=0.5, patience=1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_loss, stale_epochs = 1, math.inf, 0
    if args.resume:
        saved = load_checkpoint(args.resume, model, optimizer, map_location=device)
        start_epoch = saved["epoch"] + 1
        best_loss = saved["best_validation_loss"]
        logging.info("resumed checkpoint=%s next_epoch=%d", args.resume, start_epoch)

    output_dir = args.output_dir / args.direction.replace("-", "_")
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training.jsonl"
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_loss = _run_epoch(model, train_loader, optimizer, scaler, device,
                                args.pad_id, args.accumulation, True)
        validation_loss = _run_epoch(model, validation_loader, optimizer, scaler,
                                     device, args.pad_id, args.accumulation, False)
        scheduler.step(validation_loss)
        elapsed = time.perf_counter() - started
        record = {"epoch": epoch, "train_loss": train_loss,
                  "validation_loss": validation_loss, "seconds": round(elapsed, 2),
                  "learning_rate": optimizer.param_groups[0]["lr"],
                  "gpu_peak_memory_mb": round(torch.cuda.max_memory_allocated(device) / 1024 ** 2, 2)
                  if device.type == "cuda" else None}
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        logging.info("epoch=%d train_loss=%.4f val_loss=%.4f seconds=%.1f",
                     epoch, train_loss, validation_loss, elapsed)
        save_checkpoint(output_dir / "last.pt", model, optimizer, epoch, best_loss,
                        config.to_dict(), record)
        if validation_loss < best_loss:
            best_loss, stale_epochs = validation_loss, 0
            save_checkpoint(output_dir / "best.pt", model, optimizer, epoch,
                            best_loss, config.to_dict(), record)
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            logging.info("early stopping after %d epochs without validation improvement", stale_epochs)
            break
    return model


def build_parser(config_path=None):
    project_root = Path(__file__).resolve().parents[2]
    if config_path is None:
        config_path = project_root / "config/config.yaml"
        if not config_path.exists():
            config_path = project_root / "config/config.example.yaml"
    config = load_config(config_path)
    training = config.get("training", {})
    model = config.get("model", {})
    gpu = config.get("gpu", {})
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=config_path)
    parser.add_argument("--direction", choices=("en-zh", "zh-en"), required=True)
    parser.add_argument("--data-dir", type=Path, default=project_root / "data/tokenized")
    parser.add_argument("--output-dir", type=Path, default=project_root / "models/checkpoints")
    parser.add_argument("--device", default=gpu.get("device", "auto"))
    parser.add_argument("--vocab-size", type=int, default=model.get("vocab_size", 8000))
    parser.add_argument("--d-model", type=int, default=model.get("d_model", 256))
    parser.add_argument("--num-heads", type=int, default=model.get("num_heads", 4))
    parser.add_argument("--encoder-layers", type=int, default=model.get("encoder_layers", 3))
    parser.add_argument("--decoder-layers", type=int, default=model.get("decoder_layers", 3))
    parser.add_argument("--d-ff", type=int, default=model.get("d_ff", 512))
    parser.add_argument("--dropout", type=float, default=model.get("dropout", 0.1))
    parser.add_argument("--max-length", type=int, default=model.get("max_length", 128))
    parser.add_argument("--pad-id", type=int, default=model.get("pad_id", 0))
    parser.add_argument("--batch-size", type=int, default=training.get("batch_size", 8))
    parser.add_argument("--accumulation", type=int, default=training.get("gradient_accumulation_steps", 2))
    parser.add_argument("--epochs", type=int, default=training.get("epochs", 20))
    parser.add_argument("--learning-rate", type=float, default=training.get("learning_rate", 3e-4))
    parser.add_argument("--weight-decay", type=float, default=training.get("weight_decay", 1e-4))
    parser.add_argument("--patience", type=int, default=training.get("patience", 5))
    parser.add_argument("--max-memory-gb", type=float, default=gpu.get("max_memory_gb", 3.5))
    parser.add_argument("--seed", type=int, default=config.get("data", {}).get("random_seed", 42))
    parser.add_argument("--resume", type=Path)
    return parser


if __name__ == "__main__":
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    config_arg, _ = config_parser.parse_known_args()
    train(build_parser(config_arg.config).parse_args())
