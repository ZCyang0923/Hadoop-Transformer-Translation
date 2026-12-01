"""本地 Marian/OPUS-MT 中文到英文翻译器（使用 CTranslate2 推理）。"""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path

import sentencepiece as spm

from src.utils.config import load_config

LOGGER = logging.getLogger(__name__)


class OpusMTTranslator:
    """加载转换后的本地权重；不访问网络，也不把 Marian 权重当作 HF 权重。"""

    def __init__(self, config_path=None, device=None, model_path=None,
                 converted_path=None, beam_size=None, max_input_tokens=None):
        try:
            import ctranslate2
        except ImportError as exc:
            raise RuntimeError("缺少 CTranslate2，请在独立 Python 环境执行 pip install -r requirements.txt") from exc
        self._ct2 = ctranslate2
        config = load_config(config_path)
        local = config.get("local", {})
        settings = config.get("opus_mt", {})
        self.model_dir = Path(model_path or local.get("opus_model_path", ""))
        self.converted_dir = Path(converted_path or local.get("opus_converted_path", ""))
        if not str(self.model_dir) or not self.model_dir.is_dir():
            raise FileNotFoundError("OPUS-MT 本地模型目录不存在：{}".format(self.model_dir))
        if not self._ct2.contains_model(str(self.converted_dir)):
            raise FileNotFoundError(
                "未找到 CTranslate2 转换模型：{}。请先运行 python scripts/convert_opus_model.py".format(
                    self.converted_dir))

        source_spm = self.model_dir / "source.spm"
        target_spm = self.model_dir / "target.spm"
        if not source_spm.is_file() or not target_spm.is_file():
            raise FileNotFoundError("模型目录必须同时包含 source.spm 与 target.spm")
        self.source_tokenizer = spm.SentencePieceProcessor(model_file=str(source_spm))
        self.target_tokenizer = spm.SentencePieceProcessor(model_file=str(target_spm))
        self.beam_size = int(beam_size or settings.get("beam_size", 4))
        self.max_input_tokens = int(max_input_tokens or settings.get("max_input_tokens", 512))
        self.requested_device = device or settings.get("device", "auto")
        self.preferred_compute = settings.get("compute_type", "int8_float16")
        self.cpu_compute = settings.get("cpu_compute_type", "int8")
        self._lock = threading.Lock()
        self._fallback_used = False

        started = time.perf_counter()
        selected = self.requested_device
        if selected == "auto":
            selected = "cuda" if self._ct2.get_cuda_device_count() else "cpu"
        self.device = selected
        self.compute_type = self.preferred_compute if selected == "cuda" else self.cpu_compute
        try:
            self.engine = self._ct2.Translator(
                str(self.converted_dir), device=self.device, compute_type=self.compute_type)
        except RuntimeError as exc:
            if selected != "cuda" or not self._is_cuda_runtime_error(exc):
                raise
            self._switch_to_cpu(exc)
        self.compute_type = self.engine.compute_type
        self.load_seconds = time.perf_counter() - started

    @staticmethod
    def _is_cuda_runtime_error(exc):
        message = str(exc).lower()
        return any(token in message for token in ("cublas", "cuda", "cudnn", "dll"))

    def _switch_to_cpu(self, cause):
        LOGGER.warning("CTranslate2 CUDA runtime unavailable; using CPU: %s", cause)
        started = time.perf_counter()
        self.engine = self._ct2.Translator(
            str(self.converted_dir), device="cpu", compute_type=self.cpu_compute)
        cpu_load_seconds = time.perf_counter() - started
        if hasattr(self, "load_seconds"):
            self.load_seconds += cpu_load_seconds
        self.device = "cpu"
        self.compute_type = self.engine.compute_type
        self._fallback_used = True

    def _source_chunks(self, text):
        """优先按中英文句末标点分段，单个超长片段再按子词长度切分。"""
        pieces = []
        for sentence in re.split(r"(?<=[。！？!?；;])", text.strip()):
            if not sentence.strip():
                continue
            tokens = self.source_tokenizer.encode(sentence, out_type=str)
            for offset in range(0, len(tokens), self.max_input_tokens):
                pieces.append(tokens[offset:offset + self.max_input_tokens])
        return pieces

    def _run(self, token_batches):
        if not token_batches:
            return []
        with self._lock:
            try:
                results = self.engine.translate_batch(token_batches, beam_size=self.beam_size)
            except RuntimeError as exc:
                if self.device != "cuda" or not self._is_cuda_runtime_error(exc):
                    raise
                self._switch_to_cpu(exc)
                results = self.engine.translate_batch(token_batches, beam_size=self.beam_size)
        return [self.target_tokenizer.decode(result.hypotheses[0]) for result in results]

    def translate(self, text):
        if not isinstance(text, str):
            raise TypeError("待翻译内容必须是字符串")
        if not text.strip():
            return ""
        chunks = self._source_chunks(text)
        return " ".join(part.strip() for part in self._run(chunks) if part.strip())

    def translate_batch(self, texts):
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("批量输入中的每一项都必须是字符串")
        chunk_groups = [self._source_chunks(text) if text.strip() else [] for text in texts]
        flat_chunks = [chunk for group in chunk_groups for chunk in group]
        flat_results = iter(self._run(flat_chunks))
        return [" ".join(next(flat_results).strip() for _ in group if group)
                if group else "" for group in chunk_groups]
