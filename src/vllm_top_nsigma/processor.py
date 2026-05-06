"""
Top-nσ logits processor plugin for vLLM.

Top-nσ sampling filters tokens whose logits fall below:
    threshold = max(logits) - n * std(logits)

This provides a principled alternative to top-k and top-p sampling,
adapting the candidate set based on the logit distribution's shape
rather than a fixed count or cumulative probability.

Reference: https://arxiv.org/abs/2411.07641

Usage (Python):
    SamplingParams(
        temperature=0.7,
        extra_args={"nsigma": 2.0},
    )

Usage (OpenAI-compatible API):
    client.chat.completions.create(
        ...,
        extra_body={"vllm_xargs": {"nsigma": 2.0}},
    )

Server-wide default:
    TOP_NSIGMA_DEFAULT=2.0 vllm serve ...
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from vllm import SamplingParams
from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    LogitsProcessor,
    MoveDirectionality,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Environment variable for server-wide default
_ENV_DEFAULT = os.environ.get("TOP_NSIGMA_DEFAULT")
DEFAULT_NSIGMA: float | None = float(_ENV_DEFAULT) if _ENV_DEFAULT else None


class TopNSigmaLogitsProcessor(LogitsProcessor):
    """Filter tokens whose logits are below max - n*std."""

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams):
        nsigma = (
            sampling_params.extra_args
            and sampling_params.extra_args.get("nsigma")
        )
        if nsigma is not None and nsigma < 0:
            raise ValueError(f"nsigma must be non-negative, got {nsigma}")

    def __init__(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        is_pin_memory: bool,
    ) -> None:
        max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.active_count: int = 0

        # CPU-side per-request nsigma values
        self.nsigma_cpu_tensor = torch.zeros(
            (max_num_reqs,),
            dtype=torch.float32,
            device="cpu",
            pin_memory=is_pin_memory,
        )
        self.nsigma_cpu = self.nsigma_cpu_tensor.numpy()

        self.use_double_tensor = torch.device(device).type != "cpu"

        if self.use_double_tensor:
            self.nsigma_device: torch.Tensor = torch.empty(
                (max_num_reqs,), dtype=torch.float32, device=device
            )
        else:
            self.nsigma_device = self.nsigma_cpu_tensor

        # Current slice of the device tensor
        self.nsigma: torch.Tensor = self.nsigma_device[:0]

    def is_argmax_invariant(self) -> bool:
        # top-nsigma only masks tokens below the threshold,
        # so the argmax (greedy) result is never changed.
        return True

    @staticmethod
    def _get_nsigma(params: SamplingParams) -> float:
        """Extract nsigma from extra_args or use server-wide default."""
        nsigma = (
            params.extra_args and params.extra_args.get("nsigma")
        ) or DEFAULT_NSIGMA
        return float(nsigma) if nsigma is not None else 0.0

    def update_state(self, batch_update: BatchUpdate | None):
        if not batch_update:
            return

        needs_update = False
        for index, params, _, _ in batch_update.added:
            nsigma = self._get_nsigma(params)
            nsigma_before = self.nsigma_cpu[index]
            if nsigma_before != nsigma:
                needs_update = True
                self.nsigma_cpu[index] = nsigma
                if nsigma and not nsigma_before:
                    self.active_count += 1
                elif not nsigma and nsigma_before:
                    self.active_count -= 1

        if self.active_count:
            if batch_update.removed:
                needs_update = True
                for index in batch_update.removed:
                    if self.nsigma_cpu[index]:
                        self.nsigma_cpu[index] = 0
                        self.active_count -= 1

            for adx, bdx, direct in batch_update.moved:
                val_a, val_b = self.nsigma_cpu[adx], self.nsigma_cpu[bdx]
                if val_a != val_b:
                    needs_update = True
                    self.nsigma_cpu[bdx] = val_a
                    if direct == MoveDirectionality.SWAP:
                        self.nsigma_cpu[adx] = val_b
                if direct == MoveDirectionality.UNIDIRECTIONAL:
                    if val_a:
                        self.nsigma_cpu[adx] = 0
                    if val_b:
                        self.active_count -= 1

        size = batch_update.batch_size
        if self.active_count and (needs_update or self.nsigma.shape[0] != size):
            self.nsigma = self.nsigma_device[:size]
            if self.use_double_tensor:
                self.nsigma.copy_(self.nsigma_cpu_tensor[:size], non_blocking=True)
            self.nsigma.unsqueeze_(1)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.active_count:
            return logits

        # Compute per-row max and std
        maximum = logits.max(dim=-1, keepdim=True).values
        std = logits.std(dim=-1, keepdim=True)

        # threshold = max - nsigma * std
        threshold = maximum - self.nsigma * std

        # Mask tokens below threshold
        mask = logits < threshold
        logits.masked_fill_(mask, -float("inf"))
        return logits
