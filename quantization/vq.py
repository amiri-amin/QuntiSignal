# QuntiSignal
# Derived from EnCodec (Copyright (c) Meta Platforms, Inc. and affiliates) and
# lucidrains/vector-quantize-pytorch, both MIT-licensed.
# Fusion quantizer and modifications Copyright (c) 2024 Amin Amiri, MIT-licensed.
# See LICENSE and NOTICE in the project root.

# vq.py

from dataclasses import dataclass, field
import math
import typing as tp
import torch
from torch import nn
#from quantization.core_vq import HierarchicalVectorQuantization
from quantization.core_vq import FusionQuantizerAmin
# Import QuantizedResult from utils.py
from utils import QuantizedResult

#@dataclass
#class QuantizedResult:
#    quantized: torch.Tensor
#    codes: torch.Tensor
#    bandwidth: torch.Tensor  # bandwidth in kb/s used, per batch item.
#    penalty: tp.Optional[torch.Tensor] = None
#    metrics: dict = field(default_factory=dict)


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        dimension: int = 256,
        n_q: int = 8,
        bins: int = 1024,
        decay: float = 0.99,
        kmeans_init: bool = True,
        kmeans_iters: int = 50,
        threshold_ema_dead_code: int = 2,
    ):
        super().__init__()
        self.n_q = n_q
        self.dimension = dimension
        self.bins = bins
        self.decay = decay
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.threshold_ema_dead_code = threshold_ema_dead_code
        self.training = True

        self.model = FusionQuantizerAmin(
            dim=self.dimension,
            codebook_size=self.bins,
            num_levels=self.n_q,
            decay=self.decay,
            kmeans_init=self.kmeans_init,
            kmeans_iters=self.kmeans_iters,
            threshold_ema_dead_code=self.threshold_ema_dead_code,
        )

    def forward(self, x: torch.Tensor, sample_rate: int, bandwidth: tp.Optional[float] = None) -> QuantizedResult:
        bw_per_q = self.get_bandwidth_per_quantizer(sample_rate)
        n_q = self.get_num_quantizers_for_bandwidth(sample_rate, bandwidth)
        quantized, codes, commit_loss = self.model(x, sample_rate, bandwidth)
        bw = torch.tensor(n_q * bw_per_q).to(x)
        return QuantizedResult(quantized, codes, bw, penalty=torch.mean(commit_loss))

    def get_num_quantizers_for_bandwidth(self, sample_rate: int, bandwidth: tp.Optional[float] = None) -> int:
        bw_per_q = self.get_bandwidth_per_quantizer(sample_rate)
        n_q = self.n_q
        if bandwidth and bandwidth > 0.:
            n_q = int(max(1, math.floor(bandwidth / bw_per_q)))
        return n_q

    def get_bandwidth_per_quantizer(self, sample_rate: int):
        return math.log2(self.bins) * sample_rate / 1000

    def encode(self, x: torch.Tensor, sample_rate: int, bandwidth: tp.Optional[float] = None) -> torch.Tensor:
        n_q = self.get_num_quantizers_for_bandwidth(sample_rate, bandwidth)
        codes = self.model.encode(x)
        return codes

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        quantized = self.model.decode(codes)
        return quantized
