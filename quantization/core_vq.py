# QuntiSignal
# Derived from EnCodec (Copyright (c) Meta Platforms, Inc. and affiliates) and
# lucidrains/vector-quantize-pytorch, both MIT-licensed.
# Fusion quantizer and modifications Copyright (c) 2024 Amin Amiri, MIT-licensed.
# See LICENSE and NOTICE in the project root.

# core_vq.py

import typing as tp
from einops import rearrange, repeat
import torch
from torch import nn
import torch.nn.functional as F
# Import QuantizedResult from utils.py
from utils import QuantizedResult

# Utility functions

def default(val: tp.Any, d: tp.Any) -> tp.Any:
    return val if val is not None else d

def ema_inplace(moving_avg, new, decay: float):
    moving_avg.data.mul_(decay).add_(new, alpha=(1 - decay))

def laplace_smoothing(x, n_categories: int, epsilon: float = 1e-5):
    return (x + epsilon) / (x.sum() + n_categories * epsilon)

def uniform_init(*shape: int):
    t = torch.empty(shape)
    nn.init.kaiming_uniform_(t)
    return t

def sample_vectors(samples, num: int):
    num_samples, device = samples.shape[0], samples.device
    if num_samples >= num:
        indices = torch.randperm(num_samples, device=device)[:num]
    else:
        indices = torch.randint(0, num_samples, (num,), device=device)
    return samples[indices]

def kmeans(samples, num_clusters: int, num_iters: int = 10):
    dim, dtype = samples.shape[-1], samples.dtype
    means = sample_vectors(samples, num_clusters)

    for _ in range(num_iters):
        diffs = rearrange(samples, "n d -> n () d") - rearrange(
            means, "c d -> () c d"
        )
        dists = -(diffs ** 2).sum(dim=-1)

        buckets = dists.max(dim=-1).indices
        bins = torch.bincount(buckets, minlength=num_clusters)
        zero_mask = bins == 0
        bins_min_clamped = bins.masked_fill(zero_mask, 1)

        new_means = buckets.new_zeros(num_clusters, dim, dtype=dtype)
        new_means.scatter_add_(0, repeat(buckets, "n -> n d", d=dim), samples)
        new_means = new_means / bins_min_clamped[..., None]

        means = torch.where(zero_mask[..., None], means, new_means)

    return means, bins

def preprocess(x):
    x = rearrange(x, "... d -> (...) d")
    return x

def postprocess_emb(embed_ind, shape):
    return embed_ind.view(*shape[:-1])


# Euclidean Codebook for Vector Quantization

class EuclideanCodebook(nn.Module):
    def __init__(
        self,
        dim: int,
        codebook_size: int,
        kmeans_init: int = False,
        kmeans_iters: int = 10,
        decay: float = 0.99,
        epsilon: float = 1e-5,
        threshold_ema_dead_code: int = 2,
    ):
        super().__init__()
        self.decay = decay
        init_fn: tp.Union[tp.Callable[..., torch.Tensor], tp.Any] = uniform_init if not kmeans_init else torch.zeros
        embed = init_fn(codebook_size, dim)

        self.codebook_size = codebook_size
        self.kmeans_iters = kmeans_iters
        self.epsilon = epsilon
        self.threshold_ema_dead_code = threshold_ema_dead_code

        self.register_buffer("inited", torch.Tensor([not kmeans_init]))
        self.register_buffer("cluster_size", torch.zeros(codebook_size))
        self.register_buffer("embed", embed)
        self.register_buffer("embed_avg", embed.clone())
        self.training = True

    def init_embed_(self, data):
        if self.inited:
            return

        embed, cluster_size = kmeans(data, self.codebook_size, self.kmeans_iters)
        self.embed.data.copy_(embed)
        self.embed_avg.data.copy_(embed.clone())
        self.cluster_size.data.copy_(cluster_size)
        self.inited.data.copy_(torch.Tensor([True]))

    def replace_(self, samples, mask):
        modified_codebook = torch.where(
            mask[..., None], sample_vectors(samples, self.codebook_size), self.embed
        )
        self.embed.data.copy_(modified_codebook)

    def expire_codes_(self, batch_samples):
        if self.threshold_ema_dead_code == 0:
            return

        expired_codes = self.cluster_size < self.threshold_ema_dead_code
        if not torch.any(expired_codes):
            return

        batch_samples = rearrange(batch_samples, "... d -> (...) d")
        self.replace_(batch_samples, mask=expired_codes)

    def quantize(self, x):
        embed = self.embed.t()
        dist = -(
            x.pow(2).sum(1, keepdim=True)
            - 2 * x @ embed
            + embed.pow(2).sum(0, keepdim=True)
        )
        embed_ind = dist.max(dim=-1).indices
        return embed_ind

    def dequantize(self, embed_ind):
        quantize = F.embedding(embed_ind, self.embed)
        return quantize

    def encode(self, x):
        shape = x.shape
        x = preprocess(x)
        embed_ind = self.quantize(x)
        embed_ind = postprocess_emb(embed_ind, shape)
        return embed_ind

    def decode(self, embed_ind):
        quantize = self.dequantize(embed_ind)
        return quantize

    def forward(self, x):
        shape, dtype = x.shape, x.dtype
        x = preprocess(x)

        self.init_embed_(x)

        embed_ind = self.quantize(x)
        embed_onehot = F.one_hot(embed_ind, self.codebook_size).type(dtype)
        embed_ind = postprocess_emb(embed_ind, shape)
        quantize = self.dequantize(embed_ind)

        if self.training:
            self.expire_codes_(x)
            ema_inplace(self.cluster_size, embed_onehot.sum(0), self.decay)
            embed_sum = x.t() @ embed_onehot
            ema_inplace(self.embed_avg, embed_sum.t(), self.decay)
            cluster_size = (
                laplace_smoothing(self.cluster_size, self.codebook_size, self.epsilon)
                * self.cluster_size.sum()
            )
            embed_normalized = self.embed_avg / cluster_size.unsqueeze(1)
            self.embed.data.copy_(embed_normalized)

        return quantize, embed_ind


# Vector Quantization Class

class VectorQuantization(nn.Module):
    def __init__(
        self,
        dim: int,
        codebook_size: int,
        codebook_dim: tp.Optional[int] = None,
        decay: float = 0.99,
        epsilon: float = 1e-5,
        kmeans_init: bool = True,
        kmeans_iters: int = 50,
        threshold_ema_dead_code: int = 2,
        commitment_weight: float = 1.,
    ):
        super().__init__()
        _codebook_dim: int = default(codebook_dim, dim)

        requires_projection = _codebook_dim != dim
        self.project_in = (nn.Linear(dim, _codebook_dim)) if requires_projection else (nn.Identity())
        self.project_out = (nn.Linear(_codebook_dim, dim)) if requires_projection else (nn.Identity())

        self.epsilon = epsilon
        self.commitment_weight = commitment_weight

        self._codebook = EuclideanCodebook(dim=_codebook_dim, codebook_size=codebook_size,
                                           kmeans_init=kmeans_init, kmeans_iters=kmeans_iters,
                                           decay=decay, epsilon=epsilon,
                                           threshold_ema_dead_code=threshold_ema_dead_code)
        self.codebook_size = codebook_size
        self.training = True

    @property
    def codebook(self):
        return self._codebook.embed

    def encode(self, x):
        x = rearrange(x, "b d n -> b n d")
        x = self.project_in(x)
        embed_in = self._codebook.encode(x)
        return embed_in

    def decode(self, embed_ind):
        quantize = self._codebook.decode(embed_ind)
        quantize = self.project_out(quantize)
        quantize = rearrange(quantize, "b n d -> b d n")
        return quantize

    def forward(self, x):
        device = x.device
        x = rearrange(x, "b d n -> b n d")
        x = self.project_in(x)

        quantize, embed_ind = self._codebook(x)

        if self.training:
            quantize = x + (quantize - x).detach()

        loss = torch.tensor([0.0], device=device, requires_grad=self.training)

        if self.training:
            if self.commitment_weight > 0:
                commit_loss = F.mse_loss(quantize.detach(), x)
                loss = loss + commit_loss * self.commitment_weight

        quantize = self.project_out(quantize)
        quantize = rearrange(quantize, "b n d -> b d n")
        return quantize, embed_ind, loss


## Hierarchical Vector Quantization Class
#
#class HierarchicalVectorQuantization(nn.Module):
#    def __init__(
#        self,
#        dim: int,
#        codebook_size: int,
#        num_levels: int,
#        decay: float = 0.99,
#        epsilon: float = 1e-5,
#        kmeans_init: bool = True,
#        kmeans_iters: int = 10,
#        threshold_ema_dead_code: int = 2,
#    ):
#        super().__init__()
#        self.num_levels = num_levels
#        self.bins = codebook_size
#        self.levels = nn.ModuleList([
#            VectorQuantization(
#                dim=dim,
#                codebook_size=codebook_size,
#                decay=decay,
#                epsilon=epsilon,
#                kmeans_init=kmeans_init,
#                kmeans_iters=kmeans_iters,
#                threshold_ema_dead_code=threshold_ema_dead_code
#            ) for _ in range(num_levels)
#        ])
#        self.decay = decay
#        self.epsilon = epsilon
#        self.codebook_size = codebook_size
#        self.threshold_ema_dead_code = threshold_ema_dead_code
#
#    def forward(self, x: torch.Tensor, sample_rate: int = None, bandwidth: float = None) -> tp.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#        quantized_out = 0.0
#        residual = x
#
#        all_losses = []
#        all_indices = []
#
#        for level in self.levels:
#            quantized, indices, loss = level(residual)
#            residual = residual - quantized
#            quantized_out = quantized_out + quantized
#
#            all_indices.append(indices)
#            all_losses.append(loss)
#
#        out_losses, out_indices = map(torch.stack, (all_losses, all_indices))
#        penalty = out_losses.mean()
#        bandwidth_tensor = torch.tensor([bandwidth] * x.size(0)) if bandwidth is not None else torch.zeros(x.size(0))
#        return QuantizedResult(quantized_out, out_indices, bandwidth_tensor, penalty)
#
#    def encode(self, x: torch.Tensor) -> torch.Tensor:
#        residual = x
#        all_indices = []
#
#        for level in self.levels:
#            indices = level.encode(residual)
#            quantized = level.decode(indices)
#            residual = residual - quantized
#            all_indices.append(indices)
#
#        out_indices = torch.stack(all_indices)
#        return out_indices
#
#    def decode(self, indices: torch.Tensor) -> torch.Tensor:
#        quantized_out = torch.tensor(0.0, device=indices.device)
#
#        for i, level_indices in enumerate(indices):
#            level = self.levels[i]
#            quantized = level.decode(level_indices)
#            quantized_out = quantized_out + quantized
#
#        return quantized_out
#
class FusionQuantizerAmin(nn.Module):
    def __init__(
        self,
        dim: int,
        codebook_size: int,
        num_levels: int,
        decay: float = 0.99,
        epsilon: float = 1e-5,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        threshold_ema_dead_code: int = 2,
    ):
        super().__init__()
        self.num_levels = num_levels
        self.bins = codebook_size
        self.levels_R = nn.ModuleList([
            VectorQuantization(
                dim=dim,
                codebook_size=codebook_size,
                decay=decay,
                epsilon=epsilon,
                kmeans_init=kmeans_init,
                kmeans_iters=kmeans_iters,
                threshold_ema_dead_code=threshold_ema_dead_code
            ) for _ in range(num_levels)
        ])
        self.levels_H = nn.ModuleList([
            VectorQuantization(
                dim=dim,
                codebook_size=codebook_size,
                decay=decay,
                epsilon=epsilon,
                kmeans_init=kmeans_init,
                kmeans_iters=kmeans_iters,
                threshold_ema_dead_code=threshold_ema_dead_code
            ) for _ in range(num_levels)
        ])
        self.decay = decay
        self.epsilon = epsilon
        self.codebook_size = codebook_size
        self.threshold_ema_dead_code = threshold_ema_dead_code


    def forward(self, emb):
        quantized_out = 0.0
        residual_R = emb
        residual_H = emb
    
        all_losses = []
        all_indices = []
    
        for level in range(self.num_levels):
            # Quantization for residual and hierarchical
            quantized_R, indices_R, loss_R = self.levels_R[level](residual_R)
            quantized_H, indices_H, loss_H = self.levels_H[level](residual_H)
    
            # Update residuals
            residual_R = residual_R - quantized_R
    
            # Fuse both hierarchical and residual methods
            quantized_out += (quantized_R + quantized_H) / 2
    
            # Collect indices and losses
            all_indices.append((indices_R, indices_H))
            all_losses.append((loss_R + loss_H) / 2)
    
        # Stack results
        all_indices_R, all_indices_H = zip(*all_indices)
        out_indices_R = torch.stack(all_indices_R)
        out_indices_H = torch.stack(all_indices_H)
        out_losses = torch.stack(all_losses)
    
        # Ensure penalty is not None
        penalty = out_losses.mean() if out_losses is not None else torch.tensor(0.0, device=emb.device)
    
        print(f"Penalty after all levels: {penalty}")
        print(f"Final quantized output shape: {quantized_out.shape}")
    
        # Return QuantizedResult with the computed penalty
        return QuantizedResult(quantized=quantized_out, codes=(out_indices_R, out_indices_H), bandwidth=torch.tensor(0.0, device=emb.device), penalty=penalty)








    def encode(self, x: torch.Tensor) -> torch.Tensor:
        residual_R = x
        residual_H = x
        all_indices = []

        for level in range(self.num_levels):
            # Residual encode
            indices_R = self.levels_R[level].encode(residual_R)
            quantized_R = self.levels_R[level].decode(indices_R)
            residual_R -= quantized_R

            # Hierarchical encode
            indices_H = self.levels_H[level].encode(residual_H)

            all_indices.append((indices_R, indices_H))

        out_indices = torch.stack(all_indices)
        return out_indices

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        quantized_out = torch.tensor(0.0, device=indices.device)

        for i, (level_indices_R, level_indices_H) in enumerate(indices):
            # Decode residual and hierarchical
            quantized_R = self.levels_R[i].decode(level_indices_R)
            quantized_H = self.levels_H[i].decode(level_indices_H)

            # Fuse both hierarchical and residual decoded results
            quantized_out += (quantized_R + quantized_H) / 2

        return quantized_out
