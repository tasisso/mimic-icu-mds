"""Window encoder and bag classifier: basic_conv1d CNN -> EarlyFusionEncoder (one window) -> BagClassifier (a bag of windows)."""
__all__ = ['AdaptiveConcatPool1d', 'Flatten', 'basic_conv1d', 'EarlyFusionEncoder', 'BagHead', 'BagClassifier']

import torch
import torch.nn as nn

ACTIVATIONS = {'relu': nn.ReLU, 'elu': nn.ELU, 'gelu': nn.GELU, 'prelu': nn.PReLU, 'none': None}


class Flatten(nn.Module):
    """(B, C, L) -> (B, C * L)."""

    def forward(self, x):
        """(B, C, L) -> (B, C * L)."""
        return x.flatten(1)


class AdaptiveConcatPool1d(nn.Module):
    """Concatenates AdaptiveMaxPool1d and AdaptiveAvgPool1d over the length: (B, C, L) -> (B, 2 * C, size)."""
    def __init__(self, size=1):
        """size: output length of both pools."""
        super().__init__()
        self.mp, self.ap = nn.AdaptiveMaxPool1d(size), nn.AdaptiveAvgPool1d(size)

    def forward(self, x):
        """(B, C, L) -> (B, 2 * C, size)."""
        return torch.cat([self.mp(x), self.ap(x)], 1)


def _per_layer(value, n, name):
    """Broadcast a scalar to n layers, or check that a sequence has one entry per layer."""
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f"{name} has {len(value)} entries for {n} layers")
        return list(value)
    return [value] * n


def _conv1d(in_planes, out_planes, kernel_size=3, stride=1, dilation=1, act='relu', bn=True, drop_p=0.):
    """(dropout) -> conv -> (batchnorm) -> (activation); 'same'-style padding before striding."""
    layers = []
    if drop_p > 0:
        layers.append(nn.Dropout(drop_p))
    layers.append(nn.Conv1d(in_planes, out_planes, kernel_size, stride=stride,
                            padding=dilation * (kernel_size - 1) // 2, dilation=dilation, bias=not bn))
    if bn:
        layers.append(nn.BatchNorm1d(out_planes))
    if act not in ACTIVATIONS:
        raise ValueError(f"act must be one of {list(ACTIVATIONS)}, got {act!r}")
    if ACTIVATIONS[act] is not None:
        layers.append(ACTIVATIONS[act]())
    return nn.Sequential(*layers)


class basic_conv1d(nn.Sequential):
    """Stack of conv blocks, one per entry of `filters`; (B, input_channels, T) -> (B, filters[-1], T').

    filters:      output channels of each block.
    kernel_size, stride, dilation: int or one value per block.
    pool:         max-pool size after each block, int or per block; 0 = no pooling in that block.
    pool_stride:  int or per block; None = same as pool (non-overlapping).
    drop_p:       dropout before every block except the first.
    pool_output:  append AdaptiveConcatPool1d + Flatten -> (B, 2 * filters[-1]).
    """

    def __init__(self, filters=(16, 32, 32, 64, 64), kernel_size=5, stride=1, dilation=1, pool=0, pool_stride=None,
                 input_channels=2, act='relu', bn=True, drop_p=0., pool_output=False):
        """Build the blocks (arguments: see the class docstring)."""
        n = len(filters)
        kernel_size, stride, dilation = (_per_layer(v, n, k) for v, k in
                                         ((kernel_size, 'kernel_size'), (stride, 'stride'), (dilation, 'dilation')))
        pool = _per_layer(pool, n, 'pool')
        pool_stride = _per_layer(pool_stride, n, 'pool_stride')
        blocks = []
        for i in range(n):
            block = [_conv1d(input_channels if i == 0 else filters[i - 1], filters[i], kernel_size[i], stride[i],
                             dilation[i], act, bn, 0. if i == 0 else drop_p)]
            if pool[i] > 0:
                block.append(nn.MaxPool1d(pool[i], stride=pool_stride[i] or pool[i], padding=(pool[i] - 1) // 2))
            blocks.append(nn.Sequential(*block))
        if pool_output:
            blocks.append(nn.Sequential(AdaptiveConcatPool1d(), Flatten()))
        super().__init__(*blocks)
        self.out_channels = 2 * filters[-1] if pool_output else filters[-1]


class EarlyFusionEncoder(nn.Module):
    """One CNN over all channels stacked, so it can see timing between channels (e.g. pulse arrival time).

    Input to the CNN is (B, 2 * C, T): for every channel [normalized signal, valid mask]. A channel that is not present
    (absent, or hidden by modality dropout) is zeroed in both, so its mask channel is 0 everywhere and the CNN can tell
    "no ABP" from "ABP at its mean". The presence vector is also concatenated to the pooled features before the MLP.
    forward(x, present) -> (B, fusion_dim).

    channels: input channels, in order (main.py passes the config's data.channels).
    drop_probs: {channel: chance it is hidden in a training window} (main.py passes the config's model.drop_probs); a
        channel it does not list is never hidden.
    """

    def __init__(self, channels=('PLETH', 'II', 'ABP'), fusion_dim=128, drop_probs={'PLETH': 0.1, 'II': 0.1, 'ABP': 0.3},
                 dropout=0.2, filters=(32, 64, 64, 128, 128), kernel_size=(15, 5, 5, 5, 5), stride=(4, 1, 1, 1, 1),
                 pool=(0, 2, 2, 2, 2), **conv_kwargs):
        """filters, kernel_size, stride, pool, conv_kwargs: the CNN (basic_conv1d); fusion_dim: output size;
        dropout: inside the fusion MLP. channels, drop_probs: see the class docstring.
        """
        super().__init__()
        self.channels = tuple(channels)
        self.register_buffer('drop_probs', torch.tensor([float(drop_probs.get(c, 0.0)) for c in self.channels]))
        n_ch = len(self.channels)
        self.features = basic_conv1d(filters, kernel_size=kernel_size, stride=stride, pool=pool, input_channels=2 * n_ch,
                                     pool_output=True, **conv_kwargs)
        self.fusion = nn.Sequential(
            nn.Linear(self.features.out_channels + n_ch, fusion_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
        )
        self.fusion_dim = fusion_dim

    def modality_dropout(self, present):
        """Randomly hide present channels, but always keep at least one of the channels that were present."""
        keep = present & (torch.rand(present.shape, device=present.device) >= self.drop_probs)
        emptied = present.any(1) & ~keep.any(1)
        if emptied.any():
            pick = (present.float() * torch.rand(present.shape, device=present.device)).argmax(1)
            keep[emptied] = torch.nn.functional.one_hot(pick[emptied], present.shape[1]).bool()
        return keep

    def forward(self, x, present):
        """x: (B, C, T) z-scored, NaN where missing. present: (B, C) bool, the channels usable in each window (the dataset's 'present')."""
        mask = torch.isfinite(x)
        xn = torch.where(mask, x, torch.zeros_like(x))
        if self.training:
            present = self.modality_dropout(present)
        keep = present.unsqueeze(-1)                                   # (B, C, 1)
        inp = torch.cat([xn * keep, mask.float() * keep], dim=1)       # (B, 2C, T)
        return self.fusion(torch.cat([self.features(inp), present.float()], dim=-1))


class BagHead(nn.Module):
    """Classification head shared by all tasks: a bag of window embeddings -> one logit per label.

        (B, K, D) embeddings -> LayerNorm -> pooling over the real windows (mask) -> MLP -> (B, n_labels)

    pooling: 'attention' = softmax-weighted sum, the weights from a small tanh MLP on each window's embedding; 'mean' = mean of the real windows.
    A task only differs in its number of labels and in how bags are formed (dataset/dataset.py), not in the head.
    """

    def __init__(self, n_labels, emb_dim, pooling='attention', attn_dim=64, hidden=64, dropout=0.3):
        """n_labels: number of outputs; emb_dim: size of a window embedding; attn_dim: hidden size of the attention MLP;
        hidden, dropout: the output MLP.
        """
        super().__init__()
        if pooling not in ('attention', 'mean'):
            raise ValueError(f"pooling must be 'attention' or 'mean', got {pooling!r}")
        self.pooling = pooling
        self.norm = nn.LayerNorm(emb_dim)
        self.attn = (nn.Sequential(nn.Linear(emb_dim, attn_dim), nn.Tanh(), nn.Linear(attn_dim, 1))
                     if pooling == 'attention' else None)
        self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(emb_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_labels))

    def forward(self, emb, mask):
        """emb: (B, K, D) window embeddings, zero for padding; mask: (B, K) bool, True for real windows."""
        h = self.norm(emb)
        if self.pooling == 'mean':
            w = mask.float() / mask.sum(1, keepdim=True).clamp_min(1)
        else:
            scores = self.attn(h).squeeze(-1).masked_fill(~mask, float('-inf'))
            w = torch.nan_to_num(torch.softmax(scores, dim=1))       # a bag with no real window gets weight 0
        return self.mlp((w.unsqueeze(-1) * h).sum(1))


class BagClassifier(nn.Module):
    """A window encoder applied to every window of a bag, then BagHead: (B, K, C, T) bag -> (B, n_labels) logits (BCEWithLogits).

    encoder: module with a `fusion_dim` attribute and forward(x (N, C, T), present (N, C)) -> (N, fusion_dim), e.g.
    EarlyFusionEncoder(filters=..., fusion_dim=...). Padding windows are skipped by the encoder.
    The other arguments go to BagHead.
    """

    def __init__(self, encoder, n_labels, **head_kwargs):
        """Wrap `encoder` and a BagHead with n_labels outputs (arguments: see the class docstring)."""
        super().__init__()
        self.encoder = encoder
        self.head = BagHead(n_labels, emb_dim=encoder.fusion_dim, **head_kwargs)

    def forward(self, x, present, mask):
        """x: (B, K, C, T), present: (B, K, C) bool, mask: (B, K) bool (real windows)."""
        B, K = mask.shape
        rows = mask.flatten().nonzero(as_tuple=True)[0]
        out = self.encoder(x.flatten(0, 1)[rows], present.flatten(0, 1)[rows])
        emb = out.new_zeros(B * K, out.shape[1])
        emb[rows] = out
        return self.head(emb.view(B, K, -1), mask)
