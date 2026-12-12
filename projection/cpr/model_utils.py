import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from projection.models import MLP


class DTypeCastingLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x.to(dtype=self.weight.dtype), self.weight, self.bias)


def infer_architecture(state_dict):
    dims, i = [], 0
    while f"main.{i}.weight" in state_dict:
        w = state_dict[f"main.{i}.weight"]
        if not dims:
            dims.append(w.shape[1])
        dims.append(w.shape[0])
        i += 2
    return dims


def load_net(state_dict):
    net = MLP(infer_architecture(state_dict))
    idx = last_linear_index(net)
    head_dtype = state_dict[f"main.{idx}.weight"].dtype
    if head_dtype != net.main[idx].weight.dtype:
        old = net.main[idx]
        net.main[idx] = DTypeCastingLinear(
            old.in_features, old.out_features, bias=old.bias is not None,
            dtype=head_dtype)
    net.load_state_dict(state_dict)
    net.eval()
    return net


def last_linear_index(net):
    return max(i for i, m in enumerate(net.main) if isinstance(m, nn.Linear))


def backbone_features(net, X, *, input_dtype=None):
    idx = last_linear_index(net)
    if idx == 0:
        if input_dtype is None:
            return np.asarray(X, dtype=np.float64)
        return torch.as_tensor(X, dtype=input_dtype).numpy().astype(np.float64)
    backbone = nn.Sequential(*list(net.main)[:idx])
    dtype = input_dtype or next(backbone.parameters()).dtype
    with torch.no_grad():
        h = backbone(torch.as_tensor(X, dtype=dtype)).numpy()
    return h.astype(np.float64)


def head_params(net):
    head = net.main[last_linear_index(net)]
    return head.weight.detach().numpy().copy(), head.bias.detach().numpy().copy()


def rebuild_with_head(net, W, b, *, dtype=torch.float32):
    new = copy.deepcopy(net)
    idx = last_linear_index(new)
    head = new.main[idx]
    if head.weight.dtype != dtype:
        new.main[idx] = DTypeCastingLinear(
            head.in_features, head.out_features, bias=head.bias is not None,
            dtype=dtype)
        head = new.main[idx]
    with torch.no_grad():
        head.weight.copy_(torch.as_tensor(W, dtype=dtype))
        head.bias.copy_(torch.as_tensor(b, dtype=dtype))
    new.eval()
    return new
