
from torch import nn


class MLP(nn.Module):
    def __init__(self, arch):
        super().__init__()
        layers = []
        for i in range(len(arch) - 1):
            layers.append(nn.Linear(arch[i], arch[i + 1]))
            if i < len(arch) - 2:
                layers.append(nn.ReLU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class SharedNet(nn.Module):
    def __init__(self, feat_dim, num_items, hidden=None):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_items = num_items
        arch = [feat_dim] + (hidden or []) + [1]
        self.net = MLP(arch)

    def forward(self, x):
        batch = x.shape[0]
        x = x.reshape(batch * self.num_items, self.feat_dim)
        out = self.net(x)
        return out.reshape(batch, self.num_items)


def build_network(input_dim, output_dim, hidden=None):
    hidden = hidden or []
    arch = [input_dim] + hidden + [output_dim]
    return MLP(arch)
