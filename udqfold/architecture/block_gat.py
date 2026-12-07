"""Geometry-conditioned multihead propagation following each PI-UDQMP layer."""
import torch
from torch import nn
from .scatter import scatter_softmax, scatter_sum


class BlockGATLayer(nn.Module):
    def __init__(self, d_hidden=128, n_heads=4, dropout=.05):
        super().__init__()
        if n_heads < 1 or d_hidden % n_heads:
            raise ValueError('BlockGAT width must divide into a positive head count')
        self.d, self.heads = d_hidden, n_heads
        self.geo_mlp = nn.Sequential(nn.Linear(3*d_hidden,d_hidden),nn.GELU(),nn.Linear(d_hidden,d_hidden))
        self.score = nn.Linear(3*d_hidden,n_heads)
        self.value = nn.Sequential(nn.Linear(d_hidden,d_hidden),nn.GELU(),nn.Linear(d_hidden,d_hidden))
        self.merge = nn.Linear(d_hidden,d_hidden)
        self.gate = nn.Sequential(nn.Linear(d_hidden,d_hidden),nn.Sigmoid())
        self.node_norm, self.edge_norm = nn.LayerNorm(d_hidden), nn.LayerNorm(d_hidden)
        self.ffn = nn.Sequential(nn.LayerNorm(d_hidden),nn.Linear(d_hidden,4*d_hidden),nn.GELU(),nn.Linear(4*d_hidden,d_hidden))
        self.edge_update = nn.Sequential(nn.Linear(3*d_hidden,d_hidden),nn.GELU(),nn.Linear(d_hidden,d_hidden))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, e, edge_index):
        src, dst = edge_index
        e = e + self.drop(self.geo_mlp(torch.cat([h[src],e,h[dst]],-1)))
        score = self.score(torch.cat([h[src],e,h[dst]],-1))
        index = dst[:,None]*self.heads + torch.arange(self.heads,device=h.device)[None,:]
        alpha = scatter_softmax(score.flatten(),index.flatten(),dim_size=len(h)*self.heads).view(-1,self.heads,1)
        value = self.value(e).view(-1,self.heads,self.d//self.heads)
        message = scatter_sum((alpha*value).flatten(1),dst,dim_size=len(h))
        delta = self.merge(message)
        h = self.node_norm(h+self.drop(self.gate(delta)*delta))
        h = h+self.drop(self.ffn(h))
        e = self.edge_norm(e+self.drop(self.edge_update(torch.cat([h[src],e,h[dst]],-1))))
        return h,e
