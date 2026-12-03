"""Feature-only global nodes. No spatial pose is assigned or consumed."""
from torch import nn
class VirtualBlocks(nn.Module):
    def __init__(self,n_virtual,d_hidden):
        super().__init__();self.n_virtual=n_virtual;self.index_emb=nn.Embedding(n_virtual,d_hidden)
