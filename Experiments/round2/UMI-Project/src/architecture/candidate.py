"""Content-addressed causal slot writes and their position-only writing control."""
import torch
from torch import nn
from torch.nn import functional as F

from network import LanguageModel


class PrefixSlots(nn.Module):
    def __init__(self, cfg, content_write):
        super().__init__()
        width, slots, value = cfg['width'], cfg['slots'], cfg['value_dim']
        self.content_write = content_write
        self.norm = nn.LayerNorm(width)
        self.write = nn.Linear(width,slots,bias=False)
        self.read = nn.Linear(width,slots,bias=False)
        self.value = nn.Linear(width,value,bias=False)
        self.output = nn.Linear(value,width,bias=False)

    def forward(self, x, position):
        content = self.norm(x)
        write_input = content if self.content_write else self.norm(position).unsqueeze(0)
        write = F.softmax(self.write(write_input),dim=-1,dtype=torch.float32)
        read = F.softmax(self.read(content),dim=-1,dtype=torch.float32)
        value = self.value(content).float()
        # Positions in a prefix only contribute to that prefix and later readouts.
        total = (write.unsqueeze(-1) * value.unsqueeze(-2)).cumsum(dim=1)
        mass = write.cumsum(dim=1).unsqueeze(-1)
        memory = total / mass.clamp_min(1e-12)
        retrieved = (read.unsqueeze(-1)*memory).sum(dim=-2)
        return x + self.output(retrieved.to(x.dtype))


class RoutedLanguageModel(LanguageModel):
    def __init__(self, cfg, kind):
        super().__init__({**cfg,'ff_gpt':cfg['ff_slot']})
        self.cfg = dict(cfg)
        self.kind = kind
        self.memory_at = cfg['layers']//2 - 1
        self.memory = PrefixSlots(cfg, content_write=kind=='candidate')
        self.memory.apply(self._initialize)

    def forward(self, ids):
        length = ids.size(1)
        if length>self.cfg['context']:
            raise ValueError('Context exceeds model window')
        position = self.position(torch.arange(length,device=ids.device))
        x = self.token(ids)+position
        for index,block in enumerate(self.blocks):
            x = block(x)
            if index==self.memory_at:
                x = self.memory(x,position)
        return F.linear(self.final_norm(x),self.token.weight)
