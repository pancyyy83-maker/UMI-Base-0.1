"""Check that resets change accessible history while preserving every training target."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from batches import Deck,Record,Sampler,Selection
from round_common import ROOT,read_json,tokenizer


def main():
    cfg=read_json(ROOT/'configs/round2.json'); tok=tokenizer(); eos=tok.token_to_id('<eos>'); pad=tok.token_to_id('<pad>')
    records=[Record(str(i),task,np.array([30+i,44,17+i,13,eos]),2) for i,task in enumerate(('actor','patient','lookup'))]
    sampler=Sampler(records,cfg,17)
    selection=Selection(np.array([0,1,2]),np.array([0]),{0:2,2:1},'fixture')
    (xf,yf,mf),sf=sampler.build(selection,False,eos,pad)
    (xc,yc,mc),sc=sampler.build(selection,True,eos,pad)
    assert torch.equal(yf[yf!=-100],yc[yc!=-100])
    assert torch.equal(yf[mf==1],yc[mc==1]) and torch.equal(yf[mf==2],yc[mc==2])
    assert xf[0,:3].tolist()==[eos,30,44] and xc[1,0].item()==eos and yc[1,0].item()==17
    assert sf['target_hash']==sc['target_hash'] and sf['tokens']==sc['tokens']==15+48
    assert sc['reset_records']==2 and sc['reset_roles']==1 and sc['role_digits']==2 and sc['lookup_digits']==1
    a=Deck(np.arange(101),17); b=Deck(np.arange(101),17)
    for i in range(45):
        assert (a.take(i,9)==b.take(i,9)).all()
    print('Passed target conservation, digit alignment, true causal reset, padding and deterministic deck fixtures.')


if __name__=='__main__':
    main()
