"""Extra controls: 120-degree offsets vs no fixed offsets, and 2 vs 3 branches."""
import json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import three_phase_xor_experiment as base

class ThreeIndependentNoOffsets(base.ThreePhaseIndependent):
    def __init__(self):
        super().__init__()
        self.offsets.zero_()

class TwoIndependent(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(2,2)*1.0)
        self.c = nn.Parameter(torch.full((2,),1.3)+torch.randn(2)*.3)
        self.omega = nn.Parameter(torch.full((2,),2.0)+torch.randn(2)*.25)
        self.real = nn.Parameter(torch.tensor([1.7,-0.4]))
        self.imag = nn.Parameter(torch.tensor([0.2,-0.3]))
        self.bias = nn.Parameter(torch.zeros(()))
        self.register_buffer('offsets',torch.tensor([0.,-math.pi]))
    def forward(self,x):
        z=x@self.w.T+self.c
        angle=z*self.omega+self.offsets
        return (torch.tanh(z)*(torch.sin(angle)*self.real+torch.cos(angle)*self.imag)).sum(dim=-1)+self.bias

if __name__=='__main__':
    torch.set_num_threads(1)
    kinds={'two_independent':TwoIndependent,'three_no_offsets':ThreeIndependentNoOffsets}
    report={}
    for kind,typ in kinds.items():
        base.MODELS[kind]=typ
        report[kind]={'parameters':sum(p.numel() for p in typ().parameters())}
        for mode in ('four_points','dense_xor','checkerboard'):
            rs=[]
            for seed in range(5):
                _,r=base.train_one(kind,mode,seed,steps=900)
                rs.append(r['val_acc'])
            report[kind][mode]={'mean_accuracy':float(np.mean(rs)),'best':float(max(rs)),'per_seed':rs}
            print(kind,mode,report[kind][mode],flush=True)
    p=Path('/mnt/data/three_phase_ablation_results.json')
    p.write_text(json.dumps(report,indent=2))
    print(p)
