"""Controlled XOR test: original single Wiggle neuron vs learnable three-phase versions.

Only smooth sine/tanh nonlinearities (NO ReLU, NO hidden MLP).

Models
------
SingleWiggle:        gain * sin(omega*z+phi)*tanh(z) + bias, z=w.x+c
ThreePhaseShared:    tanh(z)*SUM_k [real_k*sin(omega*z+offset_k) +
                    imag_k*cos(omega*z+offset_k)] + bias
                    All phases share z: expressive equivalence to a single sine.
ThreePhaseIndependent:
                    SUM_k tanh(z_k)*[real_k*sin(omega_k*z_k+offset_k) +
                    imag_k*cos(omega_k*z_k+offset_k)] + bias,
                    z_k=w_k.x+c_k. Distinct learned projections and complex
                    phase coefficients allow intersecting oscillatory surfaces.

Run: python three_phase_xor_experiment.py
Dependencies: torch, numpy, matplotlib
Outputs: three_phase_xor_results.json, three_phase_xor_boundaries.png
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OFFSETS = torch.tensor([0., -2*math.pi/3, -4*math.pi/3], dtype=torch.float32)

def setup(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

class SingleWiggle(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(2)*1.0)
        self.c = nn.Parameter(torch.tensor(0.7))
        self.omega = nn.Parameter(torch.tensor(1.9))
        self.phi = nn.Parameter(torch.randn(())*.7)
        self.gain = nn.Parameter(torch.tensor(2.0))
        self.bias = nn.Parameter(torch.zeros(()))
    def forward(self,x):
        z = x@self.w+self.c
        return self.gain*torch.sin(self.omega*z+self.phi)*torch.tanh(z)+self.bias

class ThreePhaseShared(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(2)*1.0)
        self.c = nn.Parameter(torch.tensor(0.7))
        self.omega = nn.Parameter(torch.tensor(1.9))
        self.real = nn.Parameter(torch.tensor([1.7,-0.4,0.8]))
        self.imag = nn.Parameter(torch.tensor([0.2,-0.3,0.1]))
        self.bias = nn.Parameter(torch.zeros(()))
        self.register_buffer('offsets',OFFSETS)
    def forward(self,x):
        z=x@self.w+self.c
        theta=z[:,None]*self.omega+self.offsets
        return (torch.sin(theta)*self.real+torch.cos(theta)*self.imag).sum(dim=-1)*torch.tanh(z)+self.bias

class ThreePhaseIndependent(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(3,2)*1.0)
        self.c = nn.Parameter(torch.full((3,),1.3)+torch.randn(3)*0.3)
        self.omega = nn.Parameter(torch.full((3,),2.0)+torch.randn(3)*0.25)
        self.real = nn.Parameter(torch.tensor([1.7,-0.4,0.8]))
        self.imag = nn.Parameter(torch.tensor([0.2,-0.3,0.1]))
        self.bias = nn.Parameter(torch.zeros(()))
        self.register_buffer('offsets',OFFSETS)
    def phases(self,x):
        z=x@self.w.T+self.c
        theta=z*self.omega+self.offsets
        return torch.tanh(z)*(torch.sin(theta)*self.real+torch.cos(theta)*self.imag)
    def forward(self,x):
        return self.phases(x).sum(dim=-1)+self.bias

MODELS={'single': SingleWiggle, 'three_shared':ThreePhaseShared, 'three_independent':ThreePhaseIndependent}

def data(mode,seed):
    rng=np.random.default_rng(seed)
    if mode=='four_points':
        x=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],dtype='float32')
        y=(x[:,0]*x[:,1]<0).astype('float32')
        return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(x),torch.from_numpy(y)
    if mode=='dense_xor':
        x=rng.uniform(-1.2,1.2,size=(2000,2)).astype('float32')
        t=rng.uniform(-1.2,1.2,size=(10000,2)).astype('float32')
        y=(x[:,0]*x[:,1]<0).astype('float32')
        yt=(t[:,0]*t[:,1]<0).astype('float32')
        return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(t),torch.from_numpy(yt)
    if mode=='checkerboard':
        # Sixteen alternating blocks, not just the four standard XOR quadrants.
        x=rng.uniform(-2,2,size=(3000,2)).astype('float32')
        t=rng.uniform(-2,2,size=(12000,2)).astype('float32')
        def labels(a): return (np.sin(math.pi*a[:,0])*np.sin(math.pi*a[:,1])<0).astype('float32')
        return torch.from_numpy(x),torch.from_numpy(labels(x)),torch.from_numpy(t),torch.from_numpy(labels(t))
    raise ValueError(mode)

def train_one(kind,mode,seed,steps=1600,lr=.025):
    setup(seed)
    model=MODELS[kind]()
    x,y,tx,ty=data(mode,1111)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    best_acc=-1; best_loss=float('inf');best_state=None
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        v=model(x)
        loss=nn.functional.binary_cross_entropy_with_logits(v,y)
        loss.backward()
        opt.step()
        if i in (steps//2,steps-1):
            with torch.no_grad():
                pred=model(tx)>0
                acc=float((pred==(ty>0.5)).float().mean())
                tracc=float(((model(x)>0)==(y>0.5)).float().mean())
                val_loss=float(nn.functional.binary_cross_entropy_with_logits(model(tx),ty))
                if acc>best_acc or (acc==best_acc and val_loss<best_loss):
                    best_acc,best_loss=acc,val_loss
                    best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    with torch.no_grad():
        val=model(tx)
        train_out=model(x)
        train_acc=float(((train_out>0)==(y>0.5)).float().mean())
        val_acc=float(((val>0)==(ty>0.5)).float().mean())
        vals=val.numpy()
        meanabs=float(np.mean(np.abs(vals)))
        phase_weight=None
        if kind=='three_independent':
            phase_weight={'real':model.real.detach().numpy().round(4).tolist(), 'imag':model.imag.detach().numpy().round(4).tolist(),
                'omega':model.omega.detach().numpy().round(4).tolist(), 'w':model.w.detach().numpy().round(4).tolist()}
    return model, dict(train_acc=train_acc,val_acc=val_acc,val_bce=best_loss,mean_abs_logit=meanabs,weights=phase_weight)

def run(outdir,steps=1600,seeds=8):
    torch.set_num_threads(1)
    results={'settings':{'steps':steps,'seeds':seeds,'optimizer':'Adam','lr':0.025, 'training_type':'full-batch',
         'target':'class 1 on opposite-sign x/y', 'architecture':'no ReLU or hidden layers',
         'three_phase_offsets_radians':[float(v) for v in OFFSETS]},
         'parameter_counts':{k:sum(p.numel() for p in m().parameters()) for k,m in MODELS.items()},'tasks':{}}
    best_models={}
    for mode in ('four_points','dense_xor','checkerboard'):
        results['tasks'][mode]={}
        for kind in MODELS:
            rows=[];best_model=None;best_result=None
            for seed in range(seeds):
                model,result=train_one(kind,mode,seed,steps=steps)
                rows.append({**result,'seed':seed})
                if best_result is None or result['val_acc']>best_result['val_acc'] or (result['val_acc']==best_result['val_acc'] and result['val_bce']<best_result['val_bce']):
                    best_model=model
                    best_result={**result,'seed':seed}
            results['tasks'][mode][kind]={
                'mean_val_accuracy':float(np.mean([r['val_acc'] for r in rows])),
                'median_val_accuracy':float(np.median([r['val_acc'] for r in rows])),
                'min_val_accuracy':float(min(r['val_acc'] for r in rows)),
                'max_val_accuracy':float(max(r['val_acc'] for r in rows)),
                'perfect_runs':sum(abs(r['val_acc']-1)<1e-7 for r in rows),
                'best_run':best_result,
                'runs':rows,
            }
            best_models[(mode,kind)]=best_model
            print(f'{mode:12s} {kind:19s} mean={results["tasks"][mode][kind]["mean_val_accuracy"]:.3%} best={results["tasks"][mode][kind]["max_val_accuracy"]:.3%} perfect={results["tasks"][mode][kind]["perfect_runs"]}/{seeds}',flush=True)
    # independently learned coefficients vs exact equal weights cancellation
    with torch.no_grad():
        t=torch.linspace(0,2*math.pi,1000)
        phases=torch.sin(t[:,None]+OFFSETS[None,:]);
        equal_sum=phases.sum(-1)
        weighted_sum=(phases*torch.tensor([1.7,-0.4,.8])[None,:]).sum(-1)
        results['raw_wave_cancellation']={'max_abs_equal_weight':float(equal_sum.abs().max()),
            'weighted_peak_to_peak':float(weighted_sum.max()-weighted_sum.min())}
    # visual plots: 3 task rows x 3 model cols, predictions vs target contours.
    fig,axs=plt.subplots(3,3,figsize=(13,12),sharex=True,sharey=True)
    nx=200
    g=np.linspace(-2,2,nx)
    xx,yy=np.meshgrid(g,g)
    xy=torch.from_numpy(np.column_stack((xx.ravel(),yy.ravel())).astype('float32'))
    for row,mode in enumerate(('four_points','dense_xor','checkerboard')):
        for col,kind in enumerate(MODELS):
            ax=axs[row,col]
            with torch.no_grad():
                zz=best_models[(mode,kind)](xy).reshape(nx,nx).numpy()
            ax.contourf(xx,yy,zz>0,levels=[-0.5,0.5,1.5],alpha=.22)
            ax.contour(xx,yy,zz,levels=[0],colors='black',linewidths=1.15)
            if mode=='four_points':
                px=np.array([-1,-1,1,1]);py=np.array([-1,1,-1,1]);
                labels=np.array([0,1,1,0]);
                ax.scatter(px[labels==0],py[labels==0],marker='o',s=65,label='class 0')
                ax.scatter(px[labels==1],py[labels==1],marker='x',s=75,label='class 1')
            ax.set_aspect('equal')
            stats=results['tasks'][mode][kind]
            ax.set_title(f'{kind.replace("_"," ")}\nmean {stats["mean_val_accuracy"]:.1%} • best {stats["max_val_accuracy"]:.1%}',fontsize=11)
            if col==0: ax.set_ylabel(f'{mode.replace("_"," ")}\nx₂')
            if row==2: ax.set_xlabel('x₁')
            ax.set_xlim(-2,2);ax.set_ylim(-2,2)
            ax.grid(alpha=.15)
    fig.suptitle('Learned XOR decision boundaries — one output neuron per model; 0 contour = decision boundary',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.965])
    plot=outdir/'three_phase_xor_boundaries.png'
    fig.savefig(plot,dpi=155,bbox_inches='tight')
    plt.close(fig)
    path=outdir/'three_phase_xor_results.json'
    path.write_text(json.dumps(results,indent=2))
    print('Results:',path, 'Plot:', plot,flush=True)
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1600)
    p.add_argument('--seeds',type=int,default=8)
    p.add_argument('--outdir',type=Path,default=Path(__file__).parent)
    a=p.parse_args()
    a.outdir.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    run(a.outdir,a.steps,a.seeds)
    print('elapsed_s:',round(time.perf_counter()-t,2))
