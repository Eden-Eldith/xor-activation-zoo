#!/usr/bin/env python3
"""Decoupled three-wave Dzhanibekov/XOR experiment (19 November 2026).

Corrects TWO couplings in the earlier experiment:
  1. Jacobi sn is evaluated in its PHYSICAL argument u, not sn(2*K(m)/pi*u).
     Its period is 4*K(m), which depends on m.
  2. Each of three gated waves gets its own learned input projection, frequency,
     phase and amplitude. Previous multi-phase experiments established that
     sharing a projection prevents independent 2D decision-boundary geometry.

19-parameter independent model:
    z_k = w_{k,1}*x_1 + w_{k,2}*x_2 + c_k
    a(x) = beta + sum_k A_k * sn(omega_k*z_k + phi_k | m_k) * tanh(z_k)
    logit(x) = 2*a(x)
    m_k = (0, 0.90, 0.99), where sn(u|0)=sin(u).

Controls:
  - 'shared': same three waves and their OWN omega,phi,A, but ONE shared z
      (13 effective parameters); this isolates projection decoupling.
  - 'normalised': same 19-param independent model, but all sn periods are
      normalised to 2*pi, reproducing the old artificial synchronisation.
  - 'sines': 19-param independent model with three sine waves.

Dense XOR: continuous (x,y) on [-1,1]^2, label 1 iff x*y<0.
Harder XOR: 4x4 checkerboard over [-1,1]^2, label is XOR of cell parity.
Training/test samples use fixed independent random seeds; equal examples,
updates and initialization vectors across methods. Never equate these
newly defined datasets with the old November 14-15 dataset verbatim.

Requires numpy scipy torch matplotlib.
Example:
  python dzhanibekov_xor_decoupled.py --task both --seeds 5 --steps 900 \
      --lr 0.03 --batch-size 256
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import ellipj, ellipk

# Every method uses exactly THREE oscillatory components.
METHODS = [
    ('single_wiggle', 'single', (0.0,0.0,0.0), False),
    ('shared_mix_natural', 'shared', (0.0,0.90,0.99), False),
    ('independent_sines', 'independent', (0.0,0.0,0.0), False),
    ('independent_mix_normalised', 'independent', (0.0,0.90,0.99), True),
    ('independent_mix_natural', 'independent', (0.0,0.90,0.99), False),
    ('independent_elliptic_m090', 'independent', (0.90,0.90,0.90), False),
    ('independent_elliptic_m099', 'independent', (0.99,0.99,0.99), False),
]


def jacobi_series(m, terms):
    """Exact Fourier series (truncated) for sn(u|m).

    sn(u|m) = sum_n coeff[n] * sin((2n+1) * pi*u/(2*K(m))).
    The earlier script used u*(2K/pi), which forces all periods to 2*pi.
    """
    if m == 0:
        coefficients = np.zeros(terms, dtype=np.float64)
        coefficients[0] = 1.
        return coefficients, 1., 2*math.pi
    K = float(ellipk(m))
    q = math.exp(-math.pi*float(ellipk(1-m))/K)
    n = np.arange(terms, dtype=np.float64)
    coeff = (2*math.pi/(math.sqrt(m)*K)) * q**(n+0.5)/(1-q**(2*n+1))
    return coeff, math.pi/(2*K), 4*K


def prepare_series(device, dtype, terms):
    coeff = np.zeros((len(METHODS),3,terms),dtype=np.float64)
    scales = np.zeros((len(METHODS),3),dtype=np.float64)
    for j,(_,_,ms,normalised) in enumerate(METHODS):
        for k,m in enumerate(ms):
            co,scale,_ = jacobi_series(m,terms)
            coeff[j,k] = co
            scales[j,k] = (1. if normalised else scale)
    coeff=torch.as_tensor(coeff,device=device,dtype=dtype)
    scales=torch.as_tensor(scales,device=device,dtype=dtype)
    harmonics=torch.arange(1,2*terms,2,device=device,dtype=dtype)
    return coeff,scales,harmonics


def labels(x,task):
    if task=='dense-xor':
        return ((x[:,0]*x[:,1])<0).to(x.dtype)
    if task=='checkerboard':
        # Four alternating bins PER axis, rather than just quadrant XOR.
        cell=torch.floor((x+1.)*2).long().clamp(0,3)
        return ((cell[:,0]+cell[:,1])%2).to(x.dtype)
    if task=='four-point':
        return ((x[:,0].round().long()+x[:,1].round().long())%2).to(x.dtype)
    raise ValueError(task)


def forward(params,beta,x,coeff,scales,harmonics):
    """params [M,S,3,6] (w1,w2,c,omega,phi,amplitude), beta [M,S].

    Return logits [M,S,N]. For the shared control, all branches use z_0;
    for the single Wiggle control only branch 0 has nonzero contribution.
    """
    M,S,K,_=params.shape
    # [M,S,3,N]
    z=torch.einsum('mski,ni->mskn',params[...,:2],x)+params[...,2,None]
    z=torch.where(torch.as_tensor([mode=='shared' for _,mode,_,_ in METHODS],device=x.device).view(M,1,1,1),
                  z[:,:,0:1,:].expand_as(z),z)
    phase=params[...,3,None]*z + params[...,4,None]
    angle=phase*scales[:,None,:,None]
    trig=torch.sin(angle[...,None]*harmonics.view(1,1,1,1,-1))
    wave=(trig*coeff[:,None,:,None,:]).sum(-1)
    gated=params[...,5,None]*wave*torch.tanh(z)
    mask=torch.as_tensor([[1.,0.,0.] if mode=='single' else [1.,1.,1.]
                          for _,mode,_,_ in METHODS],device=x.device,dtype=x.dtype)
    activation=(gated*mask[:,None,:,None]).sum(2)+beta[...,None]
    return 2.*activation


def make_initial(seeds,dtype,device):
    rng=np.random.default_rng(20261114)
    init=np.zeros((seeds,3,6),dtype=np.float64)
    init[:,:,:2]=rng.normal(0.,0.9,(seeds,3,2))
    init[:,:,2]=rng.normal(0.,0.4,(seeds,3))
    init[:,:,3]=rng.normal(2.8,0.25,(seeds,3))
    init[:,:,4]=np.array([-2*math.pi/3,0,2*math.pi/3])[None,:]+rng.normal(0.,0.35,(seeds,3))
    init[:,:,5]=rng.normal(0.85,0.12,(seeds,3))
    baselines=rng.normal(0.,.05,seeds)
    # Copy precisely the same initial vectors into every method.
    p=torch.nn.Parameter(torch.as_tensor(np.repeat(init[None],len(METHODS),axis=0).copy(),device=device,dtype=dtype))
    b=torch.nn.Parameter(torch.as_tensor(np.repeat(baselines[None],len(METHODS),axis=0).copy(),device=device,dtype=dtype))
    return p,b


def accuracy_over_batches(p,b,coeff,scales,harmonics,x,y,chunk=512):
    sums=torch.zeros((len(METHODS),p.shape[1]),dtype=torch.float64,device=x.device)
    correct=torch.zeros_like(sums)
    with torch.no_grad():
        for i in range(0,len(x),chunk):
            xx=x[i:i+chunk]; yy=y[i:i+chunk]
            v=forward(p,b,xx,coeff,scales,harmonics)
            sums+=(torch.nn.functional.binary_cross_entropy_with_logits(v,yy.view(1,1,-1).expand_as(v),reduction='none')).sum(-1)
            correct+=((v>0)==(yy>0.5).view(1,1,-1)).sum(-1)
    return (correct / len(x)).cpu().numpy(), (sums / len(x)).cpu().numpy()


def make_plot_waves(out):
    import matplotlib.pyplot as plt
    u=np.linspace(-9,17,1500)
    fig,ax=plt.subplots(figsize=(10.5,4.8))
    phases=[-1.15,0.65,1.55]
    for m,ph,name in [(0.,phases[0],'sine, m=0'),(.9,phases[1],'Jacobi sn, m=0.90'),(.99,phases[2],'Jacobi sn, m=0.99')]:
        y=ellipj(u+ph,m)[0]
        ax.plot(u,y,label=f'{name}; phase = {ph:+.2f}')
        # Actual crossings depend both on natural physical period and phase.
    ax.axhline(0,c='gray',lw=1,alpha=.5)
    ax.set_xlabel('Physical wave argument u (no period normalisation)')
    ax.set_ylabel('Amplitude')
    ax.set_title('Decoupled waves: natural Jacobi periods and independent phase shifts')
    ax.grid(alpha=.22);ax.legend()
    fig.tight_layout();fig.savefig(out/'decoupled_natural_waveforms.png',dpi=175);plt.close(fig)

    # Sanity check the differentiable Fourier representation against SciPy.
    errors={}
    for m in (.9,.99):
        c,alpha,_=jacobi_series(m,12)
        approx=np.sin(np.outer(u*alpha,np.arange(1,25,2)))@c
        exact=ellipj(u,m)[0]
        errors[str(m)]=float(np.max(np.abs(approx-exact)))
    return errors


def heatmap(out,task,name,which_seed,p,b,coeff,scales,harmonics,device,dtype):
    import matplotlib.pyplot as plt
    v=np.linspace(-1,1,180)
    gx,gy=np.meshgrid(v,v)
    grid=torch.as_tensor(np.column_stack((gx.ravel(),gy.ravel())),device=device,dtype=dtype)
    vals=[]
    with torch.no_grad():
        for i in range(0,len(grid),768):
            logits=forward(p,b,grid[i:i+768],coeff,scales,harmonics)
            vals.append(torch.sigmoid(logits[METHODS.index(next(m for m in METHODS if m[0]==name)),which_seed]).cpu().numpy())
    pred=np.concatenate(vals).reshape(gx.shape)
    fig,ax=plt.subplots(figsize=(6.5,5.4))
    im=ax.imshow(pred,origin='lower',extent=(-1,1,-1,1),vmin=0,vmax=1,cmap='RdBu_r',aspect='equal')
    ax.contour(gx,gy,pred,levels=[.5],colors=['black'],linewidths=.8)
    if task=='checkerboard':
        for a in (-.5,0,.5):
            ax.axhline(a,color='black',ls=':',alpha=.4);ax.axvline(a,color='black',ls=':',alpha=.4)
    else:
        ax.axhline(0,color='black',ls=':',alpha=.4);ax.axvline(0,color='black',ls=':',alpha=.4)
    ax.set_xlabel('x1');ax.set_ylabel('x2');ax.set_title(f'{name} | {task} | seed {which_seed}')
    fig.colorbar(im,ax=ax,label='P(class=1)');fig.tight_layout()
    fig.savefig(out/f'{task}_{name}_boundary.png',dpi=165);plt.close(fig)


def run_task(task,args,out):
    start=time.perf_counter()
    torch.manual_seed(20261114)  # fixed minibatches for repeatable CPU/CUDA runs
    device='cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    if device=='cpu':torch.set_num_threads(1)
    dtype=torch.float64 if args.fp64 else torch.float32
    p,b=make_initial(args.seeds,dtype,device)
    coeff,scales,harmonics=prepare_series(device,dtype,args.terms)
    rng=np.random.default_rng(110514)
    if task=='four-point':
        x_np=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=float)
        x=torch.as_tensor(x_np,device=device,dtype=dtype)
        train_y=labels(x,task)
        test_x=x;test_y=train_y
    else:
        x=torch.as_tensor(rng.uniform(-1,1,(args.train_points,2)),device=device,dtype=dtype)
        train_y=labels(x,task)
        test_x=torch.as_tensor(rng.uniform(-1,1,(args.test_points,2)),device=device,dtype=dtype)
        test_y=labels(test_x,task)
    optimizer=torch.optim.Adam([p,b],lr=args.lr)
    training_trace=[]
    for step in range(args.steps):
        if task=='four-point':xx,yy=x,train_y
        else:
            # Common minibatch for all methods and all seeds.
            ids=torch.randint(len(x),(args.batch_size,),device=device)
            xx,yy=x[ids],train_y[ids]
        optimizer.zero_grad(set_to_none=True)
        out_logits=forward(p,b,xx,coeff,scales,harmonics)
        losses=torch.nn.functional.binary_cross_entropy_with_logits(out_logits,yy.view(1,1,-1).expand_as(out_logits),reduction='none').mean(-1)
        losses.sum().backward()
        optimizer.step()
        if step%max(1,args.steps//9)==0 or step==args.steps-1:
            training_trace.append({'step':step+1,'mean_bce':dict(zip((m[0] for m in METHODS),map(float,losses.detach().mean(-1).cpu().numpy())))})
    acc,loss=accuracy_over_batches(p,b,coeff,scales,harmonics,test_x,test_y)
    entries=[];csv_rows=[]
    for mi,(name,mode,ms,normalised) in enumerate(METHODS):
        for s in range(args.seeds):
            csv_rows.append({'task':task,'method':name,'seed':s,'test_accuracy':float(acc[mi,s]),'test_bce':float(loss[mi,s])})
        entries.append({'method':name,'mode':mode,'m':list(ms),'period_normalised':normalised,
                        'effective_parameters':7 if mode=='single' else 13 if mode=='shared' else 19,
                        'accuracy_mean':float(acc[mi].mean()),'accuracy_std':float(acc[mi].std()),
                        'accuracy_by_seed':list(map(float,acc[mi])),
                        'bce_mean':float(loss[mi].mean()),'bce_by_seed':list(map(float,loss[mi]))})
    task_out=out/task;task_out.mkdir(parents=True,exist_ok=True)
    if not args.no_plots:
        for name in ('shared_mix_natural','independent_sines','independent_mix_natural','independent_elliptic_m099'):
            idx=next(i for i,m in enumerate(METHODS) if m[0]==name)
            heatmap(task_out,task,name,int(np.argmax(acc[idx])),p,b,coeff,scales,harmonics,device,dtype)
    with (task_out/'all_seeds.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    result={'task':task,'definition':
            '1 iff x1*x2<0 on continuous [-1,1]^2' if task=='dense-xor' else
            'four alternating bins per axis on [-1,1]^2' if task=='checkerboard' else
            'four classic XOR inputs 00,01,10,11',
            'setup':{'steps':args.steps,'lr':args.lr,'seeds':args.seeds,'dtype':str(dtype),
                     'device':device,'train_points':len(x),'test_points':len(test_x),
                     'batch_size':args.batch_size,'terms':args.terms},
            'results':entries,'training_trace':training_trace,'runtime_seconds':time.perf_counter()-start}
    (task_out/'results.json').write_text(json.dumps(result,indent=2))
    print(f'\n{task} | {device} | {result["runtime_seconds"]:.2f}s | {args.steps} steps')
    for e in entries:
        print(f'  {e["method"]:29s} {e["accuracy_mean"]:.4%} ±{e["accuracy_std"]:.4%}  {e["accuracy_by_seed"]}')
    return result



def demonstrate_exact_checkerboard(out, n=200000):
    """Construct 4x4 parity exactly with TWO independent Jacobi-sn waves.

    u_plus = 4*K(m)*(x+y) + K(m)
    u_minus = 4*K(m)*(x-y) + K(m)
    activation = sn(u_plus|m) - sn(u_minus|m)
    classifier = (activation > 0). For x,y not on bin boundaries this
    gives the same sign pattern as the 4x4 checkerboard labels.

    This is an analytically CHOSEN construction, not a trained checkpoint.
    It uses an ungated (G=1) two-branch neuron. Adding tanh(z) gates with
    a large offset approximates G=1 and scored the same on our sample.
    """
    rng = np.random.default_rng(19112026)
    xy = rng.uniform(-1.,1.,(n,2))
    x,y=xy[:,0],xy[:,1]
    cell=np.floor((xy+1)*2).astype(np.int64).clip(0,3)
    target=((cell[:,0]+cell[:,1])%2)
    outputs=[]
    for m in (0.,.90,.99):
        K=float(ellipk(m))
        forward=ellipj(4*K*(x+y)+K,m)[0]
        backward=ellipj(4*K*(x-y)+K,m)[0]
        act=forward-backward
        count=int(np.count_nonzero((act>0)==target))
        # Same construction inside the Wiggle three-part architecture:
        # z_+=x+y+10, z_-=x-y+10, omega=4K, phi=K-omega*10,
        # A_+=+1, A_-=-1, beta=0, third amplitude=0.
        gated=forward*np.tanh(x+y+10)-backward*np.tanh(x-y+10)
        gated_correct=int(np.count_nonzero((gated>0)==target))
        outputs.append({'m':m,'sample_count':n,'correct':count,
                        'accuracy':count/n,'gated_correct':gated_correct,
                        'gated_accuracy':gated_correct/n,
                        'min_absolute_activation':float(np.min(np.abs(act))),
                        'formula':'sn(4*K*(x+y)+K|m)-sn(4*K*(x-y)+K|m)'})
    plot_x=np.linspace(-1,1,400)
    xx,yy=np.meshgrid(plot_x,plot_x)
    m=.99; K=float(ellipk(m))
    a=ellipj(4*K*(xx+yy)+K,m)[0]-ellipj(4*K*(xx-yy)+K,m)[0]
    try:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(6.7,5.4))
        im=ax.imshow((a>0).astype(float),origin='lower',extent=(-1,1,-1,1),
                     vmin=0.,vmax=1.,cmap='RdBu_r',interpolation='nearest')
        for v in (-.5,0,.5):
            ax.axhline(v,color='black',ls=':',lw=.7,alpha=.6)
            ax.axvline(v,color='black',ls=':',lw=.7,alpha=.6)
        ax.set_xlabel('x1');ax.set_ylabel('x2')
        ax.set_title('Two decoupled Jacobi sn(m=0.99) waves: exact 4x4 XOR')
        fig.colorbar(im,ax=ax,label='Parity class');fig.tight_layout()
        fig.savefig(out/'exact_4x4_checkerboard_elliptic.png',dpi=185);plt.close(fig)
    except ImportError:
        pass
    (out/'exact_checkerboard_construction.json').write_text(json.dumps(outputs,indent=2))
    return outputs

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task',choices=['both','dense-xor','checkerboard','four-point'],default='both')
    ap.add_argument('--seeds',type=int,default=5)
    ap.add_argument('--steps',type=int,default=900)
    ap.add_argument('--lr',type=float,default=.03)
    ap.add_argument('--batch-size',type=int,default=256)
    ap.add_argument('--train-points',type=int,default=3072)
    ap.add_argument('--test-points',type=int,default=10000)
    ap.add_argument('--terms',type=int,default=16)
    ap.add_argument('--fp64',action='store_true')
    ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--no-plots',action='store_true')
    ap.add_argument('--output',default='dzhanibekov_decoupled_results')
    args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    errs=make_plot_waves(out)
    print('Jacobi Fourier representation max error:',errs)
    constructions=demonstrate_exact_checkerboard(out)
    print('Exact 4x4 checkerboard constructions:',[(e['m'],e['correct'],e['sample_count']) for e in constructions])
    allresults=[]
    for task in (['dense-xor','checkerboard'] if args.task=='both' else [args.task]):
        allresults.append(run_task(task,args,out))
    (out/'summary.json').write_text(json.dumps({'series_errors':errs,'exact_construction':constructions,'tasks':allresults},indent=2))

if __name__=='__main__': main()
