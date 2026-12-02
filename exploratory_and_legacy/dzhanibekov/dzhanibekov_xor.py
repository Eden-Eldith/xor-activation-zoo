#!/usr/bin/env python3
"""Single-neuron Dzhanibekov/Euler-top Jacobi-sn activation versus XOR controls.

The intermediate-axis angular velocity of a torque-free Euler top has the form
    omega_2(t) = B * sn(nu*t | m).
CORRECTED 19 Nov 2026: We use sn(u|m) at its natural Jacobi period 4*K(m).
The earlier version accidentally used sn((2*K(m)/pi)*u|m), making every
elliptic period identical to sine's 2*pi and synchronising its crossings.
Use --period-mode normalised to reproduce the old 1000-seed experiment.
This script remains the ORIGINAL single-wave XOR zoo. For independent three-
wave projections and harder XOR tasks, run dzhanibekov_xor_decoupled.py.
    z = w1*x1 + w2*x2 + c
    a = Part1(omega*z + phi) * Part2(z) + beta
    logit = 2*a

Matches Nov 16, 2026 original sweep: Adam, lr .03, 3000 steps, FP32,
30 identically initialised random seeds across candidates. CUDA optional.
Requires numpy, scipy, torch, matplotlib (last one only for plots).
"""
import argparse
import csv
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from scipy.special import ellipk, ellipj

BASE_METHODS = [
    ("linear", None, "one"),
    ("tanh", None, "one"),
    ("sin", None, "one"),
    ("sin_tanh", None, "tanh"),
    ("dz_sn_m090", .90, "one"),
    ("dz_sn_m090_tanh", .90, "tanh"),
    ("dz_sn_m099", .99, "one"),
    ("dz_sn_m099_tanh", .99, "tanh"),
]

def jacobi_coeffs(m, terms=16):
    """Jacobi sn Fourier coefficients in canonical angle theta=pi*u/(2K).

    sn(u | m) = sum_{n>=0} a_n sin((2n+1)*(pi/(2K))*u)
    a_n=2*pi/(sqrt(m)*K(m)) * q**(n+.5)/(1-q**(2n+1)),
    q=exp(-pi*K(1-m)/K(m)). The series converges rapidly for m<1.
    """
    K = float(ellipk(m))
    q = math.exp(-math.pi * float(ellipk(1-m)) / K)
    n = np.arange(terms, dtype=np.float64)
    coeff = (2*math.pi/(math.sqrt(m)*K)) * np.power(q, n+0.5) / (1-np.power(q,2*n+1))
    return coeff

def physics_check(m=.90, inertias=(.51, .67, 1.18), B=1.17):
    """Validate closed-form body-frame angular velocities against Euler's equations."""
    I1,I2,I3 = inertias
    A = B * math.sqrt(I2*(I3-I2)/(I1*(I3-I1)))
    C = B * math.sqrt(I2*(I2-I1)/(I3*(I3-I1)*m))
    nu = (I3-I1)*A*C/(I2*B)
    u = np.linspace(-4.1,4.1,41)
    sn,cn,dn,_ = ellipj(u,m)
    w1,w2,w3 = A*cn,B*sn,C*dn
    # Analytic time derivatives via Jacobi identities.
    dw1 = -A*nu*sn*dn
    dw2 = +B*nu*cn*dn
    dw3 = -C*nu*m*sn*cn
    resid = np.max(np.abs(np.stack([
        I1*dw1-(I2-I3)*w2*w3,
        I2*dw2-(I3-I1)*w3*w1,
        I3*dw3-(I1-I2)*w1*w2
    ])))
    E=.5*(I1*w1*w1+I2*w2*w2+I3*w3*w3)
    L2=I1*I1*w1*w1+I2*I2*w2*w2+I3*I3*w3*w3
    return {
        "moments_of_inertia": list(inertias), "m":m, "A":float(A),
        "B":float(B), "C":float(C), "nu":float(nu),
        "max_euler_equation_residual":float(resid),
        "max_energy_drift":float(np.ptp(E)),
        "max_angular_momentum_sq_drift":float(np.ptp(L2)),
    }

def train(args):
    t0=time.perf_counter()
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    if device=='cpu': torch.set_num_threads(1)
    dtype = torch.float64 if args.fp64 else torch.float32
    M=len(BASE_METHODS)
    S=args.seeds
    T=args.terms
    rng=np.random.default_rng(20261116)
    # One common parameter vector for each seed, copied across every method.
    initial=np.stack([
        rng.normal(0, 1.0, S),      # w1
        rng.normal(0, 1.0, S),      # w2
        rng.normal(0, 1.0, S),      # c
        rng.normal(3.0, .1, S),     # omega
        rng.normal(0.0, .1, S),     # phi
        rng.normal(0.0, .1, S),     # beta
    ], axis=1)
    init=np.repeat(initial[None,:,:], M, axis=0).reshape(M*S,6)
    params=torch.nn.Parameter(torch.tensor(init,device=device,dtype=dtype))
    optim=torch.optim.Adam([params],lr=args.lr)
    X=torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]],device=device,dtype=dtype)
    Y=torch.tensor([0.,1.,1.,0.],device=device,dtype=dtype).reshape(1,4)
    names=[name for name,_,_ in BASE_METHODS]
    kind=torch.tensor([0 if name=='linear' else 1 if name.startswith('sin') else 3 if name=='tanh' else 2 for name,_,_ in BASE_METHODS],device=device).repeat_interleave(S).unsqueeze(1)
    use_tanh=torch.tensor([gate=='tanh' for _,_,gate in BASE_METHODS],device=device).repeat_interleave(S).unsqueeze(1)
    coeff=np.stack([jacobi_coeffs(m if m is not None else .9,T) for _,m,_ in BASE_METHODS])
    coeff=torch.tensor(np.repeat(coeff[:,None,:],S,axis=1).reshape(M*S,1,T),device=device,dtype=dtype)
    scales=torch.tensor(np.repeat([
        (math.pi/(2*ellipk(m))) if m is not None and args.period_mode=='physical' else 1.0
        for _,m,_ in BASE_METHODS],S),device=device,dtype=dtype).reshape(M*S,1)
    harmonics=torch.arange(1,2*T,2,device=device,dtype=dtype).view(1,1,T)
    best_loss=np.full(M*S,np.inf)
    best_state=np.copy(init)
    # no early stopping; same training budget across every activation
    for step in range(args.steps):
        optim.zero_grad(set_to_none=True)
        w=params[:,0:2]
        z=w @ X.T + params[:,2:3]  # [methods*seeds,4]
        u=params[:,3:4]*z + params[:,4:5]
        s=torch.sin(u)
        dz=(torch.sin((u*scales).unsqueeze(-1)*harmonics)*coeff).sum(-1)
        f=torch.where(kind==0,z,torch.where(kind==1,s,torch.where(kind==3,torch.tanh(u),dz)))
        gate=torch.where(use_tanh,torch.tanh(z),torch.ones_like(z))
        act=f*gate+params[:,5:6]
        logits=2*act
        losses=torch.nn.functional.binary_cross_entropy_with_logits(logits,Y.expand_as(logits),reduction='none').mean(dim=1)
        loss=losses.sum()
        loss.backward()
        optim.step()
        # Best state is not required for final; per-run loss monotonically decreases
        # for most methods. Kept for consistency with best-checkpoint reporting.
        if step%100==0 or step==args.steps-1:
            with torch.no_grad():
                row=losses.detach().cpu().numpy()
                improved=row<best_loss
                best_loss[improved]=row[improved]
                best_state[improved]=params.detach().cpu().numpy()[improved]
    with torch.no_grad():
        w=params[:,0:2]
        z=w @ X.T + params[:,2:3]
        u=params[:,3:4]*z + params[:,4:5]
        s=torch.sin(u)
        dz=(torch.sin((u*scales).unsqueeze(-1)*harmonics)*coeff).sum(-1)
        f=torch.where(kind==0,z,torch.where(kind==1,s,torch.where(kind==3,torch.tanh(u),dz)))
        gate=torch.where(use_tanh,torch.tanh(z),torch.ones_like(z))
        act=f*gate+params[:,5:6]
        logits=2*act
        p=torch.sigmoid(logits).cpu().numpy().reshape(M,S,4)
        z_np=z.cpu().numpy().reshape(M,S,4)
        lossval=torch.nn.functional.binary_cross_entropy_with_logits(logits,Y.expand_as(logits),reduction='none').mean(dim=1).cpu().numpy().reshape(M,S)
    acc=((p>.5)==np.array([0,1,1,0])).mean(-1)
    summary=[]; rows=[]
    for k,(name,m,gate_name) in enumerate(BASE_METHODS):
        solves=int((acc[k]==1).sum())
        idx=int(np.argmin(lossval[k]))
        entry={
            'method':name, 'm':m, 'gate':gate_name,
            'solves':solves, 'seeds':S, 'success_rate':solves/S,
            'best_loss':float(lossval[k,idx]),
            'median_loss':float(np.median(lossval[k])),
            'best_seed':idx, 'best_probabilities':list(map(float,p[k,idx])),
            'median_accuracy':float(np.median(acc[k])),
            'best_parameters':{key:float(params.detach().cpu().numpy().reshape(M,S,6)[k,idx,j]) for j,key in enumerate(['w1','w2','c','omega','phi','beta'])},
        }
        summary.append(entry)
        for s in range(S):
            rows.append({'method':name, 'seed':s,'loss':float(lossval[k,s]),
                         'accuracy':float(acc[k,s]), 'solved':bool(acc[k,s]==1),
                         **{f'p_{i}':float(p[k,s,i]) for i in range(4)}})
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    info={'setup':{'steps':args.steps,'lr':args.lr,'seeds':S,'dtype':str(dtype),
                   'device':device,'terms':T,'initialization_seed':20261116,'period_mode':args.period_mode,
                   'architecture':'z=w1*x1+w2*x2+c, a=F(omega*z+phi)*G(z)+beta, logit=2*a',
                   'label_order':['00','01','10','11'], 'targets':[0,1,1,0]},
          'physics_check':physics_check(), 'results':summary,
          'runtime_seconds':time.perf_counter()-t0}
    (out/'results.json').write_text(json.dumps(info,indent=2))
    with (out/'all_seeds.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Setup:',info['setup'],'seconds',round(info['runtime_seconds'],2))
    print('Physics check:',info['physics_check'])
    for entry in summary:
        print(f"{entry['method']:20s}: {entry['solves']:3d}/{S}, best BCE {entry['best_loss']:.7f}, median {entry['median_loss']:.7f}, best p={np.round(entry['best_probabilities'],4)}")
    # Plot in separate images: no subplot, source dataset and equation all available.
    try:
        import matplotlib.pyplot as plt
        phase=np.linspace(-9,17,1300)
        fig,ax=plt.subplots(figsize=(9.5,4.5))
        offsets=[-1.15,0.65,1.55] if args.period_mode=='physical' else [0.,0.,0.]
        ax.plot(phase,np.sin(phase+offsets[0]),label=f'sine; phase={offsets[0]:+.2f}')
        for i,m in enumerate([.90,.99],1):
            u=phase+offsets[i]
            wave=ellipj(u if args.period_mode=='physical' else u*(2*ellipk(m)/np.pi),m)[0]
            ax.plot(phase,wave,label=f'Jacobi sn, m={m}; phase={offsets[i]:+.2f}')
        ax.axhline(0,color='gray',alpha=.35)
        ax.set_xlabel('Physical argument u (independent illustrative phase offsets)' if args.period_mode=='physical' else 'Normalised phase u')
        ax.set_ylabel('Intermediate-axis spin / normalised amplitude')
        ax.set_title('Dzhanibekov-derived waves: '+('natural periods, independent phases' if args.period_mode=='physical' else 'legacy synchronised periods'))
        ax.legend();ax.grid(alpha=.2);fig.tight_layout()
        fig.savefig(out/'activation_waveforms.png',dpi=170);plt.close(fig)
        # Decision function from best seed among m=.9 pure sn.
        ki=names.index('dz_sn_m090'); best=int(np.argmin(lossval[ki]))
        v=params.detach().cpu().numpy().reshape(M,S,6)[ki,best]
        zz=np.linspace(min(z_np[ki,best])-2,max(z_np[ki,best])+2,900)
        uu=v[3]*zz+v[4]
        aa=ellipj(uu if args.period_mode=='physical' else (2*ellipk(.9)/np.pi)*uu,.9)[0]+v[5]
        fig,ax=plt.subplots(figsize=(9.5,4.5))
        ax.plot(zz,1/(1+np.exp(-2*aa)),label='Single-neuron XOR output')
        ax.axhline(.5,color='gray',linestyle='--',alpha=.7)
        ax.scatter(z_np[ki,best],p[ki,best],marker='o',s=70,zorder=5)
        # XOR inputs 01 and 10 often map to exactly the same z.
        # Combine near-coincident labels so neither is concealed.
        groups=[]
        for i,lab in enumerate(['00','01','10','11']):
            zx=float(z_np[ki,best,i]); py=float(p[ki,best,i])
            matching=next((g for g in groups if abs(g['z']-zx)<.035 and abs(g['p']-py)<.035),None)
            if matching is None: groups.append({'z':zx,'p':py,'labels':[lab]})
            else: matching['labels'].append(lab)
        for group in groups:
            ax.annotate('/'.join(group['labels']),(group['z'],group['p']),
                        (0,12),textcoords='offset points',ha='center')
        ax.set_ylim(-.03,1.03);ax.set_xlabel('Single neuron affine preactivation z');ax.set_ylabel('Predicted XOR probability')
        ax.set_title('Trained Dzhanibekov single-neuron XOR decision function')
        ax.legend();ax.grid(alpha=.2);fig.tight_layout()
        fig.savefig(out/'xor_decision_curve.png',dpi=170);plt.close(fig)
    except ImportError:
        pass
    return info

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--period-mode',choices=['physical','normalised'],default='physical')
    ap.add_argument('--seeds',type=int,default=30)
    ap.add_argument('--steps',type=int,default=3000)
    ap.add_argument('--lr',type=float,default=.03)
    ap.add_argument('--terms',type=int,default=16)
    ap.add_argument('--output',default='dzhanibekov_xor_results')
    ap.add_argument('--fp64',action='store_true')
    ap.add_argument('--cpu',action='store_true')
    train(ap.parse_args())
