#!/usr/bin/env python3
"""Controlled A1-U ablation, no API. Same frozen feature vectors, heads, labels,
loss counts and seed/optimizer as joint19. Independently replicated random
slots per fact with ancestor closure; identical local marginals, product chain.
Only train this NEW ablation, never overwrite or retrain joint19/A2.
"""
import argparse, fcntl, json, time
from pathlib import Path
import numpy as np
import torch
import a1u_formal_train_1205 as f
import a5e_formal_calibration_1205 as c
b=f.b; core=f.core; need=core.need
NAME='controlled_no_share19'; SEEDS=f.SEEDS; DS=f.DS
orig_make,orig_predict,orig_terms,orig_eval=b.make,b.predict,b.terms,b.evaluate

def predict(net,d):
    # Each fact receives an independent copy of the entire ancestor-closed
    # binding model, with the SAME v, theta and s. Its local distribution is
    # exactly the corresponding marginal of the common model. We use that
    # algebraic identity to avoid enumerating the same configuration repeatedly.
    # The product of the local S probabilities is the independent chain.
    o=f.lib.forward(net,d);return dict(o,C=o['C_ind'])

def terms(o,d):
    t,conf=core.loss_terms(o,d['by'],d['fy'],d['zy'],d['J'],d['Pa']);need(not conf,'unmasked conflict');return t

def make(name):return core.A1U() if name==NAME else orig_make(name)
def pred(net,d,name):return predict(net,d) if name==NAME else orig_predict(net,d,name)
def loss(net,d,name):return terms(predict(net,d),d) if name==NAME else orig_terms(net,d,name)
@torch.no_grad()
def evaluate(net,data,name,save=False):
    if name!=NAME:return orig_eval(net,data,name,save)
    net.eval();tt=[];bs=[];rr=[]
    for d in data:
        o=predict(net,d);p=o['p'];need(bool(torch.isfinite(p).all() and (p>=0).all()) and float((p.sum(-1)-1).abs().max())<1e-6,'bad probabilities')
        tt.append(terms(o,d));z=d['zy'];v=z>=0;bs.extend(((p[v]-torch.nn.functional.one_hot(z[v],3))**2).sum(-1).tolist())
        if save:
            rr.append(dict(qid=d['qid'],snapshot_id=d['snapshot_id'],split=d['split'],dataset=d['dataset'],fact_order=d['ids'],bridge_order=d['bs'],structure=d['structure'],feature_u=d['u'].tolist(),feature_v=d['v'].tolist(),p_BMS=p.tolist(),C=float(o['C']),C_ind=float(o['C_ind']),F=float(o['F']),binding_prob=o['binding_prob'].tolist(),s=o['s'].tolist(),theta=o['theta'].tolist(),chain_kind='independent_fact_replicas',binding_prob_kind='common_marginal_of_identical_replicas'))
    value,parts=core.average_losses(tt)
    return dict(loss=float(value) if value is not None else None,loss_parts={k:float(v) for k,v in parts.items()},loss_counts={k:sum(t[k][1] for t in tt) for k in tt[0]},state_brier=float(np.mean(bs)) if bs else None),rr

def install():b.make=make;b.predict=pred;b.terms=loss;b.evaluate=evaluate

def ci(groups,va):
    qds={d['qid']:d['dataset'] for d in va};out={}
    for ds in (*DS,'all'):
        q=sorted(q for q,(x,n) in groups['joint19',42].items() if n and (ds=='all' or qds[q]==ds));dd=[];nn=[]
        for x in q:
            a=[groups['joint19',s][x] for s in SEEDS];z=[groups[NAME,s][x] for s in SEEDS];need(len({t[1] for t in a+z})==1,'unequal masks');dd.append(np.mean([i[0]-j[0] for i,j in zip(a,z)]));nn.append(a[0][1])
        d,n=np.asarray(dd),np.asarray(nn);ix=np.random.default_rng(42).integers(0,len(q),(2000,len(q)));out[ds]=dict(delta=float(d.sum()/n.sum()),ci95=np.quantile(d[ix].sum(1)/n[ix].sum(1),[.025,.975]).tolist(),n_qids=len(q),replicates=2000)
    return out

def main(root,preflight):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);install();tr,va,prov=f.load(root,'primary_dev');ap=root/c.A1;rep=core.read(ap/'fit_report.json');cfg0=rep['config'];need(rep['status']=='FORMAL_A1_TRAIN_COMPLETE' and cfg0['source_sha256']==prov['source_sha256'] and cfg0['seeds']==list(SEEDS) and cfg0['policy']=='primary_dev','original fit provenance')
    need(cfg0['lr']==f.lib.LR and cfg0['wd']==f.lib.WD and cfg0['batch_questions']==f.lib.BATCH and cfg0['epochs']==f.lib.EPOCHS and cfg0['patience']==f.lib.PATIENCE,'original training hyperparameters differ')
    sources=dict(prov['source_sha256']);sources[str((ap/'fit_report.json').relative_to(root))]=core.sha(ap/'fit_report.json');groups={};original={}
    for seed in SEEDS:
        sub=ap/'joint19'/f'seed_{seed}';manifest=core.read(sub/'done.json');need(all(core.sha(sub/k)==v for k,v in manifest.items()),'original joint artifact mismatch')
        for k,v in manifest.items():sources[str((sub/k).relative_to(root))]=v
        rr=core.rows(sub/'validation_predictions.jsonl');need({r['snapshot_id'] for r in rr}=={d['snapshot_id'] for d in va},'joint val coverage')
        ix={d['snapshot_id']:d for d in va}
        for r in rr:
            d=ix[r['snapshot_id']];need(r['fact_order']==d['ids'] and r['bridge_order']==d['bs'] and r['structure']==d['structure'] and r['feature_u']==d['u'].tolist() and r['feature_v']==d['v'].tolist(),'joint identical feature check')
        original[seed]=core.read(sub/'validation_metrics.json');groups['joint19',seed]=b.metrics(va,rr)[1]
    cfg=dict(version='a1-controlled-noshare-1205-v1',sources=sources,helpers={Path(m.__file__).name:core.sha(Path(m.__file__)) for m in (f,b,core,f.lib)},script_sha256=core.sha(Path(__file__)),seeds=list(SEEDS),policy='primary_dev',torch=str(torch.__version__),numpy=np.__version__,model=NAME,lr=f.lib.LR,wd=f.lib.WD,batch=f.lib.BATCH,epochs=f.lib.EPOCHS,patience=f.lib.PATIENCE,selection='pooled val Brier',ablation='identical features and shared parameter heads; independent ancestor-closed random-variable replicas, identical local marginals; one binding supervision term per original slot; only chain loss uses product of marginals')
    out=root/'advanced_v1/A1-U/formal_controlled_noshare_1205_v1'/core.digest(cfg)[:16]
    print('FORMAL_A1_CONTROLLED_NOSHARE_PREFLIGHT_PASS api_calls=0',json.dumps(dict(train_snapshots=len(tr),val_snapshots=len(va),models_to_train=3,output=str(out))),flush=True)
    if preflight:return
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';need(not cp.exists() or core.read(cp)==cfg,'config drift');core.atomic(cp,cfg);runs=[]
        for seed in SEEDS:
            sub=out/f'seed_{seed}'
            def train(tmp):
                net,h=b.fit(NAME,tr,va,seed,verbose=True);_,m,rr,_=b.eval_groups(net,va,NAME);torch.save(net.state_dict(),tmp/'model.pt');core.atomic(tmp/'history.json',h);f.formal.ef.atomic_lines(tmp/'validation_predictions.jsonl',rr);core.atomic(tmp/'validation_metrics.json',m)
            f.save_run(sub,train);h=core.read(sub/'history.json');m=core.read(sub/'validation_metrics.json');rr=core.rows(sub/'validation_predictions.jsonl');groups[NAME,seed]=b.metrics(va,rr)[1];runs.append(dict(seed=seed,parameters=h['parameters'],selected_epoch=h['selected_epoch'],metrics=m));print('RESULT',seed,[(ds,m[ds]['state_brier'],m[ds]['macro_f1'],m[ds]['chain']['brier']) for ds in DS],flush=True)
        agg={ds:{name:{k:dict(mean=float(np.mean(v)),sample_std=float(np.std(v,ddof=1))) for k in ('state_brier','macro_f1','accuracy','chain.brier') if (v:=[dict(f.scalars(m[ds]))[k] for m in ms])} for name,ms in [('joint19',list(original.values())),(NAME,[r['metrics'] for r in runs])]} for ds in (*DS,'all')}
        need(all(core.sha(root/k)==v for k,v in sources.items()),'source changed');result=dict(status='FORMAL_A1_CONTROLLED_NOSHARE_COMPLETE',api_calls=0,config=cfg,runs=runs,aggregate=agg,paired_joint_minus_controlled_brier=ci(groups,va),output_sha256={str(p.relative_to(out)):core.sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ('report.json','run.lock') and not any(x.startswith('.partial_') for x in p.relative_to(out).parts)},notes=['New controlled ablation only. Old no_share19 remains a separate feature/loss-weight intervention.','The common local marginal computation is an exact optimization, not a shared random variable used in the ablation chain. No global q is exported for this ablation.','Fixed A1 main and A2 weights unchanged. No end-to-end no-sharing action retraining or online rollout claimed.','Validation-only silver reference, original qid masks.'])
        core.atomic(out/'report.json',result);print(json.dumps({k:result[k] for k in ('status','api_calls','aggregate','paired_joint_minus_controlled_brier')},indent=2),flush=True);print('REPORT:',out/'report.json',flush=True)

def selftest():
    torch.set_num_threads(1);install();torch.manual_seed(42)
    for k in (0,1,3,6):
        n=k+1;I=torch.zeros(n,k,dtype=torch.bool);J=I.clone();Pa=torch.zeros(k,k,dtype=torch.bool)
        for j in range(k):I[j+1,j]=True;J[j,j]=J[j+1,j]=True
        for j in range(1,k):Pa[j,j-1]=True
        theta=torch.rand(k,2);s=torch.rand(n);o=core.infer(theta,s,I,J,Pa);ps=[]
        for i in range(n):
            ix=set(torch.where(J[i])[0].tolist())
            for j in range(k-1,-1,-1):
                if j in ix:ix.update(torch.where(Pa[j])[0].tolist())
            ix=torch.tensor(sorted(ix),dtype=torch.long);z=core.infer(theta[ix],s[i:i+1],I[i:i+1,ix],J[i:i+1,ix],Pa[ix][:,ix]);ps.append(z['p'][0])
        need(torch.allclose(torch.stack(ps),o['p'],atol=2e-6),'local replica mismatch')
    def toy(i):
        d=dict(qid=f'q{i}',snapshot_id=f's{i}',dataset=DS[i%2],split='train' if i<6 else 'val',ids=['a','b'],bs=['x'],u=torch.rand(2,19),v=torch.rand(1,19),I=torch.tensor([[False],[True]]),J=torch.ones(2,1,dtype=torch.bool),Pa=torch.zeros(1,1,dtype=torch.bool),by=torch.tensor([1]),fy=torch.tensor([1,0]),zy=torch.tensor([2,1]),structure={});return d
    ds=[toy(i) for i in range(8)];net=make(NAME);o=f.lib.forward(net,ds[0]);a=terms(o,ds[0]);z=terms(predict(net,ds[0]),ds[0]);need(all(a[k][1]==z[k][1] for k in a),'loss counts differ');need(all(torch.allclose(a[k][0],z[k][0]) for k in a if k!='chain_bce'),'nonchain loss differs');need(not torch.allclose(o['C'],o['C_ind']),'degenerate test')
    n,h=b.fit(NAME,ds[:6],ds[6:],42,max_epochs=2);_,m,rr,g=b.eval_groups(n,ds[6:],NAME);need(h['parameters']==1379 and m['all']['n_states']==4 and len(rr)==2,'fit/export failure');print('FORMAL_A1_CONTROLLED_NOSHARE_SELFTEST_PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');p.add_argument('--preflight-only',action='store_true');a=p.parse_args();selftest() if a.self_test else main(a.root.resolve(),a.preflight_only)
