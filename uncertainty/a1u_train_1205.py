#!/usr/bin/env python3
"""1205 A1-U optimizer, grouped training, validation selection and 5-fold OOF.
Default: seed-only in-sample optimizer smoke. No API. Formal mode requires
separate feature reports and offline labels from frozen train/val question sets.
Never feeds saved untrained probabilities or truth into model inputs.
"""
import argparse, copy, hashlib, json, math, random, tempfile, shutil
from collections import defaultdict, Counter
from pathlib import Path
import torch
import a1u_1205 as core

VERSION = 'advanced-a1u-train-1205-v1'
SEEDS = (42,43,44)
LR, WD, BATCH, EPOCHS, PATIENCE = 1e-3,1e-4,16,100,10

def require(c, m):
    if not c: raise ValueError(m)

def index(xs, key):
    d={x[key]:x for x in xs}; require(len(d)==len(xs),'duplicate '+key); return d

def read(p): return core.read(p)
def sha(p): return core.sha(p)
def aslist(t): return t.detach().cpu().tolist()

def load_pair(report_path, labels_path, split, allowed, policy, root=None):
    d=read(report_path); labels=index(core.rows(labels_path),'snapshot_id')
    require(d['offline_label_sha256']==sha(labels_path),'offline label hash mismatch')
    require(d['config']['version']==core.VERSION and d['config']['script_sha256']==sha(Path(core.__file__)),'A1-U source/version mismatch')
    require(d['summary']['feature_dim']==19 and d['summary']['network_parameters']==1379 and d['summary']['optimizer_steps']==0,'expected frozen feature export, not a trained report')
    require(d['summary']['online_checks_mode']=='fresh_frozen_llm','real online enhanced checks required')
    if root is not None:
        for k,v in d['config']['source_sha256'].items():
            p=root/k; require(p.is_file() and sha(p)==v,'feature provenance mismatch: '+k)
    rr=index(d['records'],'snapshot_id'); require(set(rr)==set(labels)==set(d['config']['selection']),'feature/label selection mismatch')
    data=[]
    for sid,r in rr.items():
        l=labels[sid]; qid=r['qid']; require(qid==l['qid'] and l['split']==split and qid in allowed,'qid/split mismatch: '+qid)
        ids,bs,I,O,J,Pa,meta=core.structure(l['payload'])
        require(ids==r['fact_order'] and bs==r['bridge_order'],'structure ordering mismatch')
        for k in ('facts','slots'):
            require(len(meta[k])==len(r['structure'][k]) and all(all(y.get(a)==b for a,b in x.items()) for x,y in zip(meta[k],r['structure'][k])),'I/O/J or parent mismatch')
        u=torch.tensor(r['feature_u'],dtype=torch.float32).reshape(len(ids),19);v=torch.tensor(r['feature_v'],dtype=torch.float32).reshape(len(bs),19)
        for z in (u,v):
            require(bool(torch.isfinite(z).all()),'nonfinite feature')
            a,b=z[:,13::2],z[:,14::2];require(bool(((a==0)|(a==1)).all() and ((b==0)|(b==1)).all() and (a<=b).all()),'invalid value/known flags')
        for j in range(len(bs)):
            require(bool(torch.allclose(v[j,:13],u[J[:,j],:13].mean(0),atol=1e-6,rtol=0)),'slot features must average all J-related facts')
        by,fy,zy,conflicts=core.targets(l,policy,ids,bs,I,J)
        require(not conflicts,'unresolved I/O/J conflicts: '+str(conflicts))
        require(all(bool(((z>=-1)&(z<=m)).all()) for z,m in [(by,1),(fy,1),(zy,2)]),'invalid labels')
        require(zy.tolist()==r['coverage'][policy]['states'],'state derivation mismatch')
        data.append(dict(qid=qid,snapshot_id=sid,split=split,ids=ids,bs=bs,u=u,v=v,I=I,J=J,Pa=Pa,by=by,fy=fy,zy=zy,structure=r['structure']))
    require(bool(data),'empty feature export');return data

def forward(net,d):return net(d['u'],d['v'],d['I'],d['J'],d['Pa'])
def terms(net,d):
    o=forward(net,d); t,c=core.loss_terms(o,d['by'],d['fy'],d['zy'],d['J'],d['Pa']);require(not c,'unmasked conflict');return t

def finite(net):return all(bool(torch.isfinite(p).all()) for p in net.parameters())

def train_epoch(net,opt,data,rng):
    groups=defaultdict(list)
    for d in data:groups[d['qid']].append(d)
    qids=sorted(groups);rng.shuffle(qids);net.train();steps=0
    for start in range(0,len(qids),BATCH):
        batch=[d for q in qids[start:start+BATCH] for d in groups[q]]
        loss,_=core.average_losses([terms(net,d) for d in batch]);
        if loss is None:continue
        require(bool(torch.isfinite(loss)),'nonfinite loss');opt.zero_grad();loss.backward()
        require(all(bool(torch.isfinite(p.grad).all()) for p in net.parameters() if p.grad is not None),'nonfinite gradient')
        opt.step();require(finite(net),'nonfinite parameters');steps+=1
    return steps

@torch.no_grad()
def evaluate(net,data,save=False):
    net.eval(); ts=[]; rec=[]; pred=[]; true=[]; metrics=defaultdict(list); maxerr=0.
    for d in data:
        o=forward(net,d);t,c=core.loss_terms(o,d['by'],d['fy'],d['zy'],d['J'],d['Pa']);require(not c,'label conflict');ts.append(t)
        p=o['p']; err=max(float((p.sum(-1)-1).abs().max()),abs(float(o['q'].sum())-1));maxerr=max(maxerr,err);require(err<1e-6 and bool((p>=0).all()) and bool((o['r'][~o['m']]==0).all()),'probability invariant')
        z=d['zy'];valid=z>=0
        if bool(valid.any()):
            pred.extend(p[valid].argmax(-1).tolist());true.extend(z[valid].tolist());metrics['state_brier'].extend(((p[valid]-torch.nn.functional.one_hot(z[valid],3))**2).sum(-1).tolist())
        valid=d['by']>=0
        metrics['binding_brier'].extend(((o['binding_prob'][valid]-d['by'][valid])**2).tolist())
        valid=(d['fy']>=0)&((d['by'][None,:]==1)|(~d['J'])).all(-1)
        metrics['conditional_fact_brier'].extend(((o['s'][valid]-d['fy'][valid])**2).tolist())
        if bool((d['fy']>=0).all()):
            y=float(bool((d['fy']==1).all()));metrics['chain_brier'].append((float(o['C'])-y)**2);metrics['chain_ind_brier'].append((float(o['C_ind'])-y)**2)
        if save:
            rec.append(dict(qid=d['qid'],snapshot_id=d['snapshot_id'],split=d['split'],fact_order=d['ids'],bridge_order=d['bs'],structure=d['structure'],feature_u=aslist(d['u']),feature_v=aslist(d['v']),b=aslist(o['b']),q=aslist(o['q']),r=aslist(o['r']),p_BMS=aslist(p),theta=aslist(o['theta']),s=aslist(o['s']),C=float(o['C']),C_ind=float(o['C_ind']),F=float(o['F'])))
    loss,parts=core.average_losses(ts);m={k:sum(v)/len(v) if v else None for k,v in metrics.items()};m['state_brier']=m.get('state_brier');m['chain_brier']=m.get('chain_brier');m['chain_ind_brier']=m.get('chain_ind_brier')
    m['loss']=float(loss) if loss is not None else None;m['loss_parts']={k:float(v) for k,v in parts.items()};m['loss_counts']={k:sum(t[k][1] for t in ts) for k in ts[0]};m['metric_counts']={k:len(v) for k,v in metrics.items()};m['max_normalization_error']=maxerr
    classes={}
    for k,name in enumerate('BMS'):
        tp=sum(x==y==k for x,y in zip(pred,true));pp=pred.count(k);nn=true.count(k)
        classes[name]=dict(support=nn,predicted=pp,precision=tp/pp if pp else None,recall=tp/nn if nn else None,f1=2*tp/(pp+nn) if pp+nn else None)
    fs=[v['f1'] for v in classes.values() if v['f1'] is not None];m.update(classes=classes,macro_f1_available_classes=sum(fs)/len(fs) if fs else None,accuracy=sum(x==y for x,y in zip(pred,true))/len(true) if true else None)
    return m,rec

def fit(train,val,seed,epochs=EPOCHS):
    torch.manual_seed(seed);rng=random.Random(seed);net=core.A1U();opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=WD)
    initial,_=evaluate(net,train);before=[p.detach().clone() for p in net.parameters()];history=[];best=None;best_epoch=None;best_brier=math.inf;steps=0
    require(initial['loss'] is not None,'no valid training supervision')
    if val:require(evaluate(net,val)[0]['state_brier'] is not None,'no validation BMS labels')
    for ep in range(1,epochs+1):
        steps+=train_epoch(net,opt,train,rng);tr,_=evaluate(net,train);va=evaluate(net,val)[0] if val else None;history.append(dict(epoch=ep,train=tr,val=va))
        if val:
            b=va['state_brier'];require(b is not None and math.isfinite(b),'invalid val Brier')
            if b<best_brier:best_brier=b;best=copy.deepcopy(net.state_dict());best_epoch=ep
            if ep-best_epoch>=PATIENCE:break
    if val:net.load_state_dict(best)
    require(steps>0 and any(not torch.equal(x,y) for x,y in zip(before,net.parameters())),'optimizer did not update parameters')
    final,_=evaluate(net,train);vfinal=evaluate(net,val)[0] if val else None
    return net,dict(seed=seed,epochs_run=len(history),selected_epoch=best_epoch if val else len(history),optimizer_steps=steps,initial_train=initial,final_train=final,selected_validation=vfinal,history=history)

def folds(qids,seed):
    q=sorted(set(qids));require(len(q)>=5,'5-fold OOF needs >=5 distinct training questions');random.Random(seed).shuffle(q);return [set(q[i::5]) for i in range(5)]

def oof(train,val,seed,out=None,epochs=EPOCHS):
    seen=set();allrows=[];notes=[]
    for j,hold in enumerate(folds([d['qid'] for d in train],seed)):
        tr=[d for d in train if d['qid'] not in hold];te=[d for d in train if d['qid'] in hold];fitids={d['qid'] for d in tr}
        require(not (fitids&hold),'OOF qid leakage');net,h=fit(tr,val,seed,epochs);_,r=evaluate(net,te,True)
        for x in r:
            require(x['snapshot_id'] not in seen,'duplicate OOF prediction');seen.add(x['snapshot_id']);x.update(fold=j,seed=seed)
        allrows+=r;notes.append(dict(fold=j,fit_qids=sorted(fitids),heldout_qids=sorted(hold),selected_epoch=h['selected_epoch'],optimizer_steps=h['optimizer_steps'],selected_validation=h['selected_validation']))
        if out:torch.save(net.state_dict(),out/f'fold_{j}.pt')
    require(seen=={d['snapshot_id'] for d in train},'incomplete OOF coverage');return allrows,notes

def self_test():
    torch.set_num_threads(1);core.self_test();g=torch.Generator().manual_seed(8);data=[]
    for i in range(8):
        I=torch.tensor([[0],[1]],dtype=torch.bool);J=torch.ones_like(I);Pa=torch.zeros(1,1,dtype=torch.bool);b=i%2;f=int(i%3!=0) if b else 0
        # Deliberately synthetic separable features; no real labels used.
        u=torch.randn(2,19,generator=g);v=torch.randn(1,19,generator=g);u[:,0]=b;v[:,0]=b
        data.append(dict(qid=f'q{i}',snapshot_id=f's{i}',split='train' if i<6 else 'val',ids=['f01','f02'],bs=['e01'],u=u,v=v,I=I,J=J,Pa=Pa,by=torch.tensor([b]),fy=torch.tensor([b,f if b else -1]),zy=torch.tensor([2 if b else 1,2 if f and b else 1 if b else 0]),structure={}))
    net,h=fit(data[:6],data[6:],42,epochs=3);require(h['optimizer_steps']==3 and h['selected_validation'] is not None,'training fixture failed');r,n=oof(data[:6],data[6:],42,epochs=2);require(len(r)==6 and len(n)==5,'OOF fixture failed');print('SELF-TEST PASS: optimizer, validation-only selection, grouped 5-fold OOF (synthetic)')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');ap.add_argument('--write',action='store_true');ap.add_argument('--policy',choices=['primary_dev','conservative'],default='primary_dev');ap.add_argument('--report',type=Path);ap.add_argument('--train-report',type=Path);ap.add_argument('--train-labels',type=Path);ap.add_argument('--val-report',type=Path);ap.add_argument('--val-labels',type=Path);ap.add_argument('--oof',action='store_true');a=ap.parse_args()
    if a.self_test:self_test();return
    torch.set_num_threads(1);root=a.root.resolve();base=root/'advanced_v1';inp=base/'A0-D/inputs_v1';ir=read(inp/'report.json');require(ir['status']=='PASS','frozen input audit failed');allowed={}
    for sp in ('train','val'):
        p=inp/sp/'questions.jsonl';require(sha(p)==ir['output_sha256'][sp+'/questions.jsonl'],'split manifest hash mismatch');allowed[sp]=set(index(core.rows(p),'qid'))
    require(not allowed['train']&allowed['val'],'split overlap')
    supplied=[a.train_report,a.train_labels,a.val_report,a.val_labels];formal=any(supplied);val=[]
    if formal:
        require(all(supplied) and a.report is None,'provide all four train/val files, no --report');trp,tlp,vp,vlp=[p.resolve() for p in supplied];train=load_pair(trp,tlp,'train',allowed['train'],a.policy,root);val=load_pair(vp,vlp,'val',allowed['val'],a.policy,root);paths=[trp,tlp,vp,vlp];require(len({d['qid'] for d in train})>=5,'need >=5 training questions');require(not {d['qid'] for d in train}&{d['qid'] for d in val},'training/validation leakage')
    else:
        require(not a.oof,'no OOF on three seed questions');er=base/'A0-D/seed_events_v1/report.json';tlp=er.with_name('snapshot_labels.jsonl');ed=read(er);require(sha(tlp)==ed['output_sha256'][tlp.name],'seed labels hash mismatch')
        candidates=[p for p in (base/'A1-U/mentor_1205_v1').glob('*/report.json') if read(p).get('summary',{}).get('online_checks_mode')=='fresh_frozen_llm'];require(a.report is not None or len(candidates)==1,'specify --report when zero/multiple live reports');trp=a.report.resolve() if a.report else candidates[0];train=load_pair(trp,tlp,'train',allowed['train'],a.policy,root);paths=[trp,tlp,er];require(len(train)==5 and len({d['qid'] for d in train})==3,'seed count mismatch')
    config=dict(version=VERSION,core_sha256=sha(Path(core.__file__)),script_sha256=sha(Path(__file__)),source_sha256={str(p):sha(p) for p in paths},policy=a.policy,mode='train_val_development' if formal else 'seed_in_sample_optimizer_smoke',seeds=list(SEEDS),lr=LR,weight_decay=WD,batch_questions=BATCH,max_epochs=EPOCHS,patience=PATIENCE,oof=a.oof,selection_metric='validation_state_brier' if formal else None)
    coverage={sp:dict(qids=len({d['qid'] for d in ds}),snapshots=len(ds),fixed_split_qids=len(allowed[sp]),unprocessed_qids=sorted(allowed[sp]-{d['qid'] for d in ds})) for sp,ds in [('train',train),('val',val)]};out=base/'A1-U'/('train_1205_v1' if formal else 'seed_fit_1205_v1')/core.digest(config)[:16]
    require(not a.write or not out.exists(),'output exists: no overwrite');tmp=None
    if a.write:out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.fit_',dir=out.parent))
    summaries=[]
    try:
        for seed in SEEDS:
            net,h=fit(train,val,seed);seedout=tmp/f'seed_{seed}' if tmp else None
            if seedout:seedout.mkdir();torch.save(net.state_dict(),seedout/'model.pt');core.atomic(seedout/'history.json',h)
            _,pred=evaluate(net,val if formal else train,True)
            if seedout:core.atomic(seedout/'predictions.json',dict(scope='val' if formal else 'train_in_sample_only',records=pred))
            row={k:v for k,v in h.items() if k!='history'}
            if a.oof:
                r,n=oof(train,val,seed,seedout);row['oof_snapshots']=len(r)
                if seedout:core.atomic(seedout/'oof.json',dict(records=r,folds=n))
            summaries.append(row);print('SEED',seed,'steps',row['optimizer_steps'],'train loss',row['initial_train']['loss'],'->',row['final_train']['loss'],'val Brier',None if not val else row['selected_validation']['state_brier'],flush=True)
        result=dict(config=config,coverage=coverage,summary=dict(status='TRAIN_VAL_DEVELOPMENT' if formal else 'SEED_OPTIMIZER_SMOKE_PASS',api_calls=0,questions=coverage['train']['qids'],snapshots=len(train),validation_questions=coverage['val']['qids'],optimizer_steps=sum(x['optimizer_steps'] for x in summaries),runs=summaries),notes=['Seed fit is in-sample only; not a generalization metric.','Labels are silver; no human approval claimed.','No graph fallback or full-split evaluation performed. Missing qids recorded.','OOF uses only other train qids for optimization, fixed validation for epoch selection; held-out train qids never used in fitting.','No independent whole-question sufficiency label yet.'])
        if tmp:core.atomic(tmp/'report.json',result);tmp.rename(out);print('OUTPUT:',out)
        print(json.dumps({k:v for k,v in result['summary'].items() if k!='runs'},indent=2))
    finally:
        if tmp and tmp.exists():shutil.rmtree(tmp)

if __name__=='__main__':main()
