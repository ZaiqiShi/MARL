#!/usr/bin/env python3
"""Mentor 1205 A1-U development training on frozen batch data, no API/test access.
Run --root ROOT for full read-only preflight, --write for 3-seed joint and Flat
baselines, --stage oof --write for strictly train-only nested epoch selection.
Existing artifacts and source code are read only. CPU deterministic execution.
"""
import argparse, collections, copy, json, math, os, random, shutil, tempfile, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn import __version__ as sklearn_version
from sklearn.metrics import roc_auc_score, average_precision_score
import a1u_1205 as core
import a1u_train_1205 as trainlib
import a0d_events_features_1205 as ef

VERSION='advanced-a1u-batch-train-1205-v1'
FEATURE_REPORT='advanced_v1/A1-U/batch_features_1205_v1/a35777a99e5a0f43/report.json'
SEEDS=trainlib.SEEDS
need=core.need
KEYS=('binding_bce','fact_bce','state_ce','chain_bce')
MODELS=('joint19','flat19','flat13')

def index(rows,key):
    z={r[key]:r for r in rows};need(len(z)==len(rows),'duplicate '+key);return z

def convert(row,l,policy):
    for key in ('qid','split','dataset','snapshot_id'):
        need(row[key]==l[key],'feature/label identity mismatch '+key)
    p=l['payload'];meta=row['structure'];ids=[x['fact_id'] for x in p['facts']];bs=p['bridge_slot_ids'];n,k=len(ids),len(bs)
    need(n>0 and k<=core.MAX_K and len(set(ids))==n and len(set(bs))==k,'invalid dimensions or duplicate IDs')
    need(ids==row['fact_order'] and bs==row['bridge_order'],'feature order mismatch')
    fm=index(meta['facts'],'fact_id');sm=index(meta['slots'],'slot_id');ps=index(p['slots'],'slot_id')
    need(set(fm)==set(ids) and set(sm)==set(bs)==set(ps),'structure coverage')
    I=[];J=[];O=[];Pa=[]
    for f in p['facts']:
        m=fm[f['fact_id']];i,o,j=map(set,(f['I'],f['O'],f['J']))
        need(j==i|o and i<=set(bs) and o<=set(bs) and all(set(m[x])==set(f[x]) for x in ('I','O','J')) and m['node_id']==f['node_id'],'I/O/J or node mismatch')
        I.append([e in i for e in bs]);O.append([e in o for e in bs]);J.append([e in j for e in bs])
    for e in bs:
        m=sm[e];s=ps[e];prod=[f['fact_id'] for f in p['facts'] if e in f['O']];cons=[f['fact_id'] for f in p['facts'] if e in f['I']];pa={x for f in p['facts'] if e in f['O'] for x in f['I']}
        need(len(prod)==1 and bool(cons) and set(m['producer_fact_ids'])==set(s['producer_fact_ids'])==set(prod) and set(m['consumer_fact_ids'])==set(s['consumer_fact_ids'])==set(cons) and set(m['parent_slot_ids'])==set(s['parent_slot_ids'])==pa,'invalid slot links')
        Pa.append([x in pa for x in bs])
    I,O,J,Pa=[torch.tensor(a,dtype=torch.bool).reshape(r,k) for a,r in ((I,n),(O,n),(J,n),(Pa,k))]
    need(not bool(Pa.triu().any()),'not topological')
    u=torch.tensor(row['feature_u'],dtype=torch.float32).reshape(n,19);v=torch.tensor(row['feature_v'],dtype=torch.float32).reshape(k,19)
    for x in (u,v):
        need(bool(torch.isfinite(x).all()),'nonfinite features');a,b=x[:,13::2],x[:,14::2]
        need(bool(((a==0)|(a==1)).all() and ((b==0)|(b==1)).all() and (a<=b).all()),'invalid known/value pair')
    for j in range(k):need(torch.allclose(v[j,:13],u[J[:,j],:13].mean(0),atol=1e-6,rtol=0),'slot mean mismatch')
    by,fy,zy,conf=core.targets(l,policy,ids,bs,I,J);need(not conf,'unmasked positive conflict')
    z=l['policies'][policy];zs=index(z['states'],'fact_id');mapping={None:-1,'B':0,'M':1,'S':2}
    need(zy.tolist()==[mapping[zs[i]['state']] for i in ids],'derived state mismatch')
    need(all(x in (-1,0,1) for x in by.tolist()+fy.tolist()),'invalid binary label')
    need([int(fy[i]>=0 and (by[J[i]]==1).all()) for i in range(n)]==[zs[i]['fact_bce_mask'] for i in ids],'fact BCE mask mismatch')
    cy=int((fy==1).all()) if bool((fy>=0).all()) else None;need(cy==z['chain_label'],'chain label mismatch')
    return dict(qid=l['qid'],snapshot_id=l['snapshot_id'],split=l['split'],dataset=l['dataset'],ids=ids,bs=bs,u=u,v=v,I=I,O=O,J=J,Pa=Pa,by=by,fy=fy,zy=zy,structure=meta)

def load(root,policy):
    # Full replay of frozen labels, original cohort, graph routing and old UQ.
    pp,ll,cohort,_,hashes,recs=ef.source(root);step=ef.load_step09(root);old,hh=ef.legacy_jobs(root,step);hashes.update(hh);hashes['09_collect_uncertainty_features.py']=core.sha(root/'09_collect_uncertainty_features.py')
    ri=index(recs,'qid');plans=[ef.route(p,ri[p['qid']],old[p['snapshot_id']],step) for p in pp]
    cfg=dict(version=ef.VERSION,script_sha256=core.sha(Path(ef.__file__)),core_sha256=core.sha(Path(core.__file__)),source_sha256={k:v for k,v in hashes.items() if 'batch_labels_' not in k and 'offline_feedback' not in k and 'actions.jsonl' not in k},model=ef.MODEL,endpoint=ef.ENDPOINT,local_temperature=.7,local_max_tokens=2048,checks_temperature=0,checks_max_tokens=4096,local_prompt=step.LOCAL,checks_prompt=core.PROMPT,selection=[p['snapshot_id'] for p in plans],plans_sha256=ef.h.digest(plans))
    rp=root/FEATURE_REPORT;rep=core.read(rp);need(rep['complete'] is True and rep['config']==cfg and core.read(rp.parent/'config.json')==cfg,'feature provenance/config mismatch');need(rp.parent.name==ef.h.digest(cfg)[:16],'feature config directory mismatch')
    fp=rp.parent/'online_features.jsonl';need(core.sha(fp)==rep['output_sha256'][fp.name],'feature export hash mismatch');fr=index(core.rows(fp),'snapshot_id');li=index(ll,'snapshot_id');need(list(fr)==list(li)==cfg['selection'],'selection mismatch')
    good=collections.defaultdict(list);bad=[];counts=collections.Counter();shard_hashes={}
    for p in plans:
        sid=p['snapshot_id'];f=rp.parent/'snapshots'/(sid+'.json');r=core.read(f);shard_hashes[sid]=core.sha(f);need(r['plan_sha256']==ef.h.digest(p),'plan hash mismatch');need('feature' in r,'unfinished feature shard')
        j=dict(payload=dict(question=p['public_payload']['question'],graph=p['feature_graph'],visible_evidence=p['public_payload']['visible_evidence']));tasks={}
        if p['base13'] is None:
            for node in p['feature_graph']['nodes']:tasks['local_'+node['id']]=(step.LOCAL,step.payload(j,node['id']))
        tasks['checks']=(core.PROMPT,p['public_payload']);need(set(tasks)==set(r['calls']),'feature call coverage')
        draws={};checks=None
        for key,(prompt,payload) in tasks.items():
            c=r['calls'][key];need(c['input']==payload and c['prompt_sha256']==ef.h.digest([{'role':'system','content':prompt},{'role':'user','content':ef.h.canonical(payload)}]),'feature request mismatch');need(c['status'] in ('ok','invalid_output','invalid_response') and c['served_model']==ef.MODEL,'invalid feature call status/model');counts[c['status']]+=1
            if c['status']=='ok':
                need(c['finish_reason']=='stop','incomplete response');x=json.loads(c['raw_reply']);parsed=ef.check_parse(x,payload) if key=='checks' else step.valid(x,'local',payload);need(parsed==c['parsed'],'raw feature replay mismatch')
                if key=='checks':checks=parsed
                else:draws[key[6:]]=parsed
        if checks is None:checks=ef.check_parse({},p['public_payload'])
        result=ef.feature_record(p,draws,checks,step);need(result==r['feature'],'feature shard reconstruction mismatch')
        row=dict(qid=p['qid'],split=p['split'],dataset=p['dataset'],snapshot_id=sid,structure=p['structure'],route=p['route'],**result);need(row==fr[sid],'feature export replay mismatch')
        if row['status']=='feature_ready':good[row['split']].append(convert(row,li[sid],policy))
        else:bad.append({k:row[k] for k in ('qid','snapshot_id','split','dataset','status','route')})
    need(len(fr)==532 and sum(map(len,good.values()))==531 and len(bad)==1 and dict(counts)==rep['summary']['call_status_counts'],'unexpected frozen feature coverage')
    tr,va=good['train'],good['val'];need(not {d['qid'] for d in tr}&{d['qid'] for d in va},'split overlap');need(len(tr)+len(va)==531 and all(d['split']==s for s,dd in good.items() for d in dd),'split mismatch')
    for q in {d['qid'] for d in tr+va}:
        group=[d for d in tr+va if d['qid']==q];need(all(d['structure']==group[0]['structure'] for d in group),'schema drift across snapshots')
    hashes[str(rp.relative_to(root))]=core.sha(rp);hashes[str(fp.relative_to(root))]=core.sha(fp)
    cov={}
    for sp,ds in ((s,d) for s in ('train','val') for d in ('hotpotqa','musique')):
        cc=[r for r in cohort if r['split']==sp and r['dataset']==ds];dd=[r for r in good[sp] if r['dataset']==ds];qids={r['qid'] for r in dd};lc=collections.Counter()
        for d in dd:
            lc.update('state_'+str(x) for x in d['zy'].tolist());lc['binding_bce']+=sum(int(d['by'][k]>=0 and (d['by'][d['Pa'][k]]>=0).all()) for k in range(len(d['bs'])));lc['fact_bce']+=sum(int(d['fy'][i]>=0 and (d['by'][d['J'][i]]==1).all()) for i in range(len(d['ids'])));lc['chain_bce']+=int((d['fy']>=0).all())
        cov[sp+'/'+ds]=dict(original_questions=len(cc),ready_questions=len(qids),ready_snapshots=len(dd),label_counts=dict(lc),not_ready_qids=sorted({r['qid'] for r in cc}-qids))
    return tr,va,dict(by_split_dataset=cov,failed_features=bad,all_original_questions=cohort,source_sha256=hashes,feature_shard_hashes_sha256=ef.h.digest(shard_hashes),call_status_counts=dict(counts))

class Flat(nn.Module):
    def __init__(self,dim):
        super().__init__();self.dim=dim;self.net=nn.Sequential(nn.Linear(dim,32),nn.ReLU(),nn.Linear(32,3))
    def forward(self,u):return self.net(u[:,:self.dim]).softmax(-1)

def make(name):return core.A1U() if name=='joint19' else Flat(int(name[4:]))
def predict(net,d,name):
    if name=='joint19':return trainlib.forward(net,d)
    p=net(d['u']);return dict(p=p,C_ind=p[:,2].prod(),F=p[:,2].mean())
def terms(net,d,name):
    o=predict(net,d,name)
    if name=='joint19':
        t,c=core.loss_terms(o,d['by'],d['fy'],d['zy'],d['J'],d['Pa']);need(not c,'unmasked conflict');return t
    z=d['zy'];v=z>=0;p=o['p'];return {'state_ce':(-p[v,z[v]].clamp_min(core.EPS).log().sum(),int(v.sum()))}

def epoch(net,opt,data,rng,name):
    groups=collections.defaultdict(list)
    for d in data:groups[d['qid']].append(d)
    qids=sorted(groups);rng.shuffle(qids);net.train();steps=0
    for start in range(0,len(qids),trainlib.BATCH):
        batch=[d for q in qids[start:start+trainlib.BATCH] for d in groups[q]];loss,_=core.average_losses([terms(net,d,name) for d in batch])
        if loss is None:continue
        need(bool(torch.isfinite(loss)),'nonfinite loss');opt.zero_grad();loss.backward();need(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None),'nonfinite grad');opt.step();need(trainlib.finite(net),'nonfinite params');steps+=1
    return steps

@torch.no_grad()
def evaluate(net,data,name,save=False):
    net.eval();tt=[];briers=[];rr=[]
    for d in data:
        o=predict(net,d,name);p=o['p'];need(bool(torch.isfinite(p).all() and (p>=0).all()) and float((p.sum(-1)-1).abs().max())<1e-6,'invalid p')
        if name=='joint19':
            need(abs(float(o['q'].sum())-1)<1e-6 and bool((o['r'][~o['m']]==0).all()),'invalid q/r');t,c=core.loss_terms(o,d['by'],d['fy'],d['zy'],d['J'],d['Pa']);need(not c,'unmasked conflict');tt.append(t)
        else:
            z=d['zy'];v=z>=0;tt.append({'state_ce':(-p[v,z[v]].clamp_min(core.EPS).log().sum(),int(v.sum()))})
        z=d['zy'];v=z>=0;briers.extend(((p[v]-torch.nn.functional.one_hot(z[v],3))**2).sum(-1).tolist())
        if save:
            row=dict(qid=d['qid'],snapshot_id=d['snapshot_id'],split=d['split'],dataset=d['dataset'],fact_order=d['ids'],bridge_order=d['bs'],structure=d['structure'],feature_u=d['u'].tolist(),feature_v=d['v'].tolist(),p_BMS=p.tolist(),C_ind=float(o['C_ind']),F=float(o['F']))
            if name=='joint19':row.update({k:o[k].tolist() for k in ('b','q','r','theta','s','binding_prob')},C=float(o['C']))
            rr.append(row)
    loss,parts=core.average_losses(tt);m=dict(loss=float(loss) if loss is not None else None,loss_parts={k:float(v) for k,v in parts.items()},loss_counts={k:sum(t[k][1] for t in tt) for k in tt[0]},state_brier=float(np.mean(briers)) if briers else None)
    return m,rr

def fit(name,tr,va,seed,max_epochs=trainlib.EPOCHS,verbose=False):
    torch.manual_seed(seed);rng=random.Random(seed);net=make(name);opt=torch.optim.AdamW(net.parameters(),lr=trainlib.LR,weight_decay=trainlib.WD);hist=[];best=None;best_epoch=0;best_score=math.inf;steps=0
    initial=evaluate(net,tr,name)[0];need(initial['loss'] is not None,'no train supervision');need(not va or evaluate(net,va,name)[0]['state_brier'] is not None,'no val supervision')
    for ep in range(1,max_epochs+1):
        steps+=epoch(net,opt,tr,rng,name);t=evaluate(net,tr,name)[0];v=evaluate(net,va,name)[0] if va else None;hist.append(dict(epoch=ep,train=t,val=v))
        if va:
            score=v['state_brier'];need(score is not None and math.isfinite(score),'invalid val score')
            if score<best_score:best_score=score;best_epoch=ep;best=copy.deepcopy(net.state_dict())
        if verbose and (ep==1 or ep%10==0):print(name,'seed',seed,'epoch',ep,'train loss',round(t['loss'],5),'val Brier',None if not v else round(v['state_brier'],5),flush=True)
        if va and ep-best_epoch>=trainlib.PATIENCE:break
    if va:net.load_state_dict(best)
    need(steps>0,'no optimizer steps');return net,dict(seed=seed,model=name,epochs_run=len(hist),selected_epoch=best_epoch if va else len(hist),optimizer_steps=steps,initial_train=initial,final_train=evaluate(net,tr,name)[0],selected_validation=evaluate(net,va,name)[0] if va else None,history=hist,parameters=sum(p.numel() for p in net.parameters()))

def binary(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float);n=len(y);both=n>0 and len(np.unique(y))==2
    return dict(n=n,positive_rate=float(y.mean()) if n else None,brier=float(np.mean((p-y)**2)) if n else None,auroc=float(roc_auc_score(y,p)) if both else None,auprc=float(average_precision_score(y,p)) if both else None)
def ece(y,p):
    if not len(y):return None
    conf=p.max(1);ok=(p.argmax(1)==y);bins=np.minimum((conf*10).astype(int),9)
    return float(sum(np.mean(bins==i)*abs(float(ok[bins==i].mean())-float(conf[bins==i].mean())) for i in range(10) if (bins==i).any()))
def metrics(data,rows):
    di=index(data,'snapshot_id');yy=[];pp=[];by=[];bp=[];fy=[];fp=[];cy=[];cp=[];ci=[];qr=[];joint=bool(rows and 'C' in rows[0]);groups=collections.defaultdict(lambda:[0.,0])
    for r in rows:
        d=di[r['snapshot_id']];z=d['zy'].numpy();p=np.asarray(r['p_BMS']);v=z>=0;yy.extend(z[v]);pp.extend(p[v]);b=((p[v]-np.eye(3)[z[v]])**2).sum(-1);g=groups[d['qid']];g[0]+=float(b.sum());g[1]+=len(b)
        if bool((d['fy']>=0).all()):
            cy.append(int((d['fy']==1).all()));ci.append(r['C_ind']);qr.append(float((1-p[:,2]).max()));
            if joint:cp.append(r['C'])
        if joint:
            b=d['by'].numpy();vv=b>=0;by.extend(b[vv]);bp.extend(np.asarray(r['binding_prob'])[vv]);f=d['fy'].numpy();vv=(d['fy']>=0)&((d['by'][None,:]==1)|(~d['J'])).all(-1);fy.extend(f[vv.numpy()]);fp.extend(np.asarray(r['s'])[vv.numpy()])
    y=np.asarray(yy,dtype=int);p=np.asarray(pp,dtype=float).reshape(-1,3);pred=p.argmax(1) if len(y) else np.array([],dtype=int);cls={}
    for i,k in enumerate('BMS'):
        tp=int(((pred==i)&(y==i)).sum());a=int((pred==i).sum());b=int((y==i).sum());cls[k]=dict(support=b,predicted=a,precision=tp/a if a else None,recall=tp/b if b else None,f1=2*tp/(a+b) if a+b else 0.,ovr=binary(y==i,p[:,i]))
    m=dict(n_states=len(y),state_brier=float(np.mean(((p-np.eye(3)[y])**2).sum(1))) if len(y) else None,macro_f1=float(np.mean([v['f1'] for v in cls.values()])) if len(y) else None,accuracy=float(np.mean(pred==y)) if len(y) else None,ece10_top_label=ece(y,p),classes=cls,node_missing=binary(y!=2,1-p[:,2]),chain_ind=binary(cy,ci),graph_incomplete_max_risk=binary(1-np.asarray(cy),qr),wrong_S_rate_given_predicted_S=float(np.mean(y[pred==2]!=2)) if (pred==2).any() else None)
    if joint:m.update(binding=binary(by,bp),conditional_fact=binary(fy,fp),chain=binary(cy,cp))
    return m,dict(groups)

def eval_groups(net,data,name):
    basic,rr=evaluate(net,data,name,True);full,g=metrics(data,rr);out=dict(all=full)
    for ds in ('hotpotqa','musique'):
        subset=[r for r in rr if r['dataset']==ds]
        if subset:out[ds]=metrics(data,subset)[0]
    return basic,out,rr,g

def bootstrap(run_groups):
    # Node-weighted state Brier difference; sample original qids, all versions
    # together, average across the same three seeds before quantile estimation.
    out={}
    for b in ('flat19','flat13'):
        q=sorted(set(run_groups[('joint19',SEEDS[0])])&set(run_groups[(b,SEEDS[0])]))
        q=[i for i in q if run_groups[('joint19',SEEDS[0])][i][1]>0];need(bool(q),'empty bootstrap')
        delta=[];counts=[]
        for i in q:
            a=[run_groups[('joint19',s)][i] for s in SEEDS];c=[run_groups[(b,s)][i] for s in SEEDS];need(len({x[1] for x in a+c})==1,'unequal bootstrap mask');delta.append(np.mean([x[0]-y[0] for x,y in zip(a,c)]));counts.append(a[0][1])
        d=np.asarray(delta);n=np.asarray(counts);rng=np.random.default_rng(42);idx=rng.integers(0,len(q),size=(2000,len(q)));v=d[idx].sum(1)/n[idx].sum(1);out['joint19_minus_'+b]=dict(delta=float(d.sum()/n.sum()),ci95=np.quantile(v,[.025,.975]).tolist(),n_questions=len(q),replicates=2000)
    return out

def summarize(runs):
    out={}
    for name in MODELS:
        rr=[r for r in runs if r['model']==name];out[name]={}
        for k in ('state_brier','macro_f1','accuracy','ece10_top_label'):
            a=[r['validation_metrics']['all'][k] for r in rr];out[name][k]=dict(mean=float(np.mean(a)),sample_std=float(np.std(a,ddof=1)),seeds=a)
    return out

def grouped_folds(data,seed):
    # Dataset-stratified, deterministic and grouped by qid, no labels in split.
    allq={d['qid']:d['dataset'] for d in data};out=[set() for _ in range(5)]
    for ds in sorted(set(allq.values())):
        q=sorted(i for i,x in allq.items() if x==ds);random.Random(seed).shuffle(q)
        for i,x in enumerate(q):out[i%5].add(x)
    need(set.union(*out)==set(allq) and sum(map(len,out))==len(allq) and all(out),'invalid folds');return out

def oof(tr,seed,out):
    rows=[];notes=[]
    for j,hold in enumerate(grouped_folds(tr,42)):
        pool=[d for d in tr if d['qid'] not in hold];target=[d for d in tr if d['qid'] in hold];allq={d['qid']:d['dataset'] for d in pool};inner=set()
        for ds in sorted(set(allq.values())):
            q=sorted(i for i,x in allq.items() if x==ds);random.Random(4200+j).shuffle(q);need(len(q)>=2,'insufficient inner data');inner.update(q[:max(1,len(q)//5)])
        a=[d for d in pool if d['qid'] not in inner];b=[d for d in pool if d['qid'] in inner];need(not (set(allq)&hold) and not (inner&hold),'OOF leakage')
        _,h=fit('joint19',a,b,seed);net,h2=fit('joint19',pool,[],seed,max_epochs=h['selected_epoch']);_,rr=evaluate(net,target,'joint19',True)
        for r in rr:r.update(fold=j,seed=seed)
        rows+=rr;notes.append(dict(fold=j,fit_qids=sorted(allq),inner_selection_qids=sorted(inner),inner_fit_qids=sorted(set(allq)-inner),heldout_qids=sorted(hold),selected_epoch=h['selected_epoch'],inner_history=h['history'],refit_history=h2['history']))
        if out:torch.save(net.state_dict(),out/f'fold_{j}.pt')
        print('OOF',seed,'fold',j,'fit qids',len(allq),'heldout qids',len(hold),'epoch',h['selected_epoch'],flush=True)
    need(len(rows)==len(tr) and set(index(rows,'snapshot_id'))=={d['snapshot_id'] for d in tr},'OOF coverage mismatch');return rows,notes

def self_test():
    core.self_test();tr=[];va=[]
    for i in range(12):
        q=f'q{i}';split='train' if i<10 else 'val';ds='hotpotqa' if i%2==0 else 'musique';b=i%2;f=int(i%3!=0) if b else 0
        # Includes a second snapshot of each qid; one K=0 fixture.
        for j in range(2):
            k=int(i!=0);ids=['f1','f2'];bs=['e1'] if k else [];I=[[],['e1']] if k else [[],[]];O=[['e1'],[]] if k else [[],[]];J=[sorted(set(a+c)) for a,c in zip(I,O)];facts=[dict(fact_id=x,node_id='s0'+str(z+1),I=I[z],O=O[z],J=J[z]) for z,x in enumerate(ids)];slots=[dict(slot_id='e1',parent_slot_ids=[],producer_fact_ids=['f1'],consumer_fact_ids=['f2'])] if k else [];vals=[b,f] if k else [0,1];states=['S' if b else 'M','S' if f and b else 'M' if b else 'B'] if k else ['M','S'];u=[[float(i%2)]+[0.]*18,[float(j)]+[0.]*18];v=[[sum(x[c] for x in u)/2 for c in range(19)]] if k else [];base=dict(qid=q,snapshot_id=q+str(j),split=split,dataset=ds);r=dict(**base,structure=dict(facts=facts,slots=slots),fact_order=ids,bridge_order=bs,feature_u=u,feature_v=v);l=dict(**base,payload=dict(facts=facts,slots=slots,bridge_slot_ids=bs),policies={'primary_dev':dict(bindings=[dict(id='e1',label=b,mask=1)] if k else [],facts=[dict(id=x,label=y,mask=1) for x,y in zip(ids,vals)],states=[dict(fact_id=x,state=s,fact_bce_mask=int(bool(b) or not k)) for x,s in zip(ids,states)],chain_label=int(all(vals)))})
            (tr if split=='train' else va).append(convert(r,l,'primary_dev'))
    for name in MODELS:
        net,h=fit(name,tr,va,42,max_epochs=2);_,m,rr,g=eval_groups(net,va,name);need(h['optimizer_steps']==2 and m['all']['n_states']==8 and len(g)==2 and len(rr)==4,'fit/metrics fixture failed')
    folds=grouped_folds(tr,42);need(len(folds)==5 and all(len(f)==2 for f in folds),'grouped fold test')
    # Full OOF tiny fixture, reduce epochs only in test; restore constants.
    e=trainlib.EPOCHS;original=globals()['fit']
    try:
        globals()['fit']=lambda name,tr,va,seed,max_epochs=e,verbose=False:original(name,tr,va,seed,min(2,max_epochs),verbose)
        r,n=oof(tr,42,None);need(len(r)==20 and len(n)==5,'OOF fixture failed')
    finally:globals()['fit']=original
    print('SELF-TEST PASS: batch I/O/J mapping, K=0, joint/Flat optimization, metrics, grouped nested OOF (synthetic)',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--write',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--stage',choices=['train','oof'],default='train');ap.add_argument('--policy',choices=['primary_dev','conservative'],default='primary_dev');a=ap.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.self_test:self_test();return
    root=a.root.resolve();tr,va,prov=load(root,a.policy);pre=dict(status='PREFLIGHT_PASS',policy=a.policy,ready_train_snapshots=len(tr),ready_val_snapshots=len(va),by_split_dataset=prov['by_split_dataset'],failed_features=prov['failed_features'],api_calls=0);print(json.dumps(pre,indent=2,ensure_ascii=False),flush=True)
    if not a.write:return
    config=dict(version=VERSION,stage=a.stage,policy=a.policy,source_sha256=prov['source_sha256'],feature_shard_hashes_sha256=prov['feature_shard_hashes_sha256'],code_sha256={Path(m.__file__).name:core.sha(Path(m.__file__)) for m in (core,trainlib,ef,ef.lab,ef.h)},script_sha256=core.sha(Path(__file__)),torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn_version,device='cpu',threads=1,deterministic=True,seeds=list(SEEDS),batch_questions=trainlib.BATCH,lr=trainlib.LR,weight_decay=trainlib.WD,max_epochs=trainlib.EPOCHS,patience=trainlib.PATIENCE,selection='validation_state_brier' if a.stage=='train' else 'inner_training_only_state_brier_then_refit',models=list(MODELS) if a.stage=='train' else ['joint19'])
    out=root/'advanced_v1/A1-U'/('batch_fit_1205_v1' if a.stage=='train' else 'batch_oof_1205_v1')/core.digest(config)[:16];need(not out.exists(),'output exists, no overwrite');out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.run_',dir=out.parent));print('WORKDIR:',tmp,flush=True);runs=[];groups={};t0=time.monotonic()
    try:
        core.atomic(tmp/'config.json',config);core.atomic(tmp/'coverage.json',prov)
        for seed in SEEDS:
            if a.stage=='oof':
                sub=tmp/f'seed_{seed}';sub.mkdir();rr,notes=oof(tr,seed,sub);ef.atomic_lines(sub/'oof_predictions.jsonl',rr);core.atomic(sub/'folds.json',notes);runs.append(dict(seed=seed,snapshots=len(rr),folds=len(notes)));continue
            for name in MODELS:
                sub=tmp/name/f'seed_{seed}';sub.mkdir(parents=True);net,h=fit(name,tr,va,seed,verbose=True);basic,m,rr,g=eval_groups(net,va,name);groups[(name,seed)]=g;torch.save(net.state_dict(),sub/'model.pt');core.atomic(sub/'history.json',h);ef.atomic_lines(sub/'validation_predictions.jsonl',rr);core.atomic(sub/'validation_metrics.json',m);runs.append(dict(**{k:v for k,v in h.items() if k!='history'},validation_metrics=m));print('RESULT',name,seed,'epoch',h['selected_epoch'],'Brier',m['all']['state_brier'],'Macro-F1',m['all']['macro_f1'],flush=True)
        summary=dict(status='BATCH_DEVELOPMENT_TRAIN_PASS' if a.stage=='train' else 'TRAIN_ONLY_OOF_PASS',api_calls=0,ready_train_snapshots=len(tr),ready_val_snapshots=len(va),elapsed_seconds=time.monotonic()-t0,runs=runs)
        if a.stage=='train':summary.update(aggregate=summarize(runs),paired_qid_bootstrap=bootstrap(groups))
        need(all(core.sha(root/k)==v for k,v in prov['source_sha256'].items()),'source changed during training');outputs={str(p.relative_to(tmp)):core.sha(p) for p in sorted(tmp.rglob('*')) if p.is_file()};core.atomic(tmp/'report.json',dict(config=config,summary=summary,output_sha256=outputs,notes=['Development silver reference only; no human audit or independent whole-question sufficiency labels.','All three models use identical valid state masks and snapshots. Flat uses CE only, so comparison is not a pure structure ablation; flat19 vs flat13 isolates input augmentation under same architecture.','Complete chain probabilities for Flat are independent products only.','Actual fallback, original baseline retraining, no-sharing ablation, calibration and formal test not performed.','OOF never reads validation data for model optimization or epoch selection; provenance preflight verifies both frozen splits.','Three seed and bootstrap intervals describe development validation, not final test inference.']))
        tmp.rename(out);print('OUTPUT:',out,flush=True);print(json.dumps({k:v for k,v in summary.items() if k!='runs'},indent=2),flush=True)
    except BaseException:
        print('INCOMPLETE artifacts retained:',tmp,flush=True);raise
if __name__=='__main__':main()
