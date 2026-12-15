#!/usr/bin/env python3
'''A1-U formal-development train250/val200; pooled models, three seeds, grouped nested OOF. No API or test. Reuses frozen feature exports.''' 
import argparse, collections, copy, fcntl, json, math, os, random, shutil, tempfile, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import a1u_batch_train_1205 as b
import a1u_1205 as core
import a1u_train_1205 as lib
import a0d_formal_events_1205 as formal

VERSION='formal-a1u-train-1205-v1'
FEATURE='advanced_v1/A1-U/formal_features_1205_v1/bf6188805f1eb9e0/report.json'
EVENT='advanced_v1/A0-D/formal_events_1205_v1/9b7556cb85a3f1be/report.json'
MODELS=('joint19','flat19','flat13','cflat13','cdual13','no_share19')
DS=('hotpotqa','musique'); SEEDS=lib.SEEDS; need=core.need
# Keep the original mathematical kernel, data conversion and grouped optimizer.
old_make,old_predict,old_terms=b.make,b.predict,b.terms
# The original production baseline uses a 16-unit trunk and train-only
# standardization. Refit those architectures on the new silver labels using
# the same mentor-prescribed optimizer/selection as the joint model.
_norm=None
class Original13(nn.Module):
    def __init__(self,dual):
        super().__init__();self.dual=dual;self.net=nn.Sequential(nn.Linear(13,16),nn.ReLU(),nn.Linear(16,2 if dual else 3))
        need(_norm is not None,'train-only normalization required')
        self.register_buffer('mean',_norm[0].clone());self.register_buffer('scale',_norm[1].clone())
    def forward(self,u):
        z=self.net((u[:,:13]-self.mean)/self.scale)
        if not self.dual:return z.softmax(-1)
        r,e=z.sigmoid().unbind(-1);return torch.stack((1-r,r*(1-e),r*e),-1)

def make(name):
    if name in ('cflat13','cdual13'):return Original13(name=='cdual13')
    if name=='no_share19':return core.A1U()
    return old_make(name)

def no_share(net,d):
    # Each necessary fact has independent copies of its J slots and their ancestors.
    # Preserve ancestor dependencies within each replica; do not share random variables
    # across facts. For incident slots use the current fact's base13, with the SAME
    # original public slot checks; ancestors outside J retain original v. Same heads.
    s=net.fact(d['u']).squeeze(-1).sigmoid(); outputs=[]; local=[]
    for i in range(len(s)):
        ids=set(torch.where(d['J'][i])[0].tolist()); ancestor=set(ids)
        for k in sorted(range(len(d['bs'])),reverse=True):
            if k in ancestor:ancestor.update(torch.where(d['Pa'][k])[0].tolist())
        ix=torch.tensor(sorted(ancestor),dtype=torch.long); vv=d['v'][ix].clone(); incident=d['J'][i,ix]
        vv[incident,:13]=d['u'][i,:13]; pa=d['Pa'][ix][:,ix]; j=d['J'][i:i+1,ix]; inp=d['I'][i:i+1,ix]
        z=core.infer(net.binding(vv).sigmoid(),s[i:i+1],inp,j,pa);outputs.append(z['p'][0]); local.append((ix,incident,pa,z))
    p=torch.stack(outputs); c=p[:,2].prod();return dict(p=p,C_ind=c,F=p[:,2].mean(),C=c,local=local,s=s)

def predict(net,d,name):
    if name=='no_share19':return no_share(net,d)
    if name in ('cflat13','cdual13'):
        p=net(d['u']);return dict(p=p,C_ind=p[:,2].prod(),F=p[:,2].mean())
    return old_predict(net,d,name)

def terms(net,d,name):
    if name!='no_share19':return old_terms(net,d,name)
    return local_terms(no_share(net,d),d)

def local_terms(o,d):
    t={k:[] for k in b.KEYS}
    def ce(p,y):return nn.functional.binary_cross_entropy(p.clamp(core.EPS,1-core.EPS),p.new_tensor(float(y)))
    for i,(ix,incident,pa,z) in enumerate(o['local']):
        by=d['by'][ix];fy=d['fy'][i];zy=d['zy'][i]
        for k in torch.where(incident)[0].tolist():
            yy=by[pa[k]]
            if by[k]>=0 and bool((yy>=0).all()):t['binding_bce'].append(ce(z['theta'][k,int(bool((yy==1).all()))],by[k]))
        if fy>=0 and bool((by[incident]==1).all()):t['fact_bce'].append(ce(o['s'][i],fy))
        if zy>=0:t['state_ce'].append(-o['p'][i,zy].clamp_min(core.EPS).log())
    if bool((d['fy']>=0).all()):t['chain_bce'].append(ce(o['C'],int(bool((d['fy']==1).all()))))
    return {k:(torch.stack(v).sum() if v else o['C']*0,len(v)) for k,v in t.items()}

old_evaluate=b.evaluate
@torch.no_grad()
def evaluate(net,data,name,save=False):
    if name!='no_share19':return old_evaluate(net,data,name,save)
    net.eval();tt=[];bs=[];rr=[]
    for d in data:
        o=no_share(net,d);p=o['p'];need(bool(torch.isfinite(p).all() and (p>=0).all()) and float((p.sum(-1)-1).abs().max())<2e-6,'no-share probabilities')
        tt.append(local_terms(o,d));z=d['zy'];v=z>=0;bs.extend(((p[v]-nn.functional.one_hot(z[v],3))**2).sum(-1).tolist())
        if save:rr.append(dict(qid=d['qid'],snapshot_id=d['snapshot_id'],split=d['split'],dataset=d['dataset'],fact_order=d['ids'],bridge_order=d['bs'],structure=d['structure'],feature_u=d['u'].tolist(),feature_v=d['v'].tolist(),p_BMS=p.tolist(),C_ind=float(o['C_ind']),F=float(o['F'])))
    loss,parts=core.average_losses(tt);return dict(loss=float(loss) if loss is not None else None,loss_parts={k:float(v) for k,v in parts.items()},loss_counts={k:sum(t[k][1] for t in tt) for k in tt[0]},state_brier=float(np.mean(bs)) if bs else None),rr

# Existing fit/epoch/OOF resolve globals in b at runtime; unchanged joint kernel.
b.make=make;b.predict=predict;b.terms=terms;b.evaluate=evaluate
old_fit=b.fit
def fit(name,tr,va,seed,max_epochs=lib.EPOCHS,verbose=False):
    global _norm
    if name in ('cflat13','cdual13'):
        x=torch.cat([d['u'][d['zy']>=0,:13] for d in tr]);need(len(x)>0,'no train rows for normalization')
        mu=x.mean(0);sd=x.std(0,unbiased=False);sd=torch.where(sd<1e-6,torch.ones_like(sd),sd);_norm=(mu,sd)
    try:return old_fit(name,tr,va,seed,max_epochs=max_epochs,verbose=verbose)
    finally:_norm=None
b.fit=fit


def load(root,policy):
    h=formal.h; files={};frp=root/FEATURE;erp=root/EVENT;frep=h.read(frp);erep=h.read(erp)
    need(frep['status']=='FORMAL_A1_FEATURES_COMPLETE' and frep['complete'] and erep['status']=='FORMAL_EVENTS_COMPLETE','incomplete sources')
    need(frp.parent.name==h.digest(frep['config'])[:16] and erp.parent.name==h.digest(erep['config'])[:16],'config directory mismatch')
    for rp,rep in ((frp,frep),(erp,erep)):
        files[str(rp.relative_to(root))]=h.sha(rp)
        for k,v in rep['output_sha256'].items():
            p=rp.parent/k;need(h.sha(p)==v,'export hash '+str(p));files[str(p.relative_to(root))]=v
    labs={};cohort={};sources=erep['config']['sources'];need(len(sources)==2,'expected train/val reports')
    for rel,sha in sources.items():
        rp=root/rel;need(h.sha(rp)==sha,'label report changed');rep=h.read(rp);sp='train' if rep['status']=='FORMAL_SILVER_LABELS_COMPLETE' else 'val' if rep['status']=='FORMAL_VAL_SILVER_LABELS_COMPLETE' else None;need(sp is not None,'unexpected source')
        a,_=formal.read_source(rp,sp,250 if sp=='train' else 200);files[rel]=sha
        for k in ('snapshot_labels','schemas'):
            fp=rp.parent/(k+'.jsonl');files[str(fp.relative_to(root))]=h.sha(fp)
        for l in a['snapshot_labels']:need(l['snapshot_id'] not in labs,'duplicate sid');labs[l['snapshot_id']]=l
        for c in a['schemas']:need(c['qid'] not in cohort,'duplicate qid');cohort[c['qid']]=dict(qid=c['qid'],dataset=c['dataset'],split=sp,schema_status=c['status'])
    plans=b.index(core.rows(frp.parent/'feature_plans.jsonl'),'snapshot_id');rows=b.index(core.rows(frp.parent/'online_features.jsonl'),'snapshot_id');need(set(plans)==set(rows)==set(labs) and len(rows)==1990 and len(cohort)==900,'coverage mismatch');need(h.digest(list(plans.values()))==frep['config']['plans_sha256'],'plan content hash')
    for k,v in frep['config']['helpers'].items():need(h.sha(Path(formal.__file__).parent/k)==v,'feature helper changed '+k)
    data=collections.defaultdict(list);bad=[];counts=collections.Counter();schemas={}
    for sid,r in rows.items():
        p=plans[sid];sh=frp.parent/'snapshots'/(sid+'.json');z=h.read(sh);need(z['plan_sha256']==h.digest(p),'shard plan mismatch');need(r==dict(**{k:p[k] for k in ('qid','split','dataset','snapshot_id','structure','route')},**z['feature']),'shard export mismatch')
        need(all(r[k]==cohort[r['qid']][k] for k in ('split','dataset')) and cohort[r['qid']]['schema_status']=='auto_released_candidate','cohort mismatch')
        need(schemas.setdefault(r['qid'],r['structure'])==r['structure'],'schema drift');counts[r['split']+'/'+r['dataset']+'/'+r['status']]+=1
        if r['status']=='feature_ready':data[r['split']].append(b.convert(r,labs[sid],policy))
        else:bad.append({k:r[k] for k in ('qid','split','dataset','snapshot_id','status')})
    need(len(data['train'])==1121 and len(data['val'])==864 and len(bad)==5,'unexpected ready coverage')
    need(not {d['qid'] for d in data['train']}&{d['qid'] for d in data['val']},'split leakage')
    cov={}
    for sp in ('train','val'):
        for ds in DS:
            dd=[x for x in data[sp] if x['dataset']==ds];cc=[x for x in cohort.values() if x['split']==sp and x['dataset']==ds];ss=frep['summary'][sp+'/'+ds];need(len(dd)==ss['ready_snapshots'],'report coverage');q={x['qid'] for x in dd};cov[sp+'/'+ds]=dict(fixed_qids=len(cc),ready_qids=len(q),ready_snapshots=len(dd),known_states=sum(int((x['zy']>=0).sum()) for x in dd),not_ready_qids=sorted({x['qid'] for x in cc}-q))
    return data['train'],data['val'],dict(source_sha256=files,coverage=cov,failed_features=bad,cohort=list(cohort.values()),feature_counts=dict(counts))

def scalars(obj,prefix=''):
    for k,v in obj.items():
        key=prefix+k
        if isinstance(v,dict):yield from scalars(v,key+'.')
        elif isinstance(v,(int,float)) and not isinstance(v,bool):yield key,v

def aggregate(runs):
    out={}
    for name in MODELS:
        rr=[r for r in runs if r['model']==name];out[name]={}
        for ds in (*DS,'all'):
            mm=[dict(scalars(r['metrics'][ds])) for r in rr];out[name][ds]={k:dict(mean=float(np.mean([m[k] for m in mm])),sample_std=float(np.std([m[k] for m in mm],ddof=1)),seeds=[m[k] for m in mm]) for k in sorted(set.intersection(*(set(m) for m in mm)))}
    return out

def boot(va,groups):
    out={};qds={d['qid']:d['dataset'] for d in va}
    for ds in (*DS,'all'):
        out[ds]={}
        for name in MODELS[1:]:
            ids=sorted(q for q in groups[('joint19',SEEDS[0])] if (ds=='all' or qds[q]==ds) and groups[('joint19',SEEDS[0])][q][1]>0);need(ids,'empty CI cohort');delta=[];counts=[]
            for q in ids:
                a=[groups['joint19',s][q] for s in SEEDS];c=[groups[name,s][q] for s in SEEDS];need(len({r[1] for r in a+c})==1,'unequal masks');delta.append(np.mean([x[0]-y[0] for x,y in zip(a,c)]));counts.append(a[0][1])
            d=np.asarray(delta);n=np.asarray(counts);ix=np.random.default_rng(42).integers(0,len(ids),(2000,len(ids)));out[ds]['joint19_minus_'+name]=dict(delta=float(d.sum()/n.sum()),ci95=np.quantile(d[ix].sum(1)/n[ix].sum(1),[.025,.975]).tolist(),n_qids=len(ids),replicates=2000)
    return out

def save_run(out,fn):
    if out.exists():
        manifest=core.read(out/'done.json');need(all(core.sha(out/k)==v for k,v in manifest.items()),'saved run hash mismatch');return
    out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.partial_',dir=out.parent))
    try:
        fn(tmp);core.atomic(tmp/'done.json',{str(p.relative_to(tmp)):core.sha(p) for p in tmp.rglob('*') if p.is_file()});tmp.rename(out)
    except BaseException:print('Partial local run retained:',tmp,flush=True);raise

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');p.add_argument('--policy',choices=['primary_dev','conservative'],default='primary_dev');p.add_argument('--stage',choices=['both','fit','oof'],default='both');a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.self_test:selftest();return
    root=a.root.resolve();tr,va,prov=load(root,a.policy);print(json.dumps(dict(status='FORMAL_A1_TRAIN_PREFLIGHT_PASS',api_calls=0,**{k:prov[k] for k in ('coverage','failed_features')}),ensure_ascii=False,indent=2),flush=True)
    cfg=dict(version=VERSION,source_sha256=prov['source_sha256'],code_sha256={Path(m.__file__).name:core.sha(Path(m.__file__)) for m in (core,lib,b,formal)},script_sha256=core.sha(Path(__file__)),policy=a.policy,models=list(MODELS),seeds=list(SEEDS),torch=str(torch.__version__),numpy=np.__version__,sklearn=b.sklearn_version,device='cpu',threads=1,batch_questions=lib.BATCH,lr=lib.LR,wd=lib.WD,epochs=lib.EPOCHS,patience=lib.PATIENCE,selection='pooled_validation_state_brier',oof_selection='train_only_nested',original13='original hidden16 and train-only normalization; new-label refit using mentor optimizer',no_share='independent node-local copies of incident slots and ancestor closure; local incident base13, same public checks; four losses, binding labels counted per incident copy')
    out=root/'advanced_v1/A1-U/formal_fit_1205_v1'/core.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';need(not cp.exists() or core.read(cp)==cfg,'config mismatch');core.atomic(cp,cfg);core.atomic(out/'coverage.json',prov);runs=[];groups={};t0=time.monotonic()
        if a.stage in ('both','fit'):
            for name in MODELS:
                for seed in SEEDS:
                    sub=out/name/f'seed_{seed}'
                    def train(tmp):
                        net,h=b.fit(name,tr,va,seed,verbose=True);_,m,rr,_=b.eval_groups(net,va,name);torch.save(net.state_dict(),tmp/'model.pt');core.atomic(tmp/'history.json',h);formal.ef.atomic_lines(tmp/'validation_predictions.jsonl',rr);core.atomic(tmp/'validation_metrics.json',m)
                    save_run(sub,train);h=core.read(sub/'history.json');m=core.read(sub/'validation_metrics.json');rr=core.rows(sub/'validation_predictions.jsonl');groups[name,seed]=b.metrics(va,rr)[1];runs.append(dict(model=name,seed=seed,parameters=h['parameters'],selected_epoch=h['selected_epoch'],metrics=m));print('RESULT',name,seed,[(ds,round(m[ds]['state_brier'],6)) for ds in DS],flush=True)
            ag=aggregate(runs);ci=boot(va,groups);core.atomic(out/'fit_report.json',dict(status='FORMAL_A1_TRAIN_COMPLETE',api_calls=0,policy=a.policy,config=cfg,runs=runs,aggregate=ag,paired_qid_bootstrap=ci,notes=['Silver development targets; no independent whole-question sufficiency.','Joint, matched Flat13/19, original-architecture C-Flat/C-Dual refit, and no-share ablation on common ready snapshots. No-share uses independent local copies with node-specific base13 and shared head parameters; binding supervision per incident copy.','No probability calibration fitted or applied, no original B1/B5/semantic entropy acquisition, no full-cohort fallback evaluation.','All models pooled across datasets; validation results stratified. OOF uses training-only inner selection.']));print(json.dumps(dict(status='FORMAL_A1_TRAIN_COMPLETE',metrics={name:{ds:{k:ag[name][ds][k] for k in ('state_brier','macro_f1','accuracy','ece10_top_label')} for ds in DS} for name in MODELS},paired_qid_bootstrap=ci),indent=2),flush=True)
        if a.stage in ('both','oof'):
            need((out/'fit_report.json').exists(),'run fit first');notes=[]
            for seed in SEEDS:
                sub=out/'oof'/f'seed_{seed}'
                def foldrun(tmp):
                    rr,nn=b.oof(tr,seed,tmp);formal.ef.atomic_lines(tmp/'oof_predictions.jsonl',rr);core.atomic(tmp/'folds.json',nn)
                save_run(sub,foldrun);rr=core.rows(sub/'oof_predictions.jsonl');nn=core.read(sub/'folds.json');need(len(rr)==len(tr) and {r['snapshot_id'] for r in rr}=={d['snapshot_id'] for d in tr},'OOF coverage');notes.append(dict(seed=seed,snapshots=len(rr),folds=len(nn)))
            core.atomic(out/'oof_report.json',dict(status='FORMAL_A1_TRAIN_ONLY_OOF_COMPLETE',api_calls=0,config=cfg,runs=notes));print(json.dumps(dict(status='FORMAL_A1_TRAIN_ONLY_OOF_COMPLETE',runs=notes),indent=2),flush=True)
        need(all(core.sha(root/k)==v for k,v in prov['source_sha256'].items()),'source changed');print('OUTPUT:',out,'elapsed_seconds:',time.monotonic()-t0,flush=True)

def selftest():
    core.self_test();data=[]
    for i in range(12):
        k=i%2;u=torch.zeros((2,19));u[:,0]=torch.tensor([0.,1.]);v=u.mean(0,keepdim=True) if k else torch.zeros((0,19));I=torch.tensor([[False],[True]]) if k else torch.zeros((2,0),dtype=torch.bool);J=torch.ones_like(I);Pa=torch.zeros((k,k),dtype=torch.bool);by=torch.tensor([i%3!=0],dtype=torch.long) if k else torch.zeros(0,dtype=torch.long);fy=torch.tensor([1,0]) if k and by[0] else torch.tensor([0,0]) if k else torch.tensor([1,0]);zy=torch.tensor([2,1]) if not k or by[0] else torch.tensor([1,0]);d=dict(qid=f'q{i}',snapshot_id=f's{i}',split='train' if i<10 else 'val',dataset=DS[i%2],ids=['f1','f2'],bs=['e1'] if k else [],u=u,v=v,I=I,J=J,Pa=Pa,by=by,fy=fy,zy=zy,structure={});data.append(d)
    tr,va=data[:10],data[10:]
    for name in MODELS:
        net,h=b.fit(name,tr,va,42,max_epochs=2);_,m,rr,g=b.eval_groups(net,va,name);need(len(rr)==2 and m['all']['n_states']==4 and h['optimizer_steps']==2,'fit test');print('MODEL_TEST_PASS',name)
    original=b.fit
    try:
        b.fit=lambda name,tr,va,seed,max_epochs=100,verbose=False:original(name,tr,va,seed,min(2,max_epochs),verbose)
        rr,nn=b.oof(tr,42,None);need(len(rr)==10 and len(nn)==5,'oof test')
    finally:b.fit=original
    print('FORMAL_A1_SELF_TEST_PASS (synthetic, zero API)')
if __name__=='__main__':main()
