#!/usr/bin/env python3
"""Read-only formal validation calibration diagnostics; no API, training or test.
Temperature scaling on exported probabilities, NOT a calibrated structural kernel.
Five qid folds within validation for diagnostic metrics, full-validation fit saved.
"""
import argparse, collections, hashlib, json, math, os
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, average_precision_score

SEEDS=(42,43,44); DS=('hotpotqa','musique')
A1='advanced_v1/A1-U/formal_fit_1205_v1/04a6d05de962f953'
A2='advanced_v1/A2-T/formal_fit_1205_v1'
A3='advanced_v1/A3-C/formal_full_rollout_1205_v1/63803abddf7e77ce/report.json'
LAB='advanced_v1/A0-D/formal_val_supervision_1205_v1/ea36bdafd106ea08/snapshot_labels.jsonl'
EVENT='advanced_v1/A0-D/formal_events_1205_v1/9b7556cb85a3f1be/offline_events.jsonl'
A1MOD=('joint19','flat19','flat13','cflat13','cdual13','no_share19')
A2MOD=('persistence','matrix17','matrix_aug','direct_aug','joint_no_match','joint_no_event','joint_full','joint_no_share')
Z={None:-1,'B':0,'M':1,'S':2}

def need(ok,msg):
    if not ok: raise ValueError(msg)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def atomic(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(t,p)
def index(rr,k):
    d={k(r):r for r in rr};need(len(d)==len(rr),'duplicate reference');return d

def scale(p,t):
    # Preserve impossible events (zero mass); never fabricate a positive event.
    p=np.asarray(p,dtype=float);need(p.ndim==2 and np.isfinite(p).all() and (p>=-1e-7).all() and np.allclose(p.sum(1),1,atol=5e-6,rtol=0),'probability input')
    p=np.clip(p,0,1);v=np.full_like(p,-np.inf);np.log(p,out=v,where=p>0);v=v/t;v-=v.max(1,keepdims=True);v=np.exp(v);return v/v.sum(1,keepdims=True)
def nll(y,p):return float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-12)).mean())
def fit(y,p):
    need(len(y)>0,'empty calibration fit')
    # Bound temperature to [0.1,10]; compare identity to optimizer result.
    res=minimize_scalar(lambda l:nll(y,scale(p,math.exp(l))),bounds=(-math.log(10),math.log(10)),method='bounded',options={'xatol':1e-7});need(res.success,'temperature fit failed');t=math.exp(res.x)
    return t if nll(y,scale(p,t))<nll(y,scale(p,1))-1e-10 else 1.
def bins(y,p):
    k=np.minimum((p*10).astype(int),9);n=len(y);out=[]
    for i in range(10):
        m=k==i;nn=int(m.sum());out.append(dict(bin=i,count=nn,mean_probability=float(p[m].mean()) if nn else None,observed_rate=float(y[m].mean()) if nn else None))
    e=sum(r['count']*abs(r['mean_probability']-r['observed_rate']) for r in out if r['count'])/n if n else None
    return e,out
def metrics(y,p):
    if not len(y):return dict(n=0)
    k=p.shape[1];oh=np.eye(k)[y];pred=p.argmax(1);e,bb=bins((pred==y).astype(float),p.max(1));cl={}
    for i in range(k):
        z=y==i;pos=int(z.sum());pr=pred==i;tp=int((z&pr).sum());ce,cb=bins(z.astype(float),p[:,i]);both=0<pos<len(y)
        cl[str(i)]=dict(positives=pos,positive_rate=pos/len(y),brier=float(np.mean((p[:,i]-z)**2)),ece10=ce,auroc=float(roc_auc_score(z,p[:,i])) if both else None,auprc=float(average_precision_score(z,p[:,i])) if both else None,precision=tp/int(pr.sum()) if pr.any() else None,recall=tp/pos if pos else None,reliability=cb)
    return dict(n=len(y),brier=float(np.mean(((p-oh)**2).sum(1))) if k!=2 else float(np.mean((p[:,1]-y)**2)),nll=nll(y,p),ece10_top_label=e,accuracy=float((pred==y).mean()),reliability_top_label=bb,classes=cl)

def calibrate(rr,folds):
    # rr = (dataset, qid, y, probability vector); repeated actions stay together.
    if not rr:return None
    ds=np.asarray([r[0] for r in rr]);q=np.asarray([r[1] for r in rr]);y=np.asarray([r[2] for r in rr],dtype=int);p=np.asarray([r[3] for r in rr],dtype=float);p=scale(p,1);need(((y>=0)&(y<p.shape[1])).all(),'label range')
    f=np.array([folds[x] for x in q]);o=np.zeros_like(p);temps={}
    for i in range(5):
        h=f==i
        if not h.any():continue
        need((~h).any(),'insufficient qids for calibration');t=fit(y[~h],p[~h]);o[h]=scale(p[h],t);temps[str(i)]=t
    need(np.allclose(o.sum(1),1),'OOF coverage')
    return dict(temperature_full_validation=fit(y,p),fold_temperatures=temps,by_dataset={d:dict(n_qids=len(set(q[ds==d])),raw=metrics(y[ds==d],p[ds==d]),crossfit_calibrated=metrics(y[ds==d],o[ds==d])) for d in DS})

def add(out,key,r,y,p):
    if y is None or int(y)<0:return
    need(r['split']=='val' and r['dataset'] in DS,'nonvalidation row');out[key].append((r['dataset'],r['qid'],int(y),list(p)))
def binadd(out,key,r,y,p):add(out,key,r,y,[1-float(p),float(p)])

def a1_records(pred,labels):
    out=collections.defaultdict(list)
    for r in pred:
        l=labels[r['snapshot_id']];need(all(l[k]==r[k] for k in ('qid','dataset','split','snapshot_id')),'A1 identity');pol=l['policies']['primary_dev'];ids=r['fact_order'];bs=r['bridge_order'];fs=index(pol['facts'],lambda x:x['id']);ss=index(pol['states'],lambda x:x['fact_id']);bb=index(pol['bindings'],lambda x:x['id']);need(set(fs)==set(ss)==set(ids) and set(bb)==set(bs),'A1 order')
        need(len(r['p_BMS'])==len(ids),'A1 probability length')
        for i,k in enumerate(ids):
            p=r['p_BMS'][i];s=ss[k];f=fs[k];add(out,'state_BMS',r,Z[s['state']],p)
            if f['mask']:binadd(out,'fact_support_marginal',r,f['label'],p[2])
            if 's' in r and s['fact_bce_mask']:binadd(out,'fact_support_conditional',r,f['label'],r['s'][i])
        if 'binding_prob' in r:
            need(len(r['binding_prob'])==len(bs),'binding length')
            for i,k in enumerate(bs):
                if bb[k]['mask']:binadd(out,'binding_marginal',r,bb[k]['label'],r['binding_prob'][i])
            # Conditional binding BCE on known parent readiness, same A1 mask.
            sm=index(r['structure']['slots'],lambda x:x['slot_id'])
            for i,k in enumerate(bs):
                pa=[bb[x] for x in sm[k]['parent_slot_ids']]
                if bb[k]['mask'] and all(x['mask'] for x in pa):binadd(out,'binding_conditional',r,bb[k]['label'],r['theta'][i][int(all(x['label']==1 for x in pa))])
        for k in ('C','C_ind'):
            if k in r:binadd(out,k,r,pol['chain_label'],r[k])
    return out

def a2_records(pred,events):
    out=collections.defaultdict(list)
    for r in pred:
        e=events[r['qid'],r['stage']];need(all(e[k]==r[k] for k in ('qid','dataset','split','stage','before_snapshot_id','after_snapshot_id','agent','round')),'A2 identity');pol=e['policies']['primary_dev'];fs=index(pol['facts'],lambda x:x['id']);bs=index(pol['bindings'],lambda x:x['id']);ids=r['fact_order'];need(set(fs)==set(ids) and set(bs)==set(r['bridge_order']),'A2 order')
        for i,k in enumerate(ids):
            x=fs[k];p=r['p_BMS'][i];j=np.asarray(r['joint'][i],dtype=float);p0=np.asarray(r['prior_BMS'][i],dtype=float);need(j.shape==(3,3) and np.allclose(j.sum(0),p,atol=5e-6,rtol=0) and np.allclose(j.sum(1),p0,atol=5e-6,rtol=0),'joint marginal mismatch');a=Z[x['before_state']];b=Z[x['after_state']];add(out,'post_BMS',r,b,p)
            if x['after_support'] in (0,1):binadd(out,'post_fact_support',r,x['after_support'],p[2])
            if a>=0 and b>=0:
                add(out,'joint_transition_9',r,a*3+b,j.reshape(-1))
                for src,dst,name in ((0,1,'B_to_M'),(1,2,'M_to_S')):
                    binadd(out,name+'_joint',r,int(a==src and b==dst),j[src,dst])
                    if a==src and p0[src]>1e-6:binadd(out,name+'_given_pre',r,int(b==dst),np.clip(j[src,dst]/p0[src],0,1))
            if 'g' in r and x['support_event_bce_mask']:binadd(out,'support_event_conditional',r,x['after_support'],r['g' if x['before_support']==0 else 'keep'][i])
        if 'tau' in r:
            for i,k in enumerate(r['bridge_order']):
                x=bs[k]
                if x['binding_event_bce_mask']:binadd(out,'binding_event_conditional',r,x['after'],r['tau'][i][x['before']][x['parent_after_ready']])
        for k in ('C','C_ind'):binadd(out,k,r,pol['after_chain_label'],r[k])
    return out

def aggregate(runs):
    res={}
    for model,rr in runs.items():
        res[model]={}
        for key in sorted(set.intersection(*(set(x) for x in rr.values()))):
            res[model][key]={}
            for ds in DS:
                res[model][key][ds]={}
                for variant in ('raw','crossfit_calibrated'):
                    vals=[x[key]['by_dataset'][ds][variant] for x in rr.values()];out={}
                    for metric in ('brier','nll','ece10_top_label','accuracy'):
                        v=[x.get(metric) for x in vals];v=[x for x in v if x is not None];out[metric]=dict(mean=float(np.mean(v)) if v else None,sample_std=float(np.std(v,ddof=1)) if len(v)>1 else None,n_seeds=len(v))
                    out['n']=vals[0]['n'];res[model][key][ds][variant]=out
    return res

def selftest():
    p=np.array([[.9,.1,0],[.3,.6,.1],[0,0,1.]])
    need(np.allclose(scale(p,1),p) and (scale(p,2)[p==0]==0).all(),'scale invariant')
    rr=[(DS[i%2],f'q{i}',i%2,[.9,.1] if i%2==0 else [.6,.4]) for i in range(20)];f={f'q{i}':i%5 for i in range(20)};r=calibrate(rr,f);need(all(r['by_dataset'][d]['raw']['n']==10 for d in DS),'coverage')
    need(metrics(np.array([0,1]),np.array([[.8,.2],[.3,.7]]))['brier']>.0,'binary brier')
    print('FORMAL_A5_CALIBRATION_SELFTEST_PASS')

def main(root):
    sources={}
    def track(p,expected=None):
        h=sha(p);need(expected is None or h==expected,'hash mismatch '+str(p));sources[str(p.relative_to(root))]=h;return p
    fp=track(root/A3);fr=read(fp);need(fr['status']=='FORMAL_A3_FULL_FIXED_ROLLOUT_COMPLETE','full rollout source');hs=fr['config']['sources']
    candidates=[k for k in hs if k.startswith(A2+'/') and k.endswith('/report.json')];need(len(candidates)==1,'A2 report identity');ap=track(root/candidates[0],hs[candidates[0]]);ar=read(ap);need(ar['status']=='FORMAL_A2_TRAIN_COMPLETE' and ar['config']['seeds']==list(SEEDS) and set(ar['config']['models'])==set(A2MOD),'A2 report')
    ss=ar['config']['source_sha256'];af=track(root/A1/'fit_report.json',ss[A1+'/fit_report.json']);a=read(af);need(a['status']=='FORMAL_A1_TRAIN_COMPLETE' and a['config']['seeds']==list(SEEDS) and set(a['config']['models'])==set(A1MOD),'A1 report')
    labels=index(rows(track(root/LAB,ss[LAB])),lambda r:r['snapshot_id']);events=index([r for r in rows(track(root/EVENT,ss[EVENT])) if r['split']=='val'],lambda r:(r['qid'],r['stage']))
    need(all(r['split']=='val' for r in labels.values()),'label split')
    # A single deterministic stratified qid fold assignment shared across targets and models.
    qds={r['qid']:r['dataset'] for r in labels.values()};need(all(qds[r['qid']]==r['dataset'] for r in events.values()),'event qid identity');folds={}
    for d in DS:
        qs=sorted(q for q,v in qds.items() if v==d);np.random.default_rng(42).shuffle(qs);folds.update({q:i%5 for i,q in enumerate(qs)})
    print('FORMAL_A5_CALIBRATION_PREFLIGHT_PASS api_calls=0',flush=True)
    runs={}
    for level,models in (('A1',A1MOD),('A2',A2MOD)):
        expected=None
        for model in models:
            name=level+'/'+model;runs[name]={}
            for seed in SEEDS:
                pre=f'{model}/seed_{seed}/';fn='validation_predictions.jsonl'
                if level=='A1':
                    sub=root/A1/pre;mp=track(sub/'done.json',ss.get(str((sub/'done.json').relative_to(root))));manifest=read(mp);p=track(sub/fn,manifest[fn]);rr=rows(p);keyset={r['snapshot_id'] for r in rr};need(len(rr)==len(keyset)==864,'A1 cohort');data=a1_records(rr,labels)
                else:
                    p=track(ap.parent/(pre+fn),ar['output_sha256'][pre+fn]);rr=rows(p);keyset={(r['qid'],r['stage']) for r in rr};need(len(rr)==len(keyset)==2916,'A2 cohort');data=a2_records(rr,events)
                if expected is None:expected=keyset
                need(expected==keyset,'common evaluation cohort mismatch')
                runs[name][str(seed)]={k:calibrate(v,folds) for k,v in data.items() if v};print('CALIBRATED',name,seed,flush=True)
    cfg=dict(version='formal-a5-calibration-1205-v1',sources=sources,script_sha256=sha(Path(__file__)),seeds=list(SEEDS),folds=folds,policy='primary_dev',fit='pooled validation qid five-fold cross-fit; NLL temperature in [0.1,10]; full validation temperature saved for future diagnostic test; structural zeros preserved',scope='marginal probability diagnostics only, independent target calibrators not a coherent joint posterior; no application to policy')
    out=root/'advanced_v1/A5-E/formal_calibration_1205_v1'/digest(cfg)[:16];report=out/'report.json';ag=aggregate(runs);rep=dict(status='FORMAL_A5_CALIBRATION_COMPLETE',api_calls=0,config=cfg,runs=runs,aggregate=ag,notes=['Automatic silver labels only; independent whole-question sufficiency absent.','Each binary target uses conventional binary Brier; 3/9-class Brier sums over classes.','Cross-fit calibration on validation is diagnostic, not independent final test. Separate marginal calibrators must not be combined into a new structural posterior.','No weights, original predictions, thresholds or collaboration results modified.'])
    if report.exists():need(read(report)==rep,'existing calibration report mismatch')
    else:atomic(report,rep)
    for name in ('A1/joint19','A2/joint_full'):
        for target in ('state_BMS','post_BMS','joint_transition_9','C','C_ind','B_to_M_joint','M_to_S_joint'):
            if target not in ag[name]:continue
            for ds in DS:
                d=ag[name][target][ds];print(name,target,ds,json.dumps(d,ensure_ascii=False),flush=True)
    print('FORMAL_A5_CALIBRATION_COMPLETE api_calls=0',flush=True);print('REPORT:',report,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest() if a.self_test else main(a.root.resolve())
