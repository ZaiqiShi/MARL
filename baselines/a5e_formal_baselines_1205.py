#!/usr/bin/env python3
'''Fixed validation: B1, conservative public B->M rule, exact cached B5 and SE.
No API, training or test. Missing samples are listed for later bounded acquisition.
'''
import argparse, collections, math, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
import a5e_formal_calibration_1205 as c

FEATURE='advanced_v1/A1-U/formal_features_1205_v1/bf6188805f1eb9e0/report.json'
CAL='advanced_v1/A5-E/formal_calibration_1205_v1/3815535eb2d1cf33/report.json'
need=c.need; DS=c.DS; SEEDS=c.SEEDS; Z=c.Z

def first(u):
    p=np.asarray(u[:3],dtype=float)[::-1]
    need(p.shape==(3,) and np.isin(p,[0,1]).all() and p.sum()==1,'B1 first draw')
    return p

def unlock(p,inputs,checks):
    # Conservative fixed rule: all required input slots have unique, located
    # candidate, and known no competing candidate. Never creates S; no labels.
    if p[0]==1 and inputs and all(checks[x]==[1,1,1,1,0,1] for x in inputs):
        return np.array([0.,1.,0.])
    return p.copy()

def validated(step,job,key,kind,p):
    r=job.get('calls',{}).get(key)
    if not r or r.get('status')!='ok' or r.get('input')!=p:return None
    need(r['served_model']=='qwen3.8-flash' and r['finish_reason']=='stop','legacy model/finish')
    need(r['prompt_sha256']==step.pilot.digest(step.ref.messages(step.PROMPTS[kind],p)),'legacy request hash')
    import json
    z=step.valid(json.loads(r['raw_reply']),kind,p);need(z==r['output'],'legacy parse mismatch')
    return z

def cached(step,plan,old,b1):
    pp=plan['public_payload'];j={'payload':{k:pp[k] for k in ('question','visible_evidence')}};j['payload']['graph']=plan['feature_graph']
    ids=[f['fact_id'] for f in pp['facts']];b5={};tasks=[];g=[]
    def task(kind,key,p,**kw):
        tasks.append(dict(snapshot_id=plan['snapshot_id'],qid=plan['qid'],dataset=plan['dataset'],kind=kind,key=key,payload=p,**kw))
    old=old or {};same=bool(old) and old['qid']==plan['qid'] and old['dataset']==plan['dataset'] and old['payload']['question']==pp['question'] and old['payload']['visible_evidence']==pp['visible_evidence']
    for i,f in enumerate(ids):
        n=plan['fact_to_feature_node'][f];p=step.payload(j,n);draws=[int(b1[i].argmax())]
        # Only reuse additional samples from the verified same first-draw
        # sequence. No borrowing unrelated draws or treating draw0 as five.
        exact=False
        if same and plan['route']=='verified_legacy13':
            z=validated(step,old,'local_'+n+'_0','local',p)
            exact=z is not None and Z[z['state']]==draws[0]
        for a in range(1,5):
            k='local_'+n+'_'+str(a);z=validated(step,old,k,'local',p) if exact else None
            if z is None:task('local',k,p,fact_id=f,sample_index=a)
            else:draws.append(Z[z['state']])
        if len(draws)==5:b5[f]=(np.bincount(draws,minlength=3)/5).tolist()
    p=step.payload(j)
    for a in range(5):
        k='global_'+str(a);z=validated(step,old,k,'global',p) if same else None
        if z is None:task('global',k,p,sample_index=a)
        else:g.append(z['answer'])
    se=None
    if len(g)==5:
        cp=dict(question=pp['question'],answers=g);cl=validated(step,old,'cluster','cluster',cp) if same else None
        if cl is None:task('cluster','cluster',cp)
        else:se=float(step.entropy(cl['clusters'])/math.log(5))
    else:task('cluster','cluster',None,depends_on_global_samples=True)
    return b5,se,tasks

def scores(rr):
    if not rr:return dict(n=0,n_qids=0)
    y=np.array([r[1] for r in rr]);p=np.array([r[2] for r in rr]);m=c.metrics(y,p);m['macro_f1']=float(f1_score(y,p.argmax(1),labels=[0,1,2],average='macro',zero_division=0));m['n_qids']=len({r[0] for r in rr});return m

def risk(rr):
    if not rr:return dict(n=0,n_qids=0)
    y=np.array([r[1] for r in rr]);p=np.array([r[2] for r in rr]);both=len(set(y))==2
    return dict(n=len(y),n_qids=len({r[0] for r in rr}),positive_rate=float(y.mean()),auroc=float(roc_auc_score(y,p)) if both else None,auprc=float(average_precision_score(y,p)) if both else None)

def pair_ci(base,other,other_seeds=None):
    need(len(base)==len(other),'paired mask');g=collections.defaultdict(lambda:[0.,0])
    for i,((q,y,p),(q2,y2,p2)) in enumerate(zip(base,other)):
        need(q==q2 and y==y2,'pair identity');oh=np.eye(3)[y];others=[(q2,y2,p2)] if other_seeds is None else [rr[i] for rr in other_seeds];need(all(q==qq and y==yy for qq,yy,_ in others),'seed pair identity');g[q][0]+=float(((np.asarray(p)-oh)**2).sum()-np.mean([((np.asarray(pp)-oh)**2).sum() for _,_,pp in others]));g[q][1]+=1
    if not g:return None
    d,n=np.array([g[q] for q in sorted(g)]).T;ix=np.random.default_rng(42).integers(0,len(d),(2000,len(d)));v=d[ix].sum(1)/n[ix].sum(1)
    return dict(delta=float(d.sum()/n.sum()),ci95=np.quantile(v,[.025,.975]).tolist(),n_qids=len(d),replicates=2000)

def selftest():
    p=first([0,0,1]);need(p.tolist()==[1,0,0],'order');good={'e':[1,1,1,1,0,1]};need(unlock(p,['e'],good).tolist()==[0,1,0],'unlock');need(np.array_equal(unlock(p,[],good),p),'root unchanged');need(np.array_equal(unlock(p,['e'],{'e':[1,1,1,1,0,0]}),p),'unknown no unlock');need(np.array_equal(unlock(first([1,0,0]),['e'],good),[0,0,1]),'S unchanged')
    a=[('q',1,[0,1,0]),('r',0,[1,0,0])];b=[('q',1,[1,0,0]),('r',0,[1,0,0])];need(scores(a)['brier']==0 and pair_ci(a,b)['delta']==-1,'metric');print('FORMAL_A5_BASELINES_SELFTEST_PASS')

def main(root):
    import a0d_events_features_1205 as ef
    sources={}
    def track(p,h=None):
        z=c.sha(p);need(h is None or z==h,'hash mismatch '+str(p));sources[str(p.relative_to(root))]=z;return p
    cp=track(root/CAL);cr=c.read(cp);need(cr['status']=='FORMAL_A5_CALIBRATION_COMPLETE','calibration incomplete');hs=cr['config']['sources']
    ap=track(root/c.A1/'fit_report.json',hs[c.A1+'/fit_report.json']);ar=c.read(ap);need(ar['status']=='FORMAL_A1_TRAIN_COMPLETE','A1 incomplete');sh=ar['config']['source_sha256']
    fp=track(root/FEATURE,sh[FEATURE]);fr=c.read(fp);need(fr['status']=='FORMAL_A1_FEATURES_COMPLETE' and fr['complete'],'feature incomplete')
    plans=c.index(c.rows(track(fp.parent/'feature_plans.jsonl',fr['output_sha256']['feature_plans.jsonl'])),lambda x:x['snapshot_id']);features=c.index(c.rows(track(fp.parent/'online_features.jsonl',fr['output_sha256']['online_features.jsonl'])),lambda x:x['snapshot_id']);labs=c.index(c.rows(track(root/c.LAB,hs[c.LAB])),lambda x:x['snapshot_id']);need(all(x['split']=='val' for x in labs.values()),'label split')
    preds={}
    for s in SEEDS:
        rel=c.A1+f'/joint19/seed_{s}/validation_predictions.jsonl';preds[s]=c.index(c.rows(track(root/rel,hs[rel])),lambda x:x['snapshot_id'])
    ready={sid for sid,x in features.items() if x['split']=='val' and x['status']=='feature_ready'};need(len(ready)==864 and all(set(x)==ready for x in preds.values()),'common 864 snapshots')
    step=ef.load_step09(root);legacy,oldhash=ef.legacy_jobs(root,step);sources.update(oldhash);track(root/'09_collect_uncertainty_features.py',sh.get('09_collect_uncertainty_features.py'))
    for m in (ef,c):track(Path(m.__file__).resolve())
    print('FORMAL_A5_BASELINES_PREFLIGHT_PASS api_calls=0',flush=True)
    tasks=[];outrows=[];coverage={d:collections.Counter() for d in DS};node=collections.defaultdict(list);whole=collections.defaultdict(list)
    for sid in sorted(ready):
        p=plans[sid];f=features[sid];l=labs[sid];q=f['qid'];ds=f['dataset'];need(all(x['qid']==q and x['dataset']==ds and x['split']=='val' for x in (p,l)),'snapshot identity');ids=f['fact_order'];need(ids==[x['fact_id'] for x in p['public_payload']['facts']],'fact order')
        b1=[first(u) for u in f['feature_u']];checks={e:list(v[13:]) for e,v in zip(f['bridge_order'],f['feature_v'])};rule=[unlock(x,z['I'],checks) for x,z in zip(b1,p['public_payload']['facts'])];b5,se,t=cached(step,p,legacy.get(sid),b1);tasks.extend(t)
        joint={s:preds[s][sid] for s in SEEDS};need(all(r['qid']==q and r['fact_order']==ids and np.array_equal(np.asarray(r['feature_u'],dtype=np.float32),np.asarray(f['feature_u'],dtype=np.float32)) and np.array_equal(np.asarray(r['feature_v'],dtype=np.float32),np.asarray(f['feature_v'],dtype=np.float32)) for r in joint.values()),'prediction features')
        cv=coverage[ds];cv['ready_snapshots']+=1;cv['facts']+=len(ids);cv['B5_cached_facts']+=len(b5);cv['B5_complete_snapshots']+=int(len(b5)==len(ids));cv['SE_complete_snapshots']+=int(se is not None);cv['rule_unlocks']+=int(sum(x[0]==1 and y[1]==1 for x,y in zip(b1,rule)));cv.update('pending_'+x['kind'] for x in t)
        rr=dict(qid=q,dataset=ds,split='val',snapshot_id=sid,fact_order=ids,B1=[x.tolist() for x in b1],B1_rule=[x.tolist() for x in rule],B5=b5,semantic_entropy=se);outrows.append(rr)
        pol=l['policies']['primary_dev'];labels={x['fact_id']:Z[x['state']] for x in pol['states']};need(set(labels)==set(ids),'label order')
        for i,k in enumerate(ids):
            y=labels[k]
            if y<0:continue
            methods={'B1':b1[i],'B1_rule':rule[i],**{f'A1_joint_seed{s}':joint[s]['p_BMS'][i] for s in SEEDS}}
            for m,x in methods.items():node[ds,'all_B1',m].append((q,y,x))
            if k in b5:
                for m,x in {**methods,'B5':b5[k]}.items():node[ds,'matched_B5',m].append((q,y,x))
        cy=pol['chain_label']
        if cy is not None:
            y=1-cy;meth={'B1_max_risk':max(1-x[2] for x in b1),'B1_rule_max_risk':max(1-x[2] for x in rule)}
            for s,r in joint.items():meth[f'A1_max_risk_seed{s}']=1-min(x[2] for x in r['p_BMS']);meth[f'A1_1_minus_C_seed{s}']=1-r['C']
            if len(b5)==len(ids):meth['B5_max_risk']=max(1-x[2] for x in b5.values())
            for m,x in meth.items():
                if m!='B5_max_risk':whole[ds,'all_B1',m].append((q,y,x))
                if 'B5_max_risk' in meth:whole[ds,'matched_B5',m].append((q,y,x))
            if se is not None:
                for m,x in {**meth,'Semantic_Entropy':se}.items():
                    if m!='B5_max_risk':whole[ds,'matched_SE',m].append((q,y,x))
                if 'B5_max_risk' in meth:
                    for m,x in {**meth,'Semantic_Entropy':se}.items():whole[ds,'matched_all',m].append((q,y,x))
    # B1 and rule deterministic. Learned seeds remain separate; paired qid CI
    # uses each model's mean per-example Brier, not ensemble probabilities.
    report={d:dict(coverage=dict(coverage[d]),node={},whole_graph_risk={},paired_rule_minus_B1=pair_ci(node[d,'all_B1','B1_rule'],node[d,'all_B1','B1'])) for d in DS}
    for (d,co,m),r in node.items():report[d]['node'].setdefault(co,{})[m]=scores(r)
    for (d,co,m),r in whole.items():report[d]['whole_graph_risk'].setdefault(co,{})[m]=risk(r)
    for d in DS:
        for co,mm in report[d]['node'].items():
            seed_names=[f'A1_joint_seed{s}' for s in SEEDS];mm['A1_joint_mean_std']={k:dict(mean=float(np.mean([mm[n][k] for n in seed_names])),sample_std=float(np.std([mm[n][k] for n in seed_names],ddof=1))) for k in ('brier','macro_f1','accuracy')}
            learned=[node[d,co,n] for n in seed_names];report[d].setdefault('paired_baseline_minus_A1',{})[co]={m:pair_ci(node[d,co,m],learned[0],learned) for m in ('B1','B1_rule','B5') if m in mm}
    cfg=dict(version='formal-a5-baselines-1205-v1',sources=sources,script_sha256=c.sha(Path(__file__)),split='val',fixed_ready_snapshots=864,policy='primary_dev',rule='B1 B -> M only if all nonempty I slots known unique, located, no competing; otherwise unchanged; no new S',missing_sample_plan='4 extra local samples per fact minus exact verified same-first-draw legacy reuse; five global samples plus cluster minus exact reuse')
    out=root/'advanced_v1/A5-E/formal_baselines_1205_v1'/c.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True);c.atomic(out/'predictions.json',outrows);c.atomic(out/'pending_sample_plan.json',tasks)
    rep=dict(status='FORMAL_A5_CACHED_BASELINES_COMPLETE',api_calls=0,complete_B1_rule=True,complete_B5_SE=not tasks,pending_logical_calls=len(tasks),config=cfg,by_dataset=report,output_sha256={k:c.sha(out/k) for k in ('predictions.json','pending_sample_plan.json')},notes=['Validation structured ready cohort only; B5/SE results on exact cached common masks, not all ready snapshots.','Simple rule is a current-state public binding diagnostic, not a counterfactual action transition model.','Whole graph risk uses silver necessary-fact chain label, not independent question sufficiency.','No training, new sampling, or test. Pending cluster may be unavailable if future draws fail.'])
    c.atomic(out/'report.json',rep)
    for d in DS:
        print(d,'coverage',dict(coverage[d]),flush=True)
        for co,mm in report[d]['node'].items():print(d,co,{m:{k:v.get(k) for k in ('n','brier','macro_f1','accuracy')} for m,v in mm.items()},flush=True)
        for co,mm in report[d]['whole_graph_risk'].items():print(d,co,mm,flush=True)
        print(d,'rule_minus_B1',report[d]['paired_rule_minus_B1'],flush=True)
    print(rep['status'],'api_calls=0 pending_logical_calls=',len(tasks),flush=True);print('REPORT:',out/'report.json',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--self-test',action='store_true');z=a.parse_args();selftest() if z.self_test else main(z.root.resolve())
