#!/usr/bin/env python3
'''A5 dependency control: actual-feedback public binding verification, B->M only.
Read-only validation diagnostics. No candidate forecast, no action ranking,
no API, no train/test. Compare rule and persistence under the same frozen prior.
A2 forecast on the same labels is a reference, NOT equal-information comparison.
'''
import argparse, collections, json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
import a5e_formal_calibration_1205 as c

FEATURE='advanced_v1/A1-U/formal_features_1205_v1/bf6188805f1eb9e0/report.json'
DS=c.DS; SEEDS=c.SEEDS; need=c.need
EXPECTED={'hotpotqa':1525,'musique':1391}
MODELS=('Persistence','Rule-BM','A2-Joint-forecast-reference')


def confirmed(f):
    # [unique candidate value,known, locatable binding value,known,
    # competing candidate value,known], exact A1 public feature convention.
    bs=f['bridge_order'];v=np.asarray(f['feature_v'],dtype=float).reshape(len(bs),19)
    need(np.isin(v[:,13:], [0,1]).all(),'public check encoding')
    need(np.all(v[:,13::2]<=v[:,14::2]),'unknown value must be zero')
    return {k:bool(np.array_equal(row[13:], [1,1,1,1,0,1])) for k,row in zip(bs,v)}


def gates(before,after):
    need(before['qid']==after['qid'] and before['dataset']==after['dataset'] and before['split']==after['split']=='val','snapshot split/identity')
    need(before['structure']==after['structure'] and before['fact_order']==after['fact_order'] and before['bridge_order']==after['bridge_order'],'frozen graph drift')
    b,a=confirmed(before),confirmed(after);facts=c.index(before['structure']['facts'],lambda x:x['fact_id'])
    need(set(facts)==set(before['fact_order']),'structure coverage')
    rows=[]
    for i in before['fact_order']:
        inp=facts[i]['I'];need(set(inp)<=set(b),'input slot identity')
        rows.append(bool(inp and all(a[x] for x in inp) and not all(b[x] for x in inp)))
    return np.array(rows,dtype=bool)


def rule(prior,gate):
    p=np.asarray(prior,dtype=float);gate=np.asarray(gate,dtype=bool)
    need(p.shape==(len(gate),3) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=3e-6,rtol=0),'prior probability')
    j=np.zeros((len(p),3,3));j[:,0,0]=p[:,0];j[:,1,1]=p[:,1];j[:,2,2]=p[:,2]
    j[gate,0,1]=j[gate,0,0];j[gate,0,0]=0
    z=j.sum(1)
    need(np.allclose(j.sum(2),p,atol=1e-9,rtol=0) and np.array_equal(z[:,2],p[:,2]) and np.all(j[:,1,2]==0) and np.all(j[:,0,2]==0),'rule invariant')
    return z,j


def collect_metrics(rr):
    # All three models use identical label masks; transition scoring excludes
    # unknown pre/post labels. Hard event prediction is 9-way joint argmax.
    p=np.array([x[3] for x in rr]);j=np.array([x[4] for x in rr]);pre=np.array([x[1] for x in rr]);y=np.array([x[2] for x in rr]);m=y>=0;pair=m&(pre>=0);ch=pair&(pre!=y)
    need(m.any() and pair.any(),'empty known labels')
    pm=c.metrics(y[m],p[m]);jm=c.metrics(pre[pair]*3+y[pair],j[pair].reshape(-1,9));events={}
    for name,src,dst in [('B_to_M',0,1),('M_to_S',1,2)]:
        y0=(pre[pair]==src)&(y[pair]==dst);p0=j[pair,src,dst];hard=j[pair].reshape(-1,9).argmax(1)==3*src+dst
        tp=int((y0&hard).sum());pos=int(y0.sum());pred=int(hard.sum());events[name]=dict(positives=pos,predicted=pred,tp=tp,precision=tp/pred if pred else None,recall=tp/pos if pos else None,f1=2*tp/(pred+pos) if pred+pos else 0.,brier=float(np.mean((y0-p0)**2)))
    return dict(n_states=int(m.sum()),n_pairs=int(pair.sum()),n_qids=len({x[0] for x in rr}),post_brier=pm['brier'],macro_f1=float(f1_score(y[m],p[m].argmax(1),labels=[0,1,2],average='macro',zero_division=0)),accuracy=pm['accuracy'],changed_accuracy=float((p[ch].argmax(1)==y[ch]).mean()) if ch.any() else None,changed_n=int(ch.sum()),post_classes=pm['classes'],joint_brier=jm['brier'],events=events)


def ci(runs,a,b,ds):
    groups=collections.defaultdict(lambda:[0.,0]);base=runs[ds][SEEDS[0]][a]
    for s in SEEDS:
        x=runs[ds][s][a];y=runs[ds][s][b];need(len(x)==len(y)==len(base),'pair count')
        for t,u,v in zip(x,y,base):
            need(t[:3]==u[:3]==v[:3],'paired label identity')
            q,_,label,p,_=t
            if label<0:continue
            oh=np.eye(3)[label];g=groups[q];g[0]+=float(((p-oh)**2).sum()-((u[3]-oh)**2).sum());g[1]+=1
    d,n=np.array([groups[q] for q in sorted(groups)]).T
    ix=np.random.default_rng(42).integers(0,len(d),(2000,len(d)));v=d[ix].sum(1)/n[ix].sum(1)
    return dict(delta=float(d.sum()/n.sum()),ci95=np.quantile(v,[.025,.975]).tolist(),n_qids=len(d),replicates=2000)


def main(root):
    sources={}
    def track(p,h=None):
        digest=c.sha(p);need(h is None or h==digest,'hash mismatch '+str(p));sources[str(p.relative_to(root))]=digest;return p
    ar3=c.read(track(root/c.A3));need(ar3['status']=='FORMAL_A3_FULL_FIXED_ROLLOUT_COMPLETE','A3 not complete')
    hs=ar3['config']['sources'];cand=[k for k in hs if k.startswith(c.A2+'/') and k.endswith('/report.json')];need(len(cand)==1,'A2 report identity');ap=track(root/cand[0],hs[cand[0]]);ar=c.read(ap);need(ar['status']=='FORMAL_A2_TRAIN_COMPLETE' and ar['config']['seeds']==list(SEEDS),'A2 report')
    sh=ar['config']['source_sha256'];fp=track(root/FEATURE,sh[FEATURE]);fr=c.read(fp);need(fr['status']=='FORMAL_A1_FEATURES_COMPLETE' and fr['complete'],'feature report')
    feats=c.index([r for r in c.rows(track(fp.parent/'online_features.jsonl',fr['output_sha256']['online_features.jsonl'])) if r['split']=='val' and r['status']=='feature_ready'],lambda r:r['snapshot_id']);need(len(feats)==864,'ready validation snapshots')
    events=c.index([r for r in c.rows(track(root/c.EVENT,sh[c.EVENT])) if r['split']=='val'],lambda r:(r['qid'],r['stage']))
    print('FORMAL_A5_UNLOCK_RULE_PREFLIGHT_PASS api_calls=0',flush=True)
    runs={d:{} for d in DS};metrics={d:{} for d in DS};cov={d:collections.Counter() for d in DS};per=[];cohort=None
    for s in SEEDS:
        def get(model):
            rel=f'{model}/seed_{s}/validation_predictions.jsonl';return c.index(c.rows(track(ap.parent/rel,ar['output_sha256'][rel])),lambda r:(r['qid'],r['stage']))
        ps=get('persistence');js=get('joint_full');need(set(ps)==set(js) and len(ps)==2916,'frozen common prediction cohort')
        need(cohort is None or cohort==set(ps),'seed cohort drift');cohort=set(ps)
        need(collections.Counter(r['dataset'] for r in ps.values())==EXPECTED,'dataset action counts')
        for d in DS:runs[d][s]={m:[] for m in MODELS}
        for k,r in ps.items():
            t=js[k];e=events[k];d=r['dataset']
            for v in (t,e):need(all(v[a]==r[a] for a in ('qid','stage','dataset','split','round','agent','before_snapshot_id','after_snapshot_id')),'event/prediction alignment')
            need(r['split']=='val' and r['before_snapshot_id'] in feats,'before feature coverage')
            if s==SEEDS[0]:cov[d]['frozen_actions']+=1
            if r['after_snapshot_id'] not in feats:
                if s==SEEDS[0]:cov[d]['after_feature_unavailable']+=1
                continue
            before=feats[r['before_snapshot_id']];after=feats[r['after_snapshot_id']];need(before['qid']==r['qid'] and before['fact_order']==r['fact_order']==t['fact_order'] and before['bridge_order']==r['bridge_order']==t['bridge_order'],'frozen feature order')
            p=np.array(r['prior_BMS']);need(np.allclose(p,t['prior_BMS'],atol=3e-6,rtol=0) and np.allclose(p,r['p_BMS'],atol=3e-6,rtol=0),'common prior')
            g=gates(before,after);need(not e['same_evidence'] or not g.any(),'same evidence cannot trigger new unlock')
            z,j=rule(p,g);p0,j0=rule(p,np.zeros_like(g));j2=np.array(t['joint']);p2=np.array(t['p_BMS']);need(np.allclose(j2.sum(1),p2,atol=5e-6,rtol=0) and np.allclose(j2.sum(2),p,atol=5e-6,rtol=0),'A2 reference marginal')
            fs=c.index(e['policies']['primary_dev']['facts'],lambda x:x['id']);need(set(fs)==set(r['fact_order']),'fact label identity')
            if s==SEEDS[0]:cov[d]['eligible_actions']+=1;cov[d]['actions_with_new_verified_input']+=int(g.any());cov[d]['fact_rows']+=len(g);cov[d]['verified_unlock_gates']+=int(g.sum())
            for i,f in enumerate(r['fact_order']):
                x=fs[f];a=c.Z[x['before_state']];b=c.Z[x['after_state']];need((b>=0)==bool(x['after_state_ce_mask']),'after label mask')
                if s==SEEDS[0]:
                    cov[d]['known_BM_events']+=int(a==0 and b==1);cov[d]['verified_gate_on_known_BM']+=int(g[i] and a==0 and b==1);cov[d]['verified_gate_known_non_BM']+=int(g[i] and a>=0 and b>=0 and not(a==0 and b==1));cov[d]['verified_gate_unknown_labels']+=int(g[i] and (a<0 or b<0))
                for name,pp,jj in [('Persistence',p0,j0),('Rule-BM',z,j),('A2-Joint-forecast-reference',p2,j2)]:runs[d][s][name].append((r['qid'],a,b,pp[i],jj[i]))
                per.append(dict(seed=s,qid=r['qid'],dataset=d,stage=r['stage'],fact_id=f,before_snapshot_id=r['before_snapshot_id'],after_snapshot_id=r['after_snapshot_id'],new_verified_input_gate=bool(g[i]),before_state=x['before_state'],after_state=x['after_state'],prior=p[i].tolist(),rule_post=z[i].tolist(),rule_joint=j[i].tolist()))
        for d in DS:metrics[d][s]={m:collect_metrics(runs[d][s][m]) for m in MODELS}
        print('RULE_EVALUATED',s,flush=True)
    cfg=dict(version='a5e-formal-unlock-rule-1205-v1',source_sha256=sources,script_sha256=c.sha(Path(__file__)),helper_sha256=c.sha(Path(c.__file__)),seeds=list(SEEDS),policy='primary_dev',rule='actual feedback verification: nonempty I; after all unique+locatable+no competition known, before not all verified; move B probability to M only',scope='validation mechanism diagnostic; no action ranking; A2 reference has less information')
    out=root/'advanced_v1/A5-E/formal_unlock_rule_1205_v1'/c.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    agg={};paths=['post_brier','macro_f1','accuracy','changed_accuracy','joint_brier','events.B_to_M.precision','events.B_to_M.recall','events.B_to_M.f1','events.M_to_S.f1']
    for d in DS:
        agg[d]={}
        for m in MODELS:
            agg[d][m]={}
            for key in paths:
                v=[]
                for s in SEEDS:
                    x=metrics[d][s][m]
                    for k in key.split('.'):x=x[k]
                    v.append(x)
                a=[x for x in v if x is not None];agg[d][m][key]=dict(mean=float(np.mean(a)) if a else None,sample_std=float(np.std(a,ddof=1)) if len(a)>1 else None,n_seeds=len(a))
        agg[d]['Rule_minus_Persistence_Brier']=ci(runs,'Rule-BM','Persistence',d)
    c.atomic(out/'per_fact.json',per)
    rep=dict(status='FORMAL_A5_UNLOCK_RULE_COMPLETE',api_calls=0,config=cfg,coverage={d:dict(v) for d,v in cov.items()},metrics=metrics,aggregate=agg,output_sha256={'per_fact.json':c.sha(out/'per_fact.json')},notes=['Actual-feedback rule is not a pre-action predictor; no comparison claiming equal information with A2.','All ready post snapshots on the frozen A2 validation cohort, same masks. Unknown checks never treated as confirmation. Missing post features excluded and counted.','All B mass moved only when verified input readiness changes; S unchanged, no new support implied. No new chain distribution inferred.','Automatic silver only; no test or model fitting.'])
    c.atomic(out/'report.json',rep)
    for d in DS:print(d,'coverage',json.dumps(rep['coverage'][d]),'metrics',json.dumps(agg[d]),flush=True)
    print(rep['status'],'api_calls=0',flush=True);print('REPORT:',out/'report.json',flush=True)


def selftest():
    fs=[dict(fact_id='f1',I=[]),dict(fact_id='f2',I=['e1']),dict(fact_id='f3',I=['e1','e2'])];s=dict(qid='q',dataset='hotpotqa',split='val',fact_order=['f1','f2','f3'],bridge_order=['e1','e2'],structure={'facts':fs});u=[0]*13;yes=[1,1,1,1,0,1];unknown=[0,0,0,0,0,0]
    before=dict(s,feature_v=[u+unknown,u+unknown]);after=dict(s,feature_v=[u+yes,u+unknown]);g=gates(before,after);assert g.tolist()==[False,True,False];assert not gates(after,after).any();assert not gates(before,before).any()
    p=np.array([[.1,.7,.2],[.6,.3,.1],[.8,.1,.1]]);z,j=rule(p,g);assert np.allclose(z,[[.1,.7,.2],[0,.9,.1],[.8,.1,.1]]) and np.allclose(j.sum(2),p)
    rr=[('q',0,1,z[1],j[1]),('q',1,2,z[0],j[0]),('q2',-1,-1,z[2],j[2])];m=collect_metrics(rr);assert m['n_states']==2 and m['n_pairs']==2 and m['events']['B_to_M']['recall']==1 and m['events']['M_to_S']['recall']==0
    print('FORMAL_A5_UNLOCK_RULE_SELFTEST_PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest() if a.self_test else main(a.root.resolve())
