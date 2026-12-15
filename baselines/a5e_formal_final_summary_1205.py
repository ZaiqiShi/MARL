#!/usr/bin/env python3
"""Offline final validation statistics and real case export. No API/training/test."""
import argparse, collections, hashlib, json, statistics
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import a5e_formal_final_preflight_1205 as p

SEEDS=p.SEEDS; DS=p.DS; NBOOT=2000

def need(v,msg):
    if not v: raise ValueError(msg)

def select(root,pattern,status,match=lambda r:True):
    pp=[]
    for f in sorted(root.glob(pattern)):
        r=p.read(f)
        if r.get('status')==status and match(r):pp.append((f,r))
    need(len(pp)==1,f'Expected exactly one {status}, found {len(pp)}')
    return pp[0]

def export(f,r,name,hashes=None):
    z=f.parent/name;need(p.sha(z)==(hashes or r['output_sha256'])[name], 'hash mismatch '+str(z));return p.read(z)

def ci(v,boot,n):
    return dict(delta=float(v),ci95=[float(x) for x in np.quantile(boot,[.025,.975])] if len(boot) else None,n_qids=n,replicates=len(boot))

def forced_ci(rows):
    ix=p.index(rows,lambda x:(x['dataset'],x['budget'],x['seed'],x['policy'],x['qid']))
    out={};rng=np.random.default_rng(1205)
    for ds in DS:
        ids=sorted({x['qid'] for x in rows if x['dataset']==ds});need(len(ids)==200,'qid count')
        for B in p.BUDGETS:
            for other in ('V0-matched','V2','V3-Ind','V3-Static','M0-G-matched','LLM-Semantic-Router','Iterative-BM25-PublicTitles'):
                for m in ('EM','F1'):
                    d=np.array([[ix[ds,B,s,'V3-Joint',q][m]-ix[ds,B,s,other,q][m] for q in ids] for s in SEEDS]).mean(0)
                    boot=d[rng.integers(0,len(ids),size=(NBOOT,len(ids)))].mean(1)
                    out.setdefault(ds,{}).setdefault(str(B),{}).setdefault(other,{})[m]=ci(d.mean(),boot,len(ids))
    return out

def risk_ci(rows):
    out={};rng=np.random.default_rng(1205)
    for ds in DS:
        rr=[x for x in rows if x['dataset']==ds and all(k in x['scores'] for k in ('B1','B5','Semantic_Entropy'))]
        ids=sorted({x['qid'] for x in rr});need(ids,'no matched qids');lookup={q:i for i,q in enumerate(ids)};g=np.array([lookup[x['qid']] for x in rr]);y=np.array([x['insufficient'] for x in rr]);scores=np.array([[x['scores'][f'A1_1_minus_C_seed{s}'] for x in rr] for s in SEEDS]+[[x['scores'][m] for x in rr] for m in ('B1','B5','Semantic_Entropy')]);
        def metrics(w):
            return np.array([[roc_auc_score(y,v,sample_weight=w),average_precision_score(y,v,sample_weight=w)] for v in scores])
        a=metrics(np.ones(len(y)));d=a[:3].mean(0)-a[3:];boot=[]
        for j in range(NBOOT):
            w=np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))[g]
            if w[y==0].sum()==0 or w[y==1].sum()==0:continue
            a=metrics(w);boot.append(a[:3].mean(0)-a[3:])
        boot=np.array(boot);out[ds]={m:{k:ci(d[i,j],boot[:,i,j] if len(boot) else [],len(ids)) for j,k in enumerate(('AUROC','AUPRC'))} for i,m in enumerate(('B1','B5','Semantic_Entropy'))}
    return out

def cases_and_stop(paths,forced,records):
    ix=p.index(forced,lambda x:(x['dataset'],x['budget'],x['seed'],x['policy'],x['qid']));stats=collections.defaultdict(collections.Counter);cases={};eligible=collections.defaultdict(list)
    for x in paths:
        if x['policy']!='V3-Joint':continue
        key=(x['dataset'],str(x['budget']),str(x['seed']));c=stats[key];c['n']+=1
        f=ix[x['dataset'],x['budget'],x['seed'],x['policy'],x['qid']]
        sr=records.get(x.get('sufficiency_task_id'),{}).get('response',{}); y=sr.get('parsed',{}).get('sufficient') if sr.get('status')=='ok' else None
        c['forced_valid']+=int(f['state']=='valid');c['known_sufficiency']+=int(y is not None);c['sufficient_and_forced_EM']+=int(y is True and f['EM']==1);c['sufficient_and_forced_EM_known_denominator']+=int(y is not None and f['state']=='valid')
        if x['stop_reason']=='sufficient':
            c['confidence_stop']+=1;c['confidence_stop_known']+=int(y is not None);c['false_sufficient']+=int(y is False)
        if x['budget']==48000 and x['seed']==42 and f['state']=='valid' and y is not None:
            typ='success' if y is True and f['EM']==1 else 'failure' if y is False and f['EM']==0 else None
            if typ:eligible[x['dataset'],typ].append((x,f))
    for ds in DS:
        cases[ds]={}
        for typ in ('success','failure'):
            rr=sorted(eligible[ds,typ],key=lambda z:z[0]['qid']);entry={'eligible':len(rr),'case':None}
            if rr:
                x,f=rr[0];s=records[x['sufficiency_task_id']];a=records[x['forced_task_id']];entry['case']=dict(path=x,score=f,question=s['task']['payload']['question'],visible_evidence=s['task']['payload']['visible_evidence'],sufficiency=s['response']['parsed'],forced_answer=a['response']['parsed'])
            cases[ds][typ]=entry
    out={}
    for (ds,B,s),c in stats.items():
        need(c['n']==200,'V3 cohort');out.setdefault(ds,{}).setdefault(B,{})[s]={**c,'sufficient_and_correct_rate_fixed':c['sufficient_and_forced_EM']/200,'false_sufficient_rate_known_stops':c['false_sufficient']/c['confidence_stop_known'] if c['confidence_stop_known'] else None}
    return cases,out

def main(root):
    f,r=select(root,'advanced_v1/A5-E/formal_final_collect_1205_v1/*/report.json','FORMAL_A5_FINAL_COLLECT_COMPLETE',lambda r:r.get('complete_protocol') is True and r.get('remaining_all')==0)
    pre,pr=select(root,'advanced_v1/A5-E/formal_final_preflight_1205_v1/*/report.json','FORMAL_A5_FINAL_PREFLIGHT_COMPLETE',lambda r:True)
    need(p.sha(pre)==r['config']['preflight_sha256'],'preflight identity');paths=export(pre,pr,'budget_path_task_map.json');force=export(f,r,'forced_path_results.json',r['results']['output_sha256']);risk=export(f,r,'sufficiency_snapshot_results.json',r['results']['output_sha256']);need(len(paths)==len(force)==84000,'path count');records={z.stem:p.read(z) for z in sorted((f.parent/'records').glob('*.json'))};need(len(records)==1983,'record count')
    planned=export(pre,pr,'forced_answer_plan.json')+export(pre,pr,'sufficiency_plan.json');need(len(planned)==1983 and all(records[t['task_id']]['task']==t for t in planned),'record plan mismatch')
    print('FORMAL_A5_FINAL_SUMMARY_PREFLIGHT_PASS api_calls=0',flush=True)
    fc=forced_ci(force);print('FORCED_BOOTSTRAP_COMPLETE',flush=True);rc=risk_ci(risk);print('RISK_BOOTSTRAP_COMPLETE',flush=True);cases,stop=cases_and_stop(paths,force,records)
    cfg=dict(final_report=str(f.relative_to(root)),final_sha256=p.sha(f),preflight_sha256=p.sha(pre),script_sha256=p.sha(Path(__file__)),bootstrap=NBOOT)
    out=root/'advanced_v1/A5-E/formal_final_summary_1205_v1'/p.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    p.atomic(out/'real_cases.json',cases)
    rep=dict(status='FORMAL_A5_FINAL_SUMMARY_COMPLETE',api_calls=0,config=cfg,forced_paired_ci=fc,independent_risk_paired_ci=rc,V3_stop_and_sufficient_correct=stop,case_counts={ds:{k:v['eligible'] for k,v in dd.items()} for ds,dd in cases.items()},output_sha256={'real_cases.json':p.sha(out/'real_cases.json')},notes=['Validation only; 200 fixed qids per dataset, trained on 250 per dataset. No independent test or human gold.','Paired differences V3 minus comparison; risk metric differences mean of three seed metrics minus comparator. Qid-cluster bootstrap; same qids across seeds; no API uncertainty estimate.','Forced results posthoc on fixed historical trajectories; not live certified hard budget.','Case selection deterministic first lexical qid per dataset/criterion at 48k seed42; descriptive, not random prevalence estimate. Success=silver sufficient and forced EM1, failure=silver insufficient and forced EM0; valid forced paths only.','No full original mentor scope claim: training size, learning curve, human review, independent test, oracle coverage and live hard budget remain unmet.'])
    p.atomic(out/'report.json',rep)
    for ds in DS:
        print(ds,'FORCED_48K_CI',json.dumps(fc[ds]['48000']),flush=True);print(ds,'INDEPENDENT_RISK_CI',json.dumps(rc[ds]),flush=True);print(ds,'STOP_48K',json.dumps(stop[ds]['48000']),flush=True);print(ds,'CASE_COUNTS',rep['case_counts'][ds],flush=True)
    print(rep['status'],'api_calls=0',flush=True);print('REPORT:',out/'report.json',flush=True);print('CASES:',out/'real_cases.json',flush=True)

def selftest():
    assert ci(1,[0,1,2],2)['n_qids']==2
    global NBOOT;NBOOT=10
    rows=[]
    for ds in DS:
        for q in range(4):
            for i in range(2):
                y=q%2;mm={k:float(y) for k in ('B1','B5','Semantic_Entropy')};mm.update({f'A1_1_minus_C_seed{s}':float(y) for s in SEEDS});rows.append(dict(dataset=ds,qid=str(q),insufficient=y,scores=mm))
    r=risk_ci(rows);assert r['hotpotqa']['B5']['AUROC']['delta']==0
    print('FORMAL_A5_FINAL_SUMMARY_SELFTEST_PASS')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--self-test',action='store_true');v=a.parse_args();selftest() if v.self_test else main(v.root.resolve())
