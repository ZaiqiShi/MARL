#!/usr/bin/env python3
"""Offline mentor-metric completion and fallback verification. Never calls API,
changes source files, trains models, chooses policies, or accesses test data.
EQR uses newly retrieved gold support units / selected queries, with completed
response denominator separately. Gold only read for frozen path evaluation.
"""
import argparse,collections,math,json,statistics
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
import torch
import a5e_formal_calibration_1205 as c
import a5e_formal_final_preflight_1205 as p
import a3c_formal_full_rollout_1205 as full
import a3c_gold_replay_1205 as gr
import a3c_formal_cached_rollout_1205 as roll
DS=c.DS;SEEDS=c.SEEDS;need=c.need
V1='advanced_v1/A3-C/formal_v1_1205_v1/d64e7ee9313ee26c/report.json'
ORACLE='advanced_v1/A4-O/formal_cached_oracle_1205_v1/905684f4a9c47c0a/report.json'
SUMMARY='advanced_v1/A5-E/formal_final_summary_1205_v1/b88076acd10019f4/report.json'

def binary(records):
    if not records:return dict(n=0,brier=None,bce=None,precision=None,recall=None,f1=None,auroc=None,auprc=None,positive_rate=None)
    y,s=np.asarray(records,dtype=float).T;need(np.isin(y,[0,1]).all() and np.isfinite(s).all() and ((s>=-1e-6)&(s<=1+1e-6)).all(),'invalid binary probabilities');s=np.clip(s,0,1);pred=s>=.5;pos=int(y.sum());pp=int(pred.sum());tp=int((pred&(y==1)).sum());v=np.clip(s,1e-6,1-1e-6);both=0<pos<len(y)
    return dict(n=len(y),positives=pos,predicted=pp,positive_rate=float(y.mean()),brier=float(np.mean((s-y)**2)),bce=float(np.mean(-y*np.log(v)-(1-y)*np.log(1-v))),precision=tp/pp if pp else None,recall=tp/pos if pos else None,f1=2*tp/(pp+pos) if pp+pos else None,auroc=float(roc_auc_score(y,s)) if both else None,auprc=float(average_precision_score(y,s)) if both else None)

def aggregate(rr):
    if not rr:return {}
    out={}
    for k in sorted(set().union(*(x.keys() for x in rr))):
        v=[x.get(k) for x in rr];vals=[x for x in v if isinstance(x,(int,float)) and not isinstance(x,bool)];
        if vals:out[k]=dict(mean=float(np.mean(vals)),sample_std=float(np.std(vals,ddof=1)) if len(vals)>1 else None,n_seeds=len(vals),seeds=v)
    return out

def a2_detail(pred,events):
    out=collections.defaultdict(list);counts=collections.Counter();unique=collections.defaultdict(set)
    def put(key,y,v,q,e,i):out[key].append((y,v));unique[key].add((q,e['before_snapshot_id'],e['after_snapshot_id'],i))
    for r in pred:
        e=events[r['qid'],r['stage']];need(all(r[k]==e[k] for k in ('qid','split','dataset','stage','before_snapshot_id','after_snapshot_id','agent','round')),'A2 event identity');pol=e['policies']['primary_dev'];bb=c.index(pol['bindings'],lambda x:x['id']);ff=c.index(pol['facts'],lambda x:x['id']);q=r['qid'];need(set(r['bridge_order'])==set(bb) and set(r['fact_order'])==set(ff),'event order')
        for i,k in enumerate(r['bridge_order']):
            x=bb[k];changed=x['event']=='binding_value_changed_candidate';counts['slot_value_change_candidate']+=int(changed)
            if changed:unique['slot_value_change_candidate'].add((q,e['before_snapshot_id'],e['after_snapshot_id'],k))
            if x['binding_event_bce_mask']:
                s=x['before'];h=x['parent_after_ready'];y=x['after'];v=r['tau'][i][s][h];put('binding_gain' if s==0 else 'binding_retention',y,v,q,e,k)
        for i,k in enumerate(r['fact_order']):
            x=ff[k];flag=bool(x['rebind_candidate']);counts['fact_rows']+=1;counts['fact_rebind_candidate']+=int(flag)
            if flag:unique['fact_rebind_candidate'].add((q,e['before_snapshot_id'],e['after_snapshot_id'],k))
            if x['support_event_bce_mask']:
                s=x['before_support'];y=x['after_support'];v=r['g' if s==0 else 'keep'][i];put('support_gain' if s==0 else 'support_retention',y,v,q,e,k)
                if s==1:put('conditional_retention_rebind' if flag else 'conditional_retention_no_rebind',y,v,q,e,k)
            if x['before_support']==1 and x['after_support'] in (0,1):
                # unconditional forecast of whether this fact remains supported
                put('marginal_retention_rebind' if flag else 'marginal_retention_no_rebind',x['after_support'],r['p_BMS'][i][2],q,e,k)
    keys=('binding_gain','binding_retention','support_gain','support_retention','conditional_retention_rebind','conditional_retention_no_rebind','marginal_retention_rebind','marginal_retention_no_rebind')
    return dict(counts=dict(counts),distinct_pairs={k:len(v) for k,v in unique.items()},distinct_qids={k:len({x[0] for x in v}) for k,v in unique.items()},metrics={k:binary(out[k]) for k in keys})

def path_support(raw,gold,trace,success):
    need(type(success)==int and 0<=success<=len(trace)<=2 and len(set(trace))==len(trace) and set(trace)<=set('BCD'),'invalid path')
    gu,ids,docs=gold;prior,_=gr.covered(raw['initial_units'],gu,ids,docs);start=len(prior);owner=raw;gains=[]
    for i,a in enumerate(trace[:success]):
        br=next(x for x in owner['branches' if i==0 else 'paths'] if x['agent_id']==a);need((br.get('feedback') or {}).get('status') in roll.GOOD,'successful reply mismatch');post,_=gr.covered(br['evidence_after'],gu,ids,docs);need(prior<=post,'noncumulative gold evidence');gains.append(len(post-prior));prior=post;owner=br
    return dict(new_gold_per_completed_query=gains,Recall=len(prior)/len(gu),R0=start/len(gu),n_effective=sum(x>0 for x in gains),n_selected=len(trace),n_completed=success)

def path_metrics(rs):
    n=len(rs);sel=sum(x['n_selected'] for x in rs);com=sum(x['n_completed'] for x in rs);eff=sum(x['n_effective'] for x in rs);out=dict(n_qids=n,selected_queries=sel,completed_queries=com,effective_queries=eff,mean_selected_queries=sel/n,mean_completed_queries=com/n,EQR_selected=eff/sel if sel else None,EQR_completed=eff/com if com else None,answer_complete_rate=float(np.mean([x['completed'] for x in rs])),answer_nonabstain_rate=float(np.mean([x['nonabstain'] for x in rs])),explicit_abstention_rate=float(np.mean([x['completed']==1 and x['nonabstain']==0 for x in rs])),uncompleted_answer_rate=float(np.mean([x['completed']!=1 for x in rs])))
    for k in ('Recall','EM','F1','tokens'):
        if all(k in x for x in rs):out[k]=float(np.mean([x[k] for x in rs]))
    return out

def stratum(g,a):
    return {'all':'all','hop':str(g['hop_count']) if 'hop_count' in g else 'unknown','initial_missing_docs':str(a['missing_support_docs']),'type':str(g.get('question_type','not_applicable'))}

def stratify(rs,strata):
    out=collections.defaultdict(list)
    for x in rs:
        for k,v in strata[x['qid']].items():out[k+'/'+v].append(x)
    return {k:path_metrics(v) for k,v in sorted(out.items())}

def main(root):
    sources={}
    def track(path,h=None):
        path=Path(path);actual=c.sha(path);need(h is None or actual==h,'source hash mismatch '+str(path));rel=str(path.relative_to(root));need(sources.setdefault(rel,actual)==actual,'source changed '+rel);return path
    def report(rel,status,h=None):
        path=track(root/rel,h);r=c.read(path);need(r['status']==status,'report not complete '+rel);return path,r
    def exp(path,r,name,lines=False):
        path=track(path.parent/name,r['output_sha256'][name]);return c.rows(path) if lines else c.read(path)
    fp,fr=report(c.A3,'FORMAL_A3_FULL_FIXED_ROLLOUT_COMPLETE');h=fr['config']['sources'];a2=[k for k in h if k.startswith(c.A2+'/') and k.endswith('/report.json')];need(len(a2)==1,'A2 report identity');ap,ar=report(a2[0],'FORMAL_A2_TRAIN_COMPLETE',h[a2[0]])
    a1path=track(root/c.A1/'fit_report.json',ar['config']['source_sha256'][c.A1+'/fit_report.json']);a1=c.read(a1path);need(a1['status']=='FORMAL_A1_TRAIN_COMPLETE','A1 report');labels=c.index(c.rows(track(root/c.LAB,ar['config']['source_sha256'][c.LAB])),lambda x:x['snapshot_id']);events=c.index([e for e in c.rows(track(root/c.EVENT,ar['config']['source_sha256'][c.EVENT])) if e['split']=='val'],lambda e:(e['qid'],e['stage']))
    print('FORMAL_A5_TECHNICAL_AUDIT_PREFLIGHT_PASS api_calls=0',flush=True)
    # Copy complete measured metrics and independently reconstruct missing BCE/PR.
    a1extra={};a2extra={};posts={};preds={};no_share={}
    for seed in SEEDS:
        sub=a1path.parent/'joint19'/f'seed_{seed}';m=c.read(track(sub/'done.json'));rr=c.rows(track(sub/'validation_predictions.jsonl',m['validation_predictions.jsonl']));posts[seed]=c.index(rr,lambda x:x['snapshot_id']);need(len(rr)==864,'A1 snapshot coverage');a1extra[str(seed)]={}
        for ds in DS:
            rec=c.a1_records([x for x in rr if x['dataset']==ds],labels);a1extra[str(seed)][ds]={k:binary([(x[2],x[3][1]) for x in rec[k]]) for k in ('binding_conditional','binding_marginal','fact_support_conditional','fact_support_marginal','C','C_ind')}
        rel=f'joint_full/seed_{seed}/validation_predictions.jsonl';pp=exp(ap,ar,rel,True);preds[seed]=c.index(pp,lambda x:(x['qid'],x['stage']));need(len(pp)==2916,'A2 validation coverage')
        q=exp(ap,ar,f'joint_no_share/seed_{seed}/validation_predictions.jsonl',True);qq=c.index(q,lambda x:(x['qid'],x['stage']));need(qq.keys()==preds[seed].keys(),'A2 no-share action mask mismatch')
        for k,x in qq.items():
            y=preds[seed][k];need(all(x[t]==y[t] for t in ('prior_BMS','fact_order','bridge_order','before_snapshot_id','after_snapshot_id','agent')),'A2 no-share prior mismatch');need(abs(x['C']-x['C_ind'])<1e-7 and 'post_q' not in x,'A2 no-share chain export')
        no_share[str(seed)]=dict(actions=len(q),identical_A1_priors=True,independent_chain=True)
        a2extra[str(seed)]={ds:a2_detail([x for x in pp if x['dataset']==ds],events) for ds in DS}
    print('A1_A2_METRIC_EXPORT_COMPLETE',flush=True)
    vp,vr=report(p.VR,'FORMAL_VAL_COLLECT_COMPLETE',h[p.VR]);raw={}
    for i in vr['checkpoint_index']:
        z=c.read(track(vp.parent/i['checkpoint'],i['sha256']));r=z['row'];need(r['split']=='val' and r['qid']==i['qid']==z['qid'],'raw checkpoint');need(r['qid'] not in raw,'duplicate checkpoint');raw[r['qid']]=r
    need(collections.Counter(x['dataset'] for x in raw.values())=={d:200 for d in DS},'val cohort')
    ip,ir=report(full.INPUT,'FORMAL_A3_PUBLIC_INPUTS_COMPLETE',h[full.INPUT]);groups=c.index(exp(ip,ir,'decision_groups.json'),lambda z:(z['qid'],z['stage']));orig=c.index(exp(ip,ir,'original_features.jsonl',True),lambda z:z['snapshot_id']);scores=exp(fp,fr,'scores.json')
    # Independent re-evaluation of the old Flat/Matrix fallback from frozen
    # original weights/features. No new route decisions are written.
    def source_track(path,expected=None):
        rel=str(path.relative_to(root));need(rel in h,'fallback source not frozen '+rel);need(expected is None or expected==h[rel],'fallback hash provenance');return track(path,h[rel])
    mod,nets=full.old_models(root,source_track,raw);fallback=collections.Counter();fail=[]
    for seed in SEEDS:
        for (qid,stage),g in groups.items():
            d=scores[str(seed)][qid][stage];modes=[m for m,r in d['routes'].items() if r=='C-Flat/M2-Matrix-original']
            if not modes:continue
            owner,_=roll.get_group(raw[qid],stage);need(owner is not None,'fallback state unavailable');obs=raw[qid]['initial_observation'] if stage=='t0' else owner['feedback']['observation_after'];ref=full.original_scores(orig[g['snapshot_id']],obs,g['query'],mod,nets[seed],'flat');fallback['state_seed_checks']+=1
            for m in modes:
                actual=d['scores'][m];ok=(ref is None and actual is None) or (ref is not None and actual is not None and set(ref)==set(actual) and all(abs(ref[k]-actual[k])<4e-6 for k in ref));fallback['policy_state_checks']+=1;fallback['unavailable_reference']+=int(ref is None)
                if not ok:fail.append(dict(qid=qid,stage=stage,seed=seed,policy=m,expected=ref,actual=actual))
    print('FALLBACK_REPLAY',dict(fallback),'mismatches',len(fail),flush=True)
    # Verify persisted paths before opening gold. They are never reranked.
    fixedp,fixedr=report(V1,'FORMAL_A3_V1_FIXED_ROLLOUT_COMPLETE');fixed=exp(fixedp,fixedr,'per_qid.json');bp,br=report(p.BR,'FORMAL_A3_CACHED_BUDGET_REPLAY_COMPLETE');budget={str(B):exp(bp,br,f'per_qid_{B}.json') for B in p.BUDGETS}
    mp,mr=report(p.M0,'FORMAL_A5_M0_COMPLETE');mo=exp(mp,mr,'per_qid.json');lp,lr=report(p.LLM,'FORMAL_A5_SEMANTIC_ROUTER_COMPLETE');lo=exp(lp,lr,'per_qid.json');rp,rr=report(p.BM25,'FORMAL_A5_ITERATIVE_RETRIEVAL_COMPLETE');bm=exp(rp,rr,'per_qid.json')
    source=track(root/roll.FORMAL/'report.json',vr['config']['formal_report_sha256']);fz=c.read(source);gold={};strata={}
    for ds in DS:
        gg=[c.index(c.rows(track(source.parent/rel,fz['output_sha256'][rel])),lambda x:x['qid']) for rel in (f'data_processed/{ds}/val/gold_offline_only.jsonl',f'environments/{ds}/val/audit_offline_only.jsonl',f'data_processed/{ds}/val/corpus_env_only.jsonl')];ids={q for q,x in raw.items() if x['dataset']==ds};need(all(set(x)==ids for x in gg),'gold cohort')
        for q in ids:g,a,co=(x[q] for x in gg);gold[q]=gr.gold_units(g,a,co);strata[q]=stratum(g,a)
    cache={};collab={}
    for kind,ks in [('fixed',('1','2')),('budget',tuple(str(x) for x in p.BUDGETS))]:
        collab[kind]={}
        for k in ks:
            collab[kind][k]={}
            for ds in DS:
                rs_by={};ids={q for q,x in raw.items() if x['dataset']==ds}
                for seed in SEEDS:
                    base=dict(fixed[ds][k][str(seed)] if kind=='fixed' else budget[k][ds][str(seed)])
                    for m in ('M0-G-original-frozen','M0-G-matched'):base[m]=mo[kind][k][ds][str(seed)][m]
                    base['LLM-Semantic-Router']=lo[kind][k][ds];base['Iterative-BM25-PublicTitles']=bm[kind][k][ds]
                    rs_by[str(seed)]={}
                    for m,rs in base.items():
                        need(len(rs)==200 and {x['qid'] for x in rs}==ids,'path fixed denominator');zz=[]
                        for x in rs:
                            q=x['qid'];key=(q,tuple(x['trace']),int(x['successful_rounds']))
                            if key not in cache:cache[key]=path_support(raw[q],gold[q],key[1],key[2])
                            z=cache[key];need(abs(z['Recall']-x['Recall'])<1e-7 and abs(z['R0']-x['R0'])<1e-7,'recomputed gold recall mismatch');zz.append(dict(x,**z))
                        rs_by[str(seed)][m]=stratify(zz,strata)
                methods=rs_by['42'];collab[kind][k][ds]=dict(per_seed=rs_by,aggregate={m:{s:aggregate([rs_by[str(j)][m][s] for j in SEEDS]) for s in ss} for m,ss in methods.items()})
            print('COLLAB_METRICS',kind,k,flush=True)
    # Oracle strata: retain eligible and fixed denominator, never change the
    # original reward. Zero observed gain is not proof of no long-term value.
    op,orep=report(ORACLE,'FORMAL_A4_CACHED_ORACLE_COMPLETE');od=exp(op,orep,'per_qid.json');pre=c.read(track(source.parent/'oracle_qids.json',fz['output_sha256']['oracle_qids.json']));ora={}
    for name,ps in od.items():
        ids=set(pre['val']) if name=='musique_predeclared_val50' else {q for q,x in raw.items() if x['dataset']==name.split('_')[0]};ora[name]={}
        for pol,rs in ps.items():
            ix=c.index(rs,lambda x:x['qid']);need(set(ix)<=ids,'oracle cohort');by=collections.defaultdict(list);den=collections.Counter()
            for q in ids:
                for k,v in strata[q].items():
                    z=k+'/'+v;den[z]+=1
                    if q in ix:by[z].append(float(ix[q]['gap']))
            out={}
            for k,n in sorted(den.items()):
                d=np.array(by[k]);ci=np.quantile(d[np.random.default_rng(42).integers(0,len(d),(2000,len(d)))].mean(1),[.025,.975]).tolist() if len(d) else None;out[k]=dict(fixed_qids=n,eligible_qids=len(d),mean_gap=float(d.mean()) if len(d) else None,positive_qids=int((d>0).sum()),ci95=ci)
            ora[name][pol]=out
    # Case export: actual saved A1 probabilities and actual fixed-round
    # candidate V scores. At 48k eta=0 they give the same ranking for joint
    # routes. They are NOT claimed to be additional online terminal checks.
    cp,cr=report(SUMMARY,'FORMAL_A5_FINAL_SUMMARY_COMPLETE');cases=exp(cp,cr,'real_cases.json');caseout={}
    for ds,dd in cases.items():
        caseout[ds]={}
        for typ,entry in dd.items():
            if entry['case'] is None:caseout[ds][typ]=None;continue
            x=entry['case'];path=x['path'];q=path['qid'];seed=path['seed'];need(seed==42 and path['budget']==48000,'case setting');stage='t0';steps=[];terminal_sid=None
            for a in path['trace'][:path['successful_rounds']]:
                g=groups.get((q,stage));sid=g['snapshot_id'] if g else None;post=posts[seed].get(sid);sc=scores[str(seed)][q].get(stage,{});rr={}
                for cand in (g or {}).get('legal_agents',[]):
                    z=preds[seed].get((q,roll.child(stage,cand)));rr[cand]=None if z is None else {k:z[k] for k in ('fact_order','p_BMS','F','C','C_ind','joint')}
                after=events.get((q,roll.child(stage,a)));terminal_sid=after['after_snapshot_id'] if after else None
                steps.append(dict(stage=stage,chosen=a,snapshot_id=sid,prior=None if post is None else {k:post[k] for k in ('fact_order','bridge_order','p_BMS','binding_prob','F','C','C_ind')},fixed_candidate_V=sc.get('scores',{}).get('V3-Joint'),route=sc.get('routes',{}).get('V3-Joint'),A2_predictions=rr,observed_event=after,after_snapshot_id=terminal_sid));stage=roll.child(stage,a)
            if not steps:terminal_sid=(groups.get((q,'t0')) or {}).get('snapshot_id')
            t=posts[seed].get(terminal_sid);caseout[ds][typ]=dict(case=x,steps=steps,terminal_snapshot_id=terminal_sid,terminal_cached_A1=None if t is None else {k:t[k] for k in ('fact_order','bridge_order','p_BMS','binding_prob','F','C','C_ind')},note='Terminal probabilities are existing offline validation cache, if available; not an extra online update. Candidate scores from fixed-round source, no fabricated budget gain.')
    cfg=dict(version='formal-technical-audit-1205-v1',sources=sources,script_sha256=c.sha(Path(__file__)),seeds=list(SEEDS),scope='fixed train250/val200; offline only')
    out=root/'advanced_v1/A5-E/formal_technical_audit_1205_v1'/c.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True);need(all(c.sha(root/k)==v for k,v in sources.items()),'source changed during audit')
    exports={'A1_full_measured_metrics.json':dict(runs=a1['runs'],aggregate=a1['aggregate'],extra=a1extra),'A2_full_measured_metrics.json':dict(runs=ar['runs'],aggregate=ar['aggregate_by_dataset'],extra_aggregate=ar['extra_aggregate_by_dataset'],event_strata=a2extra,A2_only_noshare=no_share),'collaboration_stratified_metrics.json':collab,'oracle_stratified_metrics.json':ora,'case_probabilities.json':caseout,'fallback_audit.json':dict(counts=dict(fallback),mismatches=fail)}
    for name,obj in exports.items():p.atomic(out/name,obj)
    status='FORMAL_A5_TECHNICAL_AUDIT_COMPLETE' if not fail else 'FORMAL_A5_TECHNICAL_AUDIT_FALLBACK_MISMATCH';rep=dict(status=status,api_calls=0,config=cfg,fallback=dict(counts=dict(fallback),mismatch_count=len(fail)),unique_evaluated_paths=len(cache),parameter_counts_A1={r['model']:r['parameters'] for r in a1['runs']},parameter_counts_A2={r['model']:r['parameters'] for r in ar['runs']},output_sha256={n:c.sha(out/n) for n in exports},limitations=['No human gold; binding value changes are candidates, not confirmed entity corrections.','EQR operationalization: query with >=1 new gold support unit; HotpotQA sentence, MuSiQue document. Denominator selected vs successful queries separate.','No live hard budget certification or new terminal refresh.','A2 no-share is a controlled A2-only coupling intervention under identical A1 priors; not end-to-end no-share.','No mutation or selection based on gold.'])
    p.atomic(out/'report.json',rep);print(status,'api_calls=0',flush=True);print('REPORT:',out/'report.json',flush=True)
    for ds in DS:
        v=collab['fixed']['2'][ds]['aggregate']['V3-Joint']['all/all'];print('V3_R2',ds,json.dumps({k:v[k] for k in ('EQR_selected','EQR_completed','mean_completed_queries','explicit_abstention_rate','uncompleted_answer_rate')}),flush=True)
        print('REBIND',ds,json.dumps(a2extra['42'][ds]),flush=True)
    need(not fail,'fallback mismatch; inspect fallback_audit.json before changing source')

def selftest():
    assert binary([])['n']==0 and binary([(1,.8),(0,.2)])['precision']==1
    assert abs(binary([(1,.8),(0,.2)])['brier']-.04)<1e-8
    rs=[dict(n_selected=2,n_completed=1,n_effective=1,completed=1,nonabstain=0,Recall=.5,EM=0,F1=0),dict(n_selected=0,n_completed=0,n_effective=0,completed=0,nonabstain=0,Recall=0,EM=0,F1=0)]
    m=path_metrics(rs);assert m['EQR_selected']==.5 and m['EQR_completed']==1 and m['explicit_abstention_rate']==.5 and m['uncompleted_answer_rate']==.5
    assert path_metrics(rs[1:])['EQR_selected'] is None
    # test real gold sentence coverage with a synthetic frozen branch
    doc={'doc_id':'d','title':'T','text':'A. B.','sentences':['A.','B.']};unit=lambda t:dict(doc_id='d',title='T',text=t,unit_id='u'+gr.digest(dict(doc_id='d',title='T',text=t))[:24]);raw=dict(initial_units=[unit('A.')],branches=[dict(agent_id='B',feedback={'status':'ok'},evidence_after=[unit('A.'),unit('B.')])]);gold=({('d',0):'A.',('d',1):'B.'},{'d'},{'d':doc});z=path_support(raw,gold,['B','C'],1);assert z['new_gold_per_completed_query']==[1] and z['n_selected']==2 and z['Recall']==1
    print('FORMAL_A5_TECHNICAL_AUDIT_SELFTEST_PASS')
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--self-test',action='store_true');v=a.parse_args();torch.set_num_threads(1);selftest() if v.self_test else main(v.root.resolve())
