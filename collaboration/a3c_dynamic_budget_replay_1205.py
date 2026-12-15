#!/usr/bin/env python3
"""Validation-only dynamic budget replay. No API, no model refit, no test.
Uses cached provider prompt-token counts only at the current call boundary;
not a certification of live provider-side hard budgeting. Invalid/missing calls
are preserved. Abstention-capable answers only (forced answers not acquired).
"""
import argparse, collections, json, math, statistics
from pathlib import Path
import numpy as np
import torch
import a3c_fixed_rollout_1205 as fx
import a3c_budget_ledger_1205 as bl

core,gr=fx.core,fx.gr
need=bl.need
STOP='advanced_v1/A3-C/budget_stop_cache_1205_v1/73de849cff56c7b2/report.json'
INPUT='advanced_v1/A0-D/inputs_v1'
MODELS=('V0-original-frozen','Matrix17-F-adapted','MatrixAug-F','V2-A2T-F','V3-Ind','V3-Joint','Random')
ETAS=(0.,.1,.25,.5,1.)
TAUS=(.8,.9,.95)
BUDGETS=(8000,16000,24000,32000,48000)

class BudgetBlocked(Exception):pass
class MissingRecord(Exception):pass

def bound(rec,cap):
    # At the execution boundary only: prompt tokens of the exact cached request,
    # not its completion tokens or status. No candidate selection uses this.
    p=((rec or {}).get('usage') or {}).get('prompt_tokens')
    if type(p) is not int or p<0:raise MissingRecord('prompt_tokens_unavailable')
    return p+cap

class Ledger:
    def __init__(self,budget):self.budget=budget;self.spent=0;self.calls=[]
    def call(self,rec,cap,kind,reserve=0):
        if rec is None:raise MissingRecord(kind+':missing_record')
        upper=bound(rec,cap)
        if self.spent+upper+reserve>self.budget:raise BudgetBlocked(kind)
        t=bl.usage(rec)
        if t is None:raise MissingRecord(kind+':missing_usage')
        need(t<=upper,'provider usage exceeds declared cached prompt+max_tokens: '+kind)
        self.spent+=t;self.calls.append(dict(kind=kind,tokens=t,upper=upper,reserve=reserve,spent=self.spent,status=rec.get('status')))
        need(self.spent<=self.budget,'budget violation')
        return rec

# Fit only on the immutable training action/feedback files. The current public
# query and catalog length are predictors, not the remote private document body.
def predictors(a):
    docs=a['candidate']['documents']
    return [1.,len(a['query'].encode('utf8'))/100.,len(docs),sum(len(x['title'].encode('utf8')) for x in docs)/100.]

def fit_estimator(root,load,d,feature_rep):
    inp=load(INPUT+'/report.json');need(inp['status']=='PASS','training input report')
    aa=load(INPUT+'/train/actions.jsonl',inp['output_sha256']['train/actions.jsonl'],True)
    ff=load(INPUT+'/train/offline_feedback.jsonl',inp['output_sha256']['train/offline_feedback.jsonl'],True)
    ix=bl.idx(ff,lambda z:(z['qid'],z['stage']));need(len(aa)==len(ix),'train action/feedback mismatch')
    dm=load('data_processed_v2/manifest.json');allowed={ds:set(dm['datasets'][ds]['splits']['train']['qids']) for ds in fx.DS}
    need(not set().union(*allowed.values())&set(d['cohort']),'train/val overlap')
    groups=collections.defaultdict(list)
    for a in aa:
        need(a['split']=='train' and a['qid'] in allowed[a['dataset']],'nontrain input')
        f=ix[a['qid'],a['stage']];need(f['split']=='train' and f['dataset']==a['dataset'],'feedback identity')
        t=bl.usage(f)
        if t is not None:groups[a['dataset'],a['round']].append((predictors(a),t))
    # Actual training feature acquisition, including historical local draws.
    fp=Path(bl.OLD_FEATURES).parent;train_feat=load(str(fp/'online_features.jsonl'),feature_rep['output_sha256']['online_features.jsonl'],True)
    local=collections.defaultdict(list);checks=collections.defaultdict(list)
    for r in train_feat:
        if r['split']!='train' or r['status']!='feature_ready':continue
        ds=r['dataset'];need(r['qid'] in allowed[ds],'feature train leakage')
        sid=r['snapshot_id'];sh=load(str(fp/'snapshots'/(sid+'.json')));cc=sh['calls'];loc=[c for k,c in cc.items() if k.startswith('local_')]
        if not loc:
            old=d['legacy'].get(sid)
            if old:loc=[c for k,c in old['calls'].items() if k.startswith('local_') and k.endswith('_0')]
        for c in loc:
            t=bl.usage(c)
            if t is not None:local[ds].append(t)
        t=bl.usage(cc.get('checks'))
        if t is not None:checks[ds].append(t)
    out={}
    for ds in fx.DS:
        need(local[ds] and checks[ds],'training update costs unavailable '+ds)
        for rd in (1,2):
            z=groups[ds,rd];need(len(z)>=10,'insufficient train costs')
            x=np.asarray([a for a,b in z]);y=np.asarray([b for a,b in z]);pen=np.diag([0.,1.,1.,1.]);w=np.linalg.solve(x.T@x+pen,x.T@y)
            out[ds,str(rd)]=dict(weights=w.tolist(),n=len(z),local_mean=statistics.mean(local[ds]),local_n=len(local[ds]),checks_mean=statistics.mean(checks[ds]),checks_n=len(checks[ds]))
    return out

def estimate(est,ds,rd,action,nn,policy,fallback):
    z=est[ds,str(rd)];v=max(1.,float(np.dot(z['weights'],predictors(action))))
    if policy!='Random':v+=nn*z['local_mean']+(0 if fallback or policy=='V0-original-frozen' else z['checks_mean'])
    return v

def decision(score,costs,eta,budget):
    return {a:float(v)-eta*costs[a]/budget for a,v in score.items()}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:self_test();return
    root=a.root.resolve();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    d=fx.load(root);hashes=d['hashes']
    def load(rel,expected=None,lines=False):
        p=root/rel;h=bl.sha(p);need(expected is None or h==expected,'source mismatch '+str(rel));hashes[str(p.relative_to(root))]=h;return bl.rows(p) if lines else bl.read(p)
    fixed=load(bl.FIXED);need(fixed['status']=='FIXED_ROLLOUT_DEVELOPMENT_PASS','fixed not ready')
    stop=load(STOP);need(stop['complete'] and not any(v for ds in stop['pending_calls'].values() for v in ds.values()),'stop cache pending')
    init=load(str(Path(STOP).parent/'initial_answers.json'),stop['output_sha256']['initial_answers.json']);terminal=load(str(Path(STOP).parent/'terminal_fallback_draws.json'),stop['output_sha256']['terminal_fallback_draws.json'])
    need(set(init)=={q for q,r in d['raw'].items() if r['status']=='attempted'},'initial answer coverage')
    ss=load(bl.STATE);oldf=load(bl.OLD_FEATURES,ss['config']['source_sha256'][bl.OLD_FEATURES]);est=fit_estimator(root,load,d,oldf)
    # Restore exact fallback draws using the same implementation as fixed replay.
    plans,reuse,reason=fx.fallback_plan(d);fb={};fbcalls={};base=Path(bl.FIXED).parents[2]/'fallback_draws'
    for sid,p in plans.items():
        cc=dict(reuse[sid]);path=base/(sid+'.json')
        if (root/path).exists():
            z=load(str(path));need(z['plan_sha256']==core.digest(p),'fallback provenance')
            for i,c in z['calls'].items():
                need(i not in cc,'duplicate fallback draw');v=fx.sr.parse_call('local_'+i,c,d['step'].LOCAL,d['step'].payload(p,i),d['step']);cc[i]=dict(record=c,value=v,legacy=False)
        f,err=fx.fallback_features(p,cc,d['step'])
        if f is None:reason[sid]=err
        else:fb[sid]=f;fbcalls[sid]=[(x['record'],2048,'fallback_local13') for x in cc.values()]
    for sid,cc in terminal.items():
        calls=[(x['record'],2048,'fallback_local13') for x in cc.values()];need(all(c['status']=='ok' for c,_,_ in calls),'invalid terminal draw')
        if sid in fbcalls:need(sorted(bl.usage(c) for c,_,_ in calls)==sorted(bl.usage(c) for c,_,_ in fbcalls[sid]),'terminal reuse cost mismatch')
        else:fbcalls[sid]=calls
    # Current-state calls, restored from the same frozen per-snapshot sources.
    statecalls={}
    for sid,p in d['plans'].items():
        f=d['features'][sid];path=Path(bl.OLD_FEATURES if f['source']=='exact_historical_snapshot' else bl.STATE).parent/'snapshots'/(sid+'.json')
        z=load(str(path),ss['config']['old_feature_shards'][sid] if f['source']=='exact_historical_snapshot' else None);cc=z['calls'];local=[(c,2048,'local13') for k,c in cc.items() if k.startswith('local_')]
        if p['base13'] is not None:
            old=d['legacy'][sid];need(not local,'duplicate local draw');local=[(old['calls']['local_'+n['id']+'_0'],2048,'local13') for n in p['feature_graph']['nodes']]
        need(len(local)==len(p['feature_graph']['nodes']),'local call count');statecalls[sid]=(local,[(cc['checks'],4096,'structural_checks')]);need(sum(bl.usage(c) or 0 for c,_,_ in local+statecalls[sid][1])==f['logical_feature_tokens'],'local cost drift')
    # Restore public matching records, not feedback. Exact cached attempts only.
    ar=fx.ar;am=load(bl.ACTION);oldroot=Path(fx.tr.REPORT).parent;match={}
    for k,p in d['ap'].items():
        i=ar.v2.key(p);reusehash=am['config']['reuse_sha256'].get(i);path=(oldroot if reusehash else Path(bl.ACTION).parent)/'actions'/(i+'.json');z=load(str(path),reusehash)
        if reusehash:z=dict(z,plan_sha256=core.digest(p))
        ar.v3.verify_record(z,p);need(ar.v3.terminal(z),'match incomplete');match[k]=[(c,4096,'candidate_matching') for c in z['attempts']]
        need(sum(bl.usage(c) or 0 for c,_,_ in match[k])==d['predictions'][42][k]['match_logical_tokens'],'match cost drift')
    rawold=load(bl.RAW,d['unified']['config']['source_sha256']);gh=rawold['config']['graph_source_sha256'];paths=[p for p in (root/'validation_graphs').glob('*/report.json') if bl.sha(p)==gh];need(paths,'original graph source missing');gg=load(str(paths[0].relative_to(root)),gh)
    graph={}
    for r in gg['records']:
        cc=[r['decomposition']] if r.get('decomposition') is not None else []
        cc += [x['record'] for x in r.get('transport_failures',[]) if x.get('stage')=='decomposition' and x.get('record')!=r.get('decomposition')]
        graph[r['qid']]=[(c,1536,'decomposition_original') for c in cc]
    sc=load(bl.SCHEMA,ss['config']['source_sha256'][bl.SCHEMA]);schema={r['qid']:[(c,4096,'decomposition_schema') for c in r.get('transport_failures',[])+([r['generation']] if r.get('generation') is not None else [])] for r in sc['records'] if r['split']=='val'}
    scores=fx.build_scores(d,fb,reason)
    def roll(q,seed,m,budget,eta,tau):
        raw=d['raw'][q];owner=raw;units=raw['initial_units'];stage='t0';trace=[];L=Ledger(budget);seen=set();status='complete';stop_reason='max_rounds';answer=None;answer_rec=init.get(q);error=None
        def finish(rec):
            nonlocal answer,status,error
            try:
                L.call(rec,512,'answer')
                if rec.get('status')=='ok':answer=rec
                else:status='answer_'+rec.get('status','missing')
            except (BudgetBlocked,MissingRecord) as e:status='answer_unavailable';error=str(e)
        def group(calls,reserve):
            for c,cap,k in calls:L.call(c,cap,k,reserve)
        if raw['status']!='attempted':status=raw['status'];stop_reason=status
        else:
            try:
                # Initial answer reserve is derived from the current public answer request.
                reserve=bound(answer_rec,512)
                if not graph.get(q):raise MissingRecord('decomposition_original')
                group(graph[q],reserve)
                if m!='Random':
                    if not schema.get(q):raise MissingRecord('decomposition_schema')
                    group(schema[q],reserve)
                for rd in (1,2,3):
                    st=d['states'].get((q,stage))
                    if not st:raise MissingRecord('current_state')
                    sid=st['snapshot_id'];fallback=st['fallback_required']
                    reserve=bound(answer_rec,512)
                    if m!='Random' and sid not in seen:
                        if fallback:
                            if sid not in fbcalls:raise MissingRecord('original_graph_unavailable' if not st['public_payload']['graph']['nodes'] else 'fallback_local13')
                            group(fbcalls[sid],reserve)
                        else:
                            loc,checks=statecalls[sid];group(loc,reserve)
                            if m!='V0-original-frozen':group(checks,reserve)
                        seen.add(sid)
                    if rd==3:break
                    if not fallback and m not in ('Random','V0-original-frozen'):
                        p=d['posts'][seed][sid];C=p['C_ind'] if m=='V3-Ind' else p['C']
                        if C>=tau:stop_reason='sufficient';break
                    g=scores[seed].get((q,stage));s=(g or {}).get('scores',{}).get(m)
                    if not s:raise MissingRecord((g or {}).get('reason') or 'missing_decision')
                    qr=owner.get('query_common');L.call(qr,512,'query',reserve)
                    if qr.get('status')!='ok':raise MissingRecord('invalid_query')
                    pp=d['groups'][q,stage]
                    if not fallback and m not in bl.NO_MATCH:
                        for a in pp:group(match[a['qid'],a['stage']],reserve)
                    # Only the current public action is used for the train-fitted estimate.
                    costs={}
                    for a in pp:
                        payload=a['payload'];x={'query':payload['query'],'candidate':payload['candidate']};nn=len(st['public_payload']['graph']['nodes'] or []) if fallback else len(d['features'][sid]['fact_order']);costs[a['agent']]=estimate(est,raw['dataset'],rd,x,nn,m,fallback)
                    gs=s if m=='Random' else decision(s,costs,eta,budget)
                    if m!='Random' and max(gs.values())<=0:stop_reason='nonpositive_gain';break
                    agent=fx.select(gs)
                    # Only after selecting: selected recipient's request token count is
                    # exposed to its execution gate. Never re-rank by realized usage.
                    br=next(b for b in owner['branches' if rd==1 else 'paths'] if b['agent_id']==agent);f=br.get('feedback')
                    L.call(f,1024,'feedback',reserve)
                    trace.append(dict(before_stage=stage,agent=agent,scores=gs,estimated_costs=costs,fallback=fallback,feedback_status=f.get('status')))
                    if f.get('status') not in fx.sr.GOOD:status='feedback_'+f.get('status','missing');stop_reason=status;break
                    stage='R1_'+agent if rd==1 else 'R2_'+stage[3:]+'_'+agent;owner=br;units=br['evidence_after'];answer_rec=br.get('answer')
            except BudgetBlocked as e:stop_reason='budget:'+str(e)
            except MissingRecord as e:status='unavailable';stop_reason='missing:'+str(e);error=str(e)
            # Never substitute a shorter cached answer for a different evidence state.
            # If model/state unavailable, report failure, rather than routing with oracle.
            if status=='complete':finish(answer_rec)
            if answer is not None:need(answer['input']['visible_evidence']==[{k:u[k] for k in ('unit_id','title','text')} for u in units],'answer evidence mismatch')
        return dict(qid=q,dataset=raw['dataset'],policy=m,status=status,trace=trace,terminal_stage=stage,terminal_units=units,answer=answer,stop_reason=stop_reason,error=error,tokens=L.spent,call_ledger=L.calls,budget=budget)
    # Keep complete choices before opening gold. Evaluate all predeclared validation configs.
    grid=[(b,e,t) for b in BUDGETS for e in ETAS for t in TAUS]
    cfg=dict(version='a3c-dynamic-budget-cached-replay-1205-v1',script_sha256=bl.sha(Path(__file__)),sources=dict(hashes),budgets=BUDGETS,etas=ETAS,taus=TAUS,policies=MODELS,estimator={ds+'|'+rd:v for (ds,rd),v in est.items()},selection='max F1, then Recall, then lower tokens, then lower eta/tau, per dataset/policy/budget; validation only')
    out=root/'advanced_v1/A3-C/dynamic_budget_replay_1205_v1'/core.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    # Random ignores eta/tau; other policies with no C still keep the same grid.
    rows=[]
    for b,e,t in grid:
        for seed in fx.SEEDS:
            for m in MODELS:
                if m=='Random' and (e!=ETAS[0] or t!=TAUS[0]):continue
                for q in sorted(d['raw']):
                    z=roll(q,seed,m,b,e,t);z.update(seed=seed,eta=e,tau=t);rows.append(z)
    cp=out/'choices.json';core.atomic(cp,[{k:v for k,v in z.items() if k not in ('answer','terminal_units')} for z in rows])
    # Gold offline after decision choices committed, original exact support metrics.
    dm=load('data_processed_v2/manifest.json');em=load('environments_v2_1/manifest.json');need(bl.sha(root/'data_processed_v2/manifest.json')==em['config']['stage01_manifest_sha256'] and bl.sha(root/'environments_v2_1/manifest.json')==d['unified']['config']['environment_manifest_sha256'],'gold lineage')
    gold={};corp={};audit={}
    for ds in fx.DS:
        v=dm['datasets'][ds]['splits']['val'];base=f'data_processed_v2/{ds}/val/';ar=f'{ds}/val/audit_offline_only.jsonl'
        gold.update(bl.idx(load(base+'gold_offline_only.jsonl',v['files_sha256']['gold_offline_only.jsonl'],True),lambda z:z['qid']));corp.update(bl.idx(load(base+'corpus_env_only.jsonl',v['files_sha256']['corpus_env_only.jsonl'],True),lambda z:z['qid']));audit.update(bl.idx(load('environments_v2_1/'+ar,em['files_sha256'][ar],True),lambda z:z['qid']))
    need(set(gold)==set(corp)==set(audit)==set(d['cohort']),'gold cohort mismatch')
    by=collections.defaultdict(list)
    for z in rows:
        q=z['qid'];v=fx.score_gold(z,d['raw'][q],gold[q],audit[q],corp[q]);v.update({k:z[k] for k in ('dataset','policy','seed','budget','eta','tau','tokens','stop_reason','status')});v['zero_query']=float(not z['trace']);v['budget_stop']=float(z['stop_reason'].startswith('budget:'));by[z['dataset'],z['budget'],z['policy'],z['eta'],z['tau']].append(v)
    summary={};selected={};metrics=('Recall','EM','F1','tokens','actual_queries','completed','zero_query','budget_stop','nonabstain')
    for ds in fx.DS:
        summary[ds]={};selected[ds]={}
        for b in BUDGETS:
            summary[ds][str(b)]={};selected[ds][str(b)]={}
            for m in MODELS:
                vals=[]
                for e,t in [(ETAS[0],TAUS[0])] if m=='Random' else [(e,t) for e in ETAS for t in TAUS]:
                    rr=by[ds,b,m,e,t];need(len(rr)==90,'fixed evaluation count');s=gr.stat([{k:statistics.mean(r[k] for r in rr if r['seed']==seed) for k in metrics} for seed in fx.SEEDS]);vals.append(dict(eta=e,tau=t,metrics=s,stop_reasons=dict(collections.Counter(r['stop_reason'] for r in rr))))
                summary[ds][str(b)][m]=vals;best=max(vals,key=lambda z:(z['metrics']['F1']['mean'],z['metrics']['Recall']['mean'],-z['metrics']['tokens']['mean'],-z['eta'],-z['tau']));selected[ds][str(b)][m]=best
            # Paired qid CI for chosen configs; exploratory, selection on same val.
            rr={s:{} for s in fx.SEEDS}
            for m,z in selected[ds][str(b)].items():
                for s in fx.SEEDS:rr[s][m]=[r for r in by[ds,b,m,z['eta'],z['tau']] if r['seed']==s]
            selected[ds][str(b)]['paired_bootstrap']={m:{k:gr.bootstrap(rr,'V3-Joint',m,k) for k in ('Recall','EM','F1')} for m in ('V0-original-frozen','MatrixAug-F','V2-A2T-F','V3-Ind','Random')}
    need(all(z['tokens']<=z['budget'] for z in rows),'budget exceeded');need(all(bl.sha(root/k)==h for k,h in hashes.items()),'source changed')
    core.atomic(out/'per_qid.json',[r for rr in by.values() for r in rr]);rep=dict(status='DYNAMIC_BUDGET_VALIDATION_REPLAY_COMPLETE',api_calls=0,fit_calls=1,model_refit_calls=0,hard_budget_live_verified=False,forced_answer_evaluated=False,config=cfg,selected=selected,all_configs=summary,output_sha256={n:bl.sha(out/n) for n in ('choices.json','per_qid.json')},notes=['Cached replay only: current request provider prompt_tokens and configured output cap at execution boundary. No future feedback usage enters candidate scoring. Actual usage charged only after gate. Not a live hard-budget certification.','When budget blocks a state update, stop and attempt an answer from current verified evidence if affordable; this is logged. If data unavailable, keep fixed cohort and zero answer.','Train-only historical cost regression; update cost estimated by node count and training mean local/check costs. Historical protocol differs from unified validation.','Budgets 8/16/24/32/48k were chosen as an explicit development grid; selection only on validation, no independent test.','Only abstention-capable answers. Strict V1, forced-answer experiment, live token counting/remote budget gate remain.'])
    core.atomic(out/'report.json',rep)
    print(json.dumps(dict(status=rep['status'],api_calls=0,hard_budget_live_verified=False,forced_answer_evaluated=False,selected={ds:{b:{m:{'eta':z['eta'],'tau':z['tau'],**{k:round(v['mean'],5) for k,v in z['metrics'].items()}} for m,z in vv.items() if m in ('V0-original-frozen','V3-Joint','Random')} for b,vv in ss.items()} for ds,ss in selected.items()}),indent=2));print('REPORT:',out/'report.json')

def self_test():
    c={'usage':{'prompt_tokens':20,'total_tokens':25},'status':'ok'};l=Ledger(100);l.call(c,10,'q',50);assert l.spent==25
    try:l.call(c,10,'a',50);raise AssertionError('gate failed')
    except BudgetBlocked:pass
    assert l.spent==25 and len(l.calls)==1
    try:l.call({'usage':{'total_tokens':10}},10,'bad');raise AssertionError('missing prompt accepted')
    except MissingRecord:pass
    assert decision({'B':.2,'C':.1},{'B':80,'C':10},.5,100)=={'B':-.2,'C':.05}
    assert fx.select({'B':.1,'C':.1})=='B'
    print('DYNAMIC_BUDGET_REPLAY_SELF_TEST_PASS')
if __name__=='__main__':main()
