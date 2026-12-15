#!/usr/bin/env python3
'''Validation-only adaptive cost/stop replay of the frozen 400-qid cohort.
No API, no training, no test, no forced-answer cache. Cached prompt token +
configured completion cap is an execution-boundary gate, NOT a live certified
prompt tokenizer. Candidate ranking never uses future reply/answer usage.
Terminal answers use the frozen abstention-capable protocol; no extra terminal
verification when no further decision is made. Incidental offline transport
retries are not simulated; missing logical usage is never treated as zero.
'''
import argparse, collections, math, json, statistics
from pathlib import Path
import numpy as np
import a3c_formal_full_rollout_1205 as full
import a3c_formal_v1_1205 as v1
import a3c_formal_complete_inputs_1205 as inputs
import a0d_prepare as prep

roll=full.roll;gr=full.gr;fa=full.fa;need=gr.need;read=gr.read;rows=gr.rows;sha=gr.sha
DS=roll.DS;SEEDS=roll.SEEDS
V1='advanced_v1/A3-C/formal_v1_1205_v1/d64e7ee9313ee26c/report.json'
TRAIN='advanced_v1/A0-D/formal_supervision_1205_v1/09fd40858b9fc2f1/report.json'
POLICIES=('Random','Keyword','V0-original-frozen','V0-matched','V1','MatrixAug-F','V2','V3-Ind','V3-Static','V3-Joint')
BUDGETS=(8000,16000,24000,32000,48000);ETAS=(0.,.1,.25,.5,1.);TAUS=(.8,.9,.95)
CHAIN={'V3-Joint','V3-Ind','V3-Static'};PLAIN={'Random','Keyword'}
class Block(Exception):pass
class Missing(Exception):pass

def usage(c,key='total_tokens'):
    x=((c or {}).get('usage') or {}).get(key)
    if type(x)!=int or x<0:raise Missing('missing_'+key)
    return x

def upper(c,cap):return usage(c,'prompt_tokens')+cap
class Ledger:
    def __init__(self,budget):self.budget=budget;self.spent=0;self.calls=[];self.seen=set()
    def call(self,c,cap,kind,reserve=0,key=None):
        if key is not None and key in self.seen:return
        if c is None:raise Missing(kind+':record')
        try:u=upper(c,cap)
        except Missing as e:raise Missing(kind+':'+str(e)) from e
        if self.spent+u+reserve>self.budget:raise Block(kind)
        try:t=usage(c)
        except Missing as e:raise Missing(kind+':'+str(e)) from e
        need(t<=u,'cached usage exceeds prompt+cap: '+kind)
        self.spent+=t;self.calls.append(dict(kind=kind,tokens=t,upper=u,reserve=reserve,spent=self.spent))
        if key is not None:self.seen.add(key)
        need(self.spent<=self.budget,'budget overshoot')

def predictors(a):
    docs=a['candidate']['documents'];return [1.,len(a['query'].encode('utf8'))/100.,len(docs),sum(len(x['title'].encode('utf8')) for x in docs)/100.]

def train_estimate(aa,ff,train_states):
    fi=gr.index(ff,lambda a:(a['qid'],a['stage']));groups=collections.defaultdict(list)
    for a in aa:
        need(a['split']=='train','cost fit split');f=fi[a['qid'],a['stage']];need(f['split']=='train' and f['dataset']==a['dataset'],'cost fit identity')
        try:t=usage(f)
        except Missing:continue
        groups[a['dataset'],a['round']].append((predictors(a),t))
    est={}
    for ds in DS:
        local=[];structured=[]
        for p,calls in train_states:
            if p['dataset']!=ds:continue
            need(p['split']=='train','update estimate leakage')
            try:total=sum(usage(c) for c,_,kind in calls)
            except Missing:continue
            structured.append(total);local.extend(usage(c) for c,_,kind in calls if kind=='local13')
        need(local and structured,'train update costs unavailable')
        for rd in (1,2):
            g=groups[ds,rd];need(len(g)>=10,'train feedback costs unavailable');x=np.array([a for a,b in g]);y=np.array([b for a,b in g]);w=np.linalg.solve(x.T@x+np.diag([0.,1.,1.,1.]),x.T@y)
            est[ds,str(rd)]=dict(weights=w.tolist(),n_feedback=len(g),local_mean=statistics.mean(local),local_n=len(local),structured_mean=statistics.mean(structured),structured_n=len(structured))
    return est

def expected_cost(est,ds,rd,query,cand,n,route,policy,query_tokens):
    z=est[ds,str(rd)];reply=max(1.,float(np.dot(z['weights'],predictors(dict(query=query,candidate=cand)))))
    update=0 if policy in PLAIN else (n*z['local_mean'] if route=='C-Flat/M2-Matrix-original' or policy in ('V0-original-frozen','V0-matched') else z['structured_mean'])
    return query_tokens+reply+update

def state_calls(p,z,step,legacy):
    need(z['plan_sha256']==fa.h.digest(p),'state shard plan identity');tasks={t[0]:t for t in inputs.sr.feature_tasks(p,step)};need(set(z['calls'])==set(tasks),'state call coverage');out=[]
    for k,c in z['calls'].items():
        _,prompt,payload,_,cap=tasks[k];inputs.sr.parse_call(k,c,prompt,payload,step);out.append((c,cap,'structural_checks' if k=='checks' else 'local13'))
    if p['base13'] is not None:
        j=legacy[p['snapshot_id']];need(j['qid']==p['qid'],'legacy state identity')
        for n in p['feature_graph']['nodes']:
            c=j['calls']['local_'+n['id']+'_0'];out.append((c,2048,'local13'))
    return out

def load(root):
    hashes={}
    def track(p,expected=None):
        h=sha(p);need(expected is None or h==expected,'hash mismatch '+str(p));hashes[str(p.relative_to(root))]=h;return p
    def exp(p,r,n,lines=False):
        f=track(p.parent/n,r['output_sha256'][n]);return rows(f) if lines else read(f)
    vp=track(root/V1);vr=read(vp);need(vr['status']=='FORMAL_A3_V1_FIXED_ROLLOUT_COMPLETE','V1 incomplete');scores=exp(vp,vr,'scores.json');need(set(scores)=={str(s) for s in SEEDS},'seed coverage')
    rp=track(root/v1.PREVIOUS,vr['config']['sources'][v1.PREVIOUS]);fr=read(rp);need(fr['status']=='FORMAL_A3_FULL_FIXED_ROLLOUT_COMPLETE','full replay incomplete')
    ip=track(root/full.INPUT,fr['config']['sources'][full.INPUT]);ir=read(ip);need(ir['complete'],'public input incomplete')
    # Reconstruct exact original-draw reuse using the already successful input loader.
    cfg,step,gg,uu,oo,lt,at,lr,mr=inputs.load(root);need(cfg==ir['config'],'original input config drift');hashes.update(cfg['source_sha256']);groups=gr.index(exp(ip,ir,'decision_groups.json'),lambda g:(g['qid'],g['stage']));need(len(groups)==1584 and gg==list(groups.values()),'group identity')
    orig=gr.index(exp(ip,ir,'original_features.jsonl',True),lambda z:z['snapshot_id']);mp=exp(ip,ir,'match_records.json');need(set(mp)==set(at),'match coverage')
    oc=collections.defaultdict(list)
    for k,t in lt.items():
        z=lr.get(k)
        if z is None:z=read(track(ip.parent/'local'/(k+'.json')))
        need(z['task_sha256']==fa.core.digest(t),'original draw identity');c=z['call'];need(c['input']==t['payload'],'original draw input')
        oc[t['snapshot_id']].append((c,2048,'original_local13'))
    match={}
    for k,p in at.items():
        fa.verify_record(mp[k],p);need(fa.terminal(mp[k]),'match incomplete');match[p['qid'],p['stage']]=[(c,4096,'candidate_match') for c in mp[k]['attempts']]
    rawp=track(root/roll.VAL,fr['config']['sources'][roll.VAL]);rr=read(rawp);need(rr['complete'],'val incomplete');raw={};initial={};graph={}
    # Old zero-round graph provenance comes from the original graph collection.
    op=track(root/inputs.roll.gr.RAW,rr['config']['source_sha256'][inputs.roll.gr.RAW]);old=read(op);gh=old['config']['graph_source_sha256'];gps=[p for p in (root/'validation_graphs').glob('*/report.json') if sha(p)==gh];need(len(gps)==1,'historical graph source');og=gr.index(read(track(gps[0],gh))['records'],lambda r:r['qid'])
    for i in rr['checkpoint_index']:
        z=read(track(rawp.parent/i['checkpoint'],i['sha256']));r=z['row'];q=r['qid'];need(q==i['qid']==z['qid'] and r['split']=='val' and q not in raw,'val identity');raw[q]=r;initial[q]=z['initial_answer'];graph[q]=z['graph'] if z['source']!='historical_val' else og[q].get('decomposition')
    need(collections.Counter(r['dataset'] for r in raw.values())=={d:200 for d in DS},'fixed cohort')
    sp=track(root/inputs.VS,ir['config']['source_sha256'][inputs.VS]);sr=read(sp);schema=gr.index(exp(sp,sr,'schemas.jsonl',True),lambda x:x['qid']);need(set(schema)==set(raw),'schema coverage')
    fp=track(root/fa.FR,ir['config']['source_sha256'][fa.FR]);frep=read(fp);plans=exp(fp,frep,'feature_plans.jsonl',True);features=gr.index(exp(fp,frep,'online_features.jsonl',True),lambda x:x['snapshot_id']);legacy,hh=fa.ef.legacy_jobs(root,step);hashes.update(hh)
    sc={};ts=[]
    for p in plans:
        sid=p['snapshot_id'];z=read(track(fp.parent/'snapshots'/(sid+'.json')));cc=state_calls(p,z,step,legacy)
        if p['split']=='train':ts.append((p,cc))
        else:sc[sid]=cc
    posts={};dual={}
    for s in SEEDS:
        posts[s]={};dual[s]={}
        for name,target in (('joint19',posts),('cdual13',dual)):
            d=root/fa.A1/name/f'seed_{s}';m=read(track(d/'done.json'));p=track(d/'validation_predictions.jsonl',m['validation_predictions.jsonl']);target[s]=gr.index(rows(p),lambda r:r['snapshot_id']);need(all(r['split']=='val' and r['qid'] in raw for r in target[s].values()),'posterior split')
        need(set(posts[s])==set(dual[s])=={sid for sid,f in features.items() if f['split']=='val' and f['status']=='feature_ready'},'posterior coverage')
        for sid,p in posts[s].items():fa.v2.posterior_identity(p,features[sid],s)
    tp=track(root/TRAIN);tr=read(tp);need(tr['status']=='FORMAL_SILVER_LABELS_COMPLETE' and tr['train_size']==250,'training cost cohort');aa=exp(tp,tr,'actions.jsonl',True);ff=exp(tp,tr,'offline_feedback.jsonl',True);need(not {x['qid'] for x in aa}&set(raw),'train/val leakage');est=train_estimate(aa,ff,ts)
    freeze=root/roll.FORMAL;fz=read(track(freeze/'report.json',rr['config']['formal_report_sha256']));need(fz['summary']['status']=='FORMAL_DATA_FREEZE_PASS','freeze identity')
    return dict(root=root,hashes=hashes,scores=scores,raw=raw,initial=initial,graph=graph,schema=schema,sc=sc,oc=oc,match=match,groups=groups,orig=orig,posts=posts,dual=dual,est=est,limits=rr['config']['limits'],freeze=freeze,fz=fz)

def replay(d,q,seed,policy,budget,eta,tau):
    raw=d['raw'][q];L=Ledger(budget);stage='t0';units=raw['initial_units'];answer=d['initial'][q];trace=[];routes=[];reason='max_rounds';success=0;last=None;answer_result=None;failure=None;caps=d['limits']
    def reserve():return upper(answer,caps['answer'])
    def calls(cc,sid=None):
        for c,cap,k in cc:
            # Reuse one exact response at the same evidence version, not a
            # different independent draw merely sharing a prompt.
            key=(sid,gr.digest(c)) if sid is not None else None
            L.call(c,cap,k,reserve(),key)
    def finish():
        nonlocal answer_result,failure
        try:
            L.call(answer,caps['answer'],'answer')
            if answer['status']=='ok':
                need(answer['input']['question']==raw['initial_observation']['question'] and answer['input']['visible_evidence']==[{k:u[k] for k in ('unit_id','title','text')} for u in units],'terminal answer evidence drift');answer_result=answer
            else:failure='answer_'+answer['status']
        except (Block,Missing) as e:failure=type(e).__name__+':'+str(e)
    if raw['status']!='attempted':return dict(trace=[],units=units,answer=None,status=raw['status'],routes=[],successful_rounds=0,stop_reason=raw['status'],tokens=0,calls=[],ledger_complete=False,stop_C=None)
    try:
        L.call(d['graph'][q],caps['decompose'],'original_decompose',reserve())
        if policy not in PLAIN and policy!='V0-original-frozen':L.call(d['schema'][q].get('generation'),4096,'structured_decompose',reserve())
        for rd in (1,2):
            g=d['groups'].get((q,stage));ss=d['scores'][str(seed)][q].get(stage);sid=prep.digest(dict(qid=q,graph_id=raw['graph_id'],evidence_version_id=prep.digest(units)))
            route=(ss or {}).get('routes',{}).get(policy);p=d['posts'][seed].get(sid);post=p
            if policy=='V3-Static':
                g0=d['groups'].get((q,'t0'));post=d['posts'][seed].get(g0['snapshot_id']) if g0 else None
            if policy not in PLAIN:
                if policy=='V0-original-frozen':calls(d['oc'].get(sid,[]),sid)
                else:
                    cc=d['sc'].get(sid,[])
                    if policy=='V0-matched':cc=[x for x in cc if x[2]=='local13']
                    calls(cc,sid)
                    if route=='C-Flat/M2-Matrix-original':calls(d['oc'].get(sid,[]),sid)
            C=None
            if policy in CHAIN and route in ('joint','joint_static') and post is not None:C=float(post['C_ind' if policy=='V3-Ind' else 'C'])
            last=C
            if C is not None and C>=tau:reason='sufficient';break
            owner,branches=roll.get_group(raw,stage)
            if owner is None or g is None or ss is None:
                # A failed current query is still a logical online call.
                own=raw if stage=='t0' else next((b for b in raw['branches'] if b['agent_id']==stage[3:]),None)
                qr=(own or {}).get('query_common')
                if qr is not None:L.call(qr,caps['query'],'query',reserve())
                reason='no_candidate_or_public_query';break
            need(g['snapshot_id']==sid,'current snapshot drift');qr=owner['query_common'];L.call(qr,caps['query'],'query',reserve())
            score=ss['scores'].get(policy)
            if score is None:reason='unavailable_policy_scores';break
            need(set(score)==set(g['legal_agents']),'candidate score coverage')
            if route in ('joint','joint_static') and policy not in ('V0-matched','V1'):
                for a in g['legal_agents']:calls(d['match'][q,roll.child(stage,a)])
            obs=raw['initial_observation'] if stage=='t0' else owner['feedback']['observation_after'];cd={c['agent_id']:c for c in obs['candidates']};gain={}
            if policy in PLAIN:gain=score
            else:
                if route=='C-Flat/M2-Matrix-original' or policy=='V0-original-frozen':prior=0.;n=len(raw['nodes'] or [])
                else:
                    pp=d['dual'][seed].get(sid) if policy=='V0-matched' else post;need(pp is not None,'missing current prior');prior=float(pp['F']);n=len(pp['fact_order']);prior=.5*(prior+C) if policy in CHAIN else prior
                gain={a:float(v)-prior-eta*expected_cost(d['est'],raw['dataset'],rd,g['query'],cd[a],n,route,policy,usage(qr))/budget for a,v in score.items()}
                if max(gain.values())<=0:reason='nonpositive_gain';break
            a=gr.pick(gain);br=branches[a];f=br.get('feedback')
            # Only selected request is charged; its actual reply usage is never
            # consulted by ranking. No reranking from future private lengths.
            L.call(f,caps['feedback'],'feedback',reserve());trace.append(a);routes.append(route)
            if f.get('status') not in roll.GOOD:reason='feedback_'+f.get('status','missing');break
            link=br.get('query') or {};need(link.get('query')==qr['query']==f['query'] and link.get('common_prompt_sha256')==qr['prompt_sha256'] and f['observation_before']==obs,'selected history drift')
            units=br['evidence_after'];answer=br.get('answer');success+=1;stage=roll.child(stage,a)
        # No new verification at terminal with no further action decision.
    except Block as e:reason='budget:'+str(e)
    except Missing as e:reason='missing:'+str(e);failure=reason
    if failure is None:finish()
    if failure and failure.startswith('Block:'):reason='budget:answer'
    return dict(trace=trace,units=units,answer=answer_result,status='complete' if answer_result is not None else failure or reason,routes=routes,successful_rounds=success,stop_reason=reason,tokens=L.spent,calls=L.calls,ledger_complete=not (reason.startswith('missing:') or (failure or '').startswith('Missing')),stop_C=last)

def main(root):
    d=load(root);cfg=dict(version='formal-a3-budget-cache-1205-v1',sources=d['hashes'],script_sha256=sha(Path(__file__)),budgets=list(BUDGETS),etas=list(ETAS),taus=list(TAUS),policies=list(POLICIES),seeds=list(SEEDS),selection='per budget V3 validation macro answer F1, then macro Recall, then lower mean tokens, then lower eta/tau; shared locked settings across policies',estimator={ds+'/'+str(rd):z for (ds,rd),z in d['est'].items()});out=root/'advanced_v1/A3-C/formal_budget_replay_1205_v1'/gr.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    print('FORMAL_A3_BUDGET_PREFLIGHT_PASS api_calls=0',flush=True)
    # Gold only for scoring paths; replay has no gold argument or access.
    gold={};ids={ds:sorted(q for q,r in d['raw'].items() if r['dataset']==ds) for ds in DS}
    for ds in DS:
        gg=[gr.index(rows(gr.checked(d['freeze']/rel,d['fz']['output_sha256'][rel])),lambda r:r['qid']) for rel in (f'data_processed/{ds}/val/gold_offline_only.jsonl',f'environments/{ds}/val/audit_offline_only.jsonl',f'data_processed/{ds}/val/corpus_env_only.jsonl')];need(all(set(x)==set(ids[ds]) for x in gg),'gold cohort');gold.update({q:tuple(g[q] for g in gg) for q in ids[ds]})
    def run(b,eta,tau,pol,save=False):
        rr={ds:{s:{p:[] for p in pol} for s in SEEDS} for ds in DS};paths=[]
        for s in SEEDS:
            for p in pol:
                for ds in DS:
                    for q in ids[ds]:
                        x=replay(d,q,s,p,b,eta,tau);z=roll.score(x,d['raw'][q],*gold[q]);z.update(tokens=x['tokens'],successful_rounds=x['successful_rounds'],ledger_complete=float(x['ledger_complete']),early_stop=float(x['successful_rounds']<2),sufficient_stop=float(x['stop_reason']=='sufficient'),stop_reason=x['stop_reason'],fallback_used=float('C-Flat/M2-Matrix-original' in x['routes']));rr[ds][s][p].append(z)
                        if save:paths.append(dict(dataset=ds,seed=s,policy=p,qid=q,**{k:x[k] for k in ('trace','routes','stop_reason','tokens','calls','ledger_complete','successful_rounds','stop_C')}))
        keys=('Recall','EM','F1','completed','nonabstain','tokens','successful_rounds','ledger_complete','early_stop','sufficient_stop','fallback_used')
        agg={ds:{p:gr.stat([{k:gr.mean([z[k] for z in rr[ds][s][p]]) for k in keys} for s in SEEDS]) for p in pol} for ds in DS};return agg,rr,paths
    grid=[];result={}
    for b in BUDGETS:
        candidates=[]
        for eta in ETAS:
            for tau in TAUS:
                agg,_,_=run(b,eta,tau,('V3-Joint',));macro=lambda k:statistics.mean(agg[ds]['V3-Joint'][k]['mean'] for ds in DS);z=dict(budget=b,eta=eta,tau=tau,macro_F1=macro('F1'),macro_Recall=macro('Recall'),mean_tokens=macro('tokens'),metrics=agg);grid.append(z);candidates.append(z)
        best=max(candidates,key=lambda z:(z['macro_F1'],z['macro_Recall'],-z['mean_tokens'],-z['eta'],-z['tau']));eta,tau=best['eta'],best['tau'];agg,rr,paths=run(b,eta,tau,POLICIES,True)
        ci={ds:{'V3-Joint minus '+p:{k:gr.bootstrap(rr[ds],'V3-Joint',p,k) for k in ('Recall','EM','F1','tokens')} for p in POLICIES if p!='V3-Joint'} for ds in DS}
        result[str(b)]=dict(eta=eta,tau=tau,metrics=agg,paired_bootstrap=ci,stop_counts={ds:{p:{s:dict(collections.Counter(z['stop_reason'] for z in rr[ds][s][p])) for s in SEEDS} for p in POLICIES} for ds in DS});roll.atomic(out/f'paths_{b}.json',paths);roll.atomic(out/f'per_qid_{b}.json',rr);roll.atomic(out/'grid.json',grid)
        print('BUDGET',b,'eta',eta,'tau',tau,flush=True)
        for ds in DS:
            for p,m in agg[ds].items():print(ds,p,' '.join(f'{k}={m[k]["mean"]:.4f}±{m[k]["sample_std"]:.4f}' for k in ('Recall','EM','F1','tokens','successful_rounds','completed','ledger_complete')),flush=True)
    rep=dict(status='FORMAL_A3_CACHED_BUDGET_REPLAY_COMPLETE',api_calls=0,config=cfg,results=result,output_sha256={p.name:sha(p) for p in out.glob('*.json') if p.name!='report.json'},notes=['Budget replay only, provider prompt usage at current execution boundary; not live certified hard budget. Actual future reply usage never ranks candidates.','All 400 qids fixed; missing usage fails closed, no inferred zero cost. Non-attempted qids have no replayed calls and incomplete ledger.','Online logical selected-path costs include original/structured decomposition, current decision state verification, current query, all required candidate matches, selected feedback and terminal answer. Exact same-state reused draws counted once; no additional terminal verification after maximum rounds.','Incidental offline acquisition transport retries not simulated. Only abstention-capable cached answers, forced-answer and independent whole-question sufficiency not available.','Validation tunes shared eta/tau per budget; no test access. Budget grid is inherited development grid. Original historical V0 retained separately.']);roll.atomic(out/'report.json',rep);print(rep['status'],'api_calls=0\nREPORT:',out/'report.json',flush=True)

def selftest():
    c={'usage':{'prompt_tokens':100,'total_tokens':120},'status':'ok'};L=Ledger(1000);L.call(c,200,'query',300);assert L.spent==120
    try:L.call(c,800,'feedback',100)
    except Block:pass
    else:raise AssertionError('budget gate failed')
    assert L.spent==120
    try:L.call({},10,'missing')
    except Missing:pass
    else:raise AssertionError('missing usage accepted')
    L.call(c,100,'local',key='k');L.call(c,100,'local',key='k');assert L.spent==240
    assert gr.pick({'B':1,'C':1})=='B'
    import copy
    def rec(**kw):return dict(c,**kw)
    ob=dict(question='Q',legal_agents=['B','C','D'],candidates=[dict(agent_id=a,documents=[dict(doc_id=a,title=a)]) for a in roll.AGENTS])
    ans=rec(input=dict(question='Q',visible_evidence=[]),result=dict(answer='A'))
    qr=rec(query='Q',prompt_sha256='prompt');r=dict(qid='q',dataset='hotpotqa',status='attempted',graph_id='g',nodes=[],initial_units=[],initial_observation=ob,query_common=qr,branches=[])
    for a in roll.AGENTS:
        r['branches'].append(dict(agent_id=a,query=dict(query='Q',common_prompt_sha256='prompt'),feedback=rec(query='Q',observation_before=ob),evidence_after=[],answer=ans,paths=[]))
    sid=prep.digest(dict(qid='q',graph_id='g',evidence_version_id=prep.digest([])))
    g=dict(snapshot_id=sid,legal_agents=list(roll.AGENTS),query='Q')
    pp=dict(C=.4,C_ind=.3,F=.6,fact_order=['f'])
    sc={'scores':{'V3-Joint':{'B':.8,'C':.7,'D':.6}},'routes':{'V3-Joint':'joint'}}
    e=dict(weights=[100.,0.,0.,0.],local_mean=100.,structured_mean=100.)
    d=dict(raw={'q':r},initial={'q':ans},graph={'q':c},schema={'q':dict(generation=c)},scores={'42':{'q':{'t0':sc}}},groups={('q','t0'):g},posts={42:{sid:pp}},dual={42:{}},sc={sid:[]},oc={},match={('q','R1_'+a):[] for a in roll.AGENTS},est={('hotpotqa','1'):e},limits=dict(decompose=1536,answer=512,query=512,feedback=1024))
    z=replay(d,'q',42,'V3-Joint',8000,0.,.9);assert z['trace']==['B'] and z['successful_rounds']==1 and z['status']=='complete' and z['tokens']==600
    d2=copy.deepcopy(d);d2['posts'][42][sid]['C']=.95;z=replay(d2,'q',42,'V3-Joint',8000,0.,.9);assert z['stop_reason']=='sufficient' and not z['trace'] and z['tokens']==360
    d2=copy.deepcopy(d);d2['scores']['42']['q']['t0']['scores']['V3-Joint']={a:.4 for a in roll.AGENTS};z=replay(d2,'q',42,'V3-Joint',8000,0.,.9);assert z['stop_reason']=='nonpositive_gain' and not z['trace']
    z=replay(d,'q',42,'V3-Joint',3000,0.,.9);assert z['tokens']<=3000 and z['stop_reason'].startswith('budget:') and not z['trace']
    print('FORMAL_A3_BUDGET_LEDGER_SELFTEST_PASS (synthetic)')
    print('FORMAL_A3_ADAPTIVE_REPLAY_SELFTEST_PASS (synthetic)')
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--self-test',action='store_true');x=a.parse_args();selftest() if x.self_test else main(x.root.resolve())
