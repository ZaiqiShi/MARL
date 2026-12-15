#!/usr/bin/env python3
"""No-API terminal-refresh coverage and cached budget feasibility preflight.
Read frozen V3 paths only. Does not rerank, certify live budgets, change labels,
repeat invalid responses, or claim a terminal refresh was executed online.
"""
import argparse, collections, importlib.util, json
from pathlib import Path
import a5e_formal_final_preflight_1205 as pre
import a3c_formal_budget_replay_1205 as budget
import a3c_formal_full_rollout_1205 as full
import a0d_prepare as prep

need=pre.need

def snapshot(raw,units):
    return prep.digest(dict(qid=raw['qid'],graph_id=raw['graph_id'],evidence_version_id=prep.digest(units)))

def endpoints(raw,trace,n):
    need(type(n) is int and 0<=n<=len(trace)<=2 and len(set(trace))==len(trace) and set(trace)<=set('BCD'),'path identity')
    u=raw['initial_units']; seq=[snapshot(raw,u)];owner=raw
    for i,a in enumerate(trace[:n]):
        br=next(z for z in owner['branches' if i==0 else 'paths'] if z['agent_id']==a)
        need(br['feedback']['status'] in ('ok','no_evidence'),'unverified reply')
        u=br['evidence_after'];seq.append(snapshot(raw,u));owner=br
    return seq

def feasibility(calls,spent,reserve,B):
    """Check historical prompt + cap reservations in original order."""
    start=spent
    for c,cap,k in calls:
        try:u=budget.upper(c,cap);t=budget.usage(c)
        except budget.Missing:return dict(status='missing_usage',increment=None)
        need(0<=t<=u,'cached usage beyond cap')
        if spent+u+reserve>B:return dict(status='refresh_blocked',increment=None,blocked_at=k)
        spent+=t
    return dict(status='feasible_cached',increment=spent-start)

def main(root):
    d=budget.load(root);hashes=dict(d['hashes']);bp=root/pre.BR;br=pre.read(bp)
    need(br['status']=='FORMAL_A3_CACHED_BUDGET_REPLAY_COMPLETE','budget source')
    fp=root/'advanced_v1/A3-C/formal_full_rollout_1205_v1/63803abddf7e77ce/report.json'
    fr=pre.read(fp);need(fr['status']=='FORMAL_A3_FULL_FIXED_ROLLOUT_COMPLETE','fixed source')
    def export(p,r,n):
        z=p.parent/n; h=pre.sha(z);need(h==r['output_sha256'][n],'export hash '+n);hashes[str(z.relative_to(root))]=h;return pre.read(z)
    for p in (bp,fp):hashes[str(p.relative_to(root))]=pre.sha(p)
    fixed=export(fp,fr,'paths.json');counts=collections.Counter();unique={};results=[]
    def assess(kind,B,seed,q,p):
        raw=d['raw'][q];ds=raw['dataset'];n=p['successful_rounds'];rec=dict(kind=kind,budget=B,dataset=ds,seed=seed,qid=q,trace=p['trace'],successful_rounds=n,stop_reason=p.get('stop_reason'),terminal_status=None)
        key=f'{kind}/{B}/{ds}'
        if raw['status']!='attempted':
            rec['terminal_status']='not_attempted';counts[key+'/not_attempted']+=1;results.append(rec);return
        seq=endpoints(raw,p['trace'],n);sid=seq[-1];rec['snapshot_id']=sid
        po=d['posts'][seed].get(sid);orig=d['orig'].get(sid);cc=list(d['sc'].get(sid,[]))
        if po is not None:
            rec.update(terminal_status='structured_cached',C=po['C'],C_ind=po['C_ind'],F=po['F'],fact_order=po['fact_order'],bridge_order=po['bridge_order'],p_BMS=po['p_BMS'],binding_prob=po['binding_prob'])
            need(bool(cc),'structured cache missing calls')
        elif orig is not None and orig['status']=='ready':
            rec['terminal_status']='original_features_cached';cc+=d['oc'].get(sid,[])
        else:
            rec['terminal_status']='original_features_missing';rec['original_nodes']=len(raw.get('nodes') or [])
        k=(q,sid);u=unique.setdefault(k,dict(qid=q,dataset=ds,snapshot_id=sid,terminal_status=rec['terminal_status'],original_nodes=len(raw.get('nodes') or []),paths=0));need(u['terminal_status']==rec['terminal_status'],'seed coverage drift');u['paths']+=1
        counts[key+'/'+rec['terminal_status']]+=1
        if B is not None and n==2 and p.get('stop_reason')=='max_rounds':
            # Last successful feedback is the terminal observation. Existing
            # budget replay explicitly did not refresh after this feedback.
            # Same evidence version was already evaluated, hence reuse.
            counts[key+'/max_rounds_2']+=1
            if sid in seq[:-1] and rec['terminal_status']=='structured_cached':
                rec['extra_refresh']=dict(status='same_evidence_reuse',increment=0)
            elif rec['terminal_status'] not in ('structured_cached','original_features_cached'):
                rec['extra_refresh']=dict(status='missing_terminal_features',increment=None)
            elif not p['ledger_complete']:
                rec['extra_refresh']=dict(status='incomplete_ledger',increment=None)
            else:
                t=pre.audit_ledger(p,B);ans=[c for c in p['calls'] if c['kind']=='answer']
                if t is None:rec['extra_refresh']=dict(status='missing_original_answer',increment=None)
                else:
                    # Dedup exact repeated response identity, as original calls().
                    seen=set();uniq=[]
                    for c,cap,typ in cc:
                        h=full.gr.digest(c)
                        if h not in seen:uniq.append((c,cap,typ));seen.add(h)
                    rec['extra_refresh']=feasibility(uniq,p['tokens']-t,ans[0]['upper'],B)
            counts[key+'/extra_'+rec['extra_refresh']['status']]+=1
        results.append(rec)
    for s in pre.SEEDS:
        for rd in (1,2):
            for q,p in fixed[str(s)]['V3-Joint'][str(rd)].items():assess('fixed_R'+str(rd),None,s,q,p)
    for B in pre.BUDGETS:
        pp=export(bp,br,f'paths_{B}.json');pp=[p for p in pp if p['policy']=='V3-Joint'];need(len(pp)==1200,'budget V3 cohort')
        for p in pp:assess('budget',B,int(p['seed']),p['qid'],p)
    need(len(results)==8400,'fixed and budget path coverage')
    uc=collections.Counter(f"{x['dataset']}/{x['terminal_status']}" for x in unique.values())
    # Availability only; no installed tokenizer is asserted equivalent to the provider.
    modules={n:importlib.util.find_spec(n) is not None for n in ('transformers','tokenizers','tiktoken','dashscope')}
    cfg=dict(version='formal-terminal-refresh-preflight-1205-v1',sources=hashes,script_sha256=pre.sha(Path(__file__)))
    out=root/'advanced_v1/A3-C/formal_terminal_refresh_preflight_1205_v1'/pre.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    for name,x in [('terminal_paths.json',results),('unique_terminal_states.json',list(unique.values()))]:pre.atomic(out/name,x)
    rep=dict(status='FORMAL_A3_TERMINAL_REFRESH_PREFLIGHT_COMPLETE',api_calls=0,paths=len(results),unique_states=len(unique),unique_coverage=dict(uc),path_coverage=dict(counts),local_tokenizer_modules=modules,provider_prompt_counter_verified=False,config=cfg,output_sha256={n:pre.sha(out/n) for n in ('terminal_paths.json','unique_terminal_states.json')},notes=['No new calls or model training. Terminal posterior is offline cached, not a live update.','Fallback-ready means original local features exist, not a new terminal C; no invented chain probability.','Budget feasibility checked only for two-successful-round max_rounds paths; preserves original answer reserve and fixed historical trajectory; NOT a new hard-budget policy.','Missing original features retained; no repeat of invalid responses. Local tokenizer installation does not establish provider equivalence.'])
    pre.atomic(out/'report.json',rep);print(json.dumps({k:v for k,v in rep.items() if k!='config'},indent=2,ensure_ascii=False));print('REPORT:',out/'report.json')

def selftest():
    raw=dict(qid='q',graph_id='g',initial_units=[],branches=[dict(agent_id='B',feedback={'status':'no_evidence'},evidence_after=[],paths=[dict(agent_id='C',feedback={'status':'ok'},evidence_after=[{'unit_id':'u'}])])]);seq=endpoints(raw,['B','C'],2);assert seq[0]==seq[1]!=seq[2]
    c=dict(usage=dict(prompt_tokens=10,total_tokens=12));assert feasibility([(c,20,'checks')],20,30,80)==dict(status='feasible_cached',increment=12);assert feasibility([(c,20,'checks')],21,30,80)['status']=='refresh_blocked';assert feasibility([({},20,'checks')],0,0,80)['status']=='missing_usage';print('FORMAL_A3_TERMINAL_REFRESH_PREFLIGHT_SELFTEST_PASS')

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--self-test',action='store_true');z=a.parse_args();selftest() if z.self_test else main(z.root.resolve())
