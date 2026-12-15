#!/usr/bin/env python3
"""A3-C cost ledger for the completed unified fixed-round development replay.
Read only frozen validation public/usage sources and committed choices. No API,
no fit, no test, no gold scoring. Explicitly NOT a hard-budget evaluator.
"""
import argparse, collections, json, hashlib, statistics
from pathlib import Path

FIXED='advanced_v1/A3-C/fixed_rollout_1205_v1/58de97f6b6c3de70/evaluations/b1042165a5b8e259/report.json'
STATE='advanced_v1/A3-C/state_refresh_1205_v1/be412e0c378f6caa/report.json'
ACTION='advanced_v1/A3-C/action_refresh_1205_v1/202bc8927aaaffd4/report.json'
UNIFIED='advanced_v1/A3-C/unified_collect_1205_v1/b6c59445dd6ac93c/report.json'
RAW='validation_raw/5ec7d2506cffa2f7/report.json'
SCHEMA='advanced_v1/A0-D/batch_schema_1205_recovery_v1/983faa235ed8238c/report.json'
LEGACY='validation_supervision_batch/b5ba970ccabb2046/uq/report.json'
OLD_FEATURES='advanced_v1/A1-U/batch_features_1205_v1/a35777a99e5a0f43/report.json'
DS=('hotpotqa','musique'); SEEDS=('42','43','44')
NO_MATCH={'V0-original-frozen','Matrix17-F-adapted','Persistence-F','A2T-NoMatch-F','Random'}

def need(ok,msg):
    if not ok: raise ValueError(msg)
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest(p.read_bytes())
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def idx(rr,key):
    d={}
    for r in rr:
        k=key(r);need(k not in d,'duplicate '+str(k));d[k]=r
    return d
def usage(c):
    t=((c or {}).get('usage') or {}).get('total_tokens')
    return t if type(t) is int and t>=0 else None

def totals(calls):
    vv=[usage(c) for c in calls]
    return {'tokens':sum(x for x in vv if x is not None),'missing_usage':sum(x is None for x in vv),'calls':len(vv)}

def add_component(out,missing,key,cost):
    if cost is None:missing.append(key+':missing_record');return
    if type(cost)==int:need(cost>=0,'negative cost');out[key]+=cost;return
    out[key]+=cost['tokens']
    if cost['missing_usage']:missing.append(key+':missing_usage='+str(cost['missing_usage']))

def local_parts(plan,shard,old):
    cc=shard['calls'];checks=cc.get('checks');need(checks is not None,'missing check')
    local=[v for k,v in cc.items() if k.startswith('local_')]
    need(len(local)+1==len(cc),'unexpected feature call key')
    if plan['base13'] is not None:
        need(not local and old is not None,'legacy local provenance')
        for n in plan['feature_graph']['nodes']:
            local.append(old['calls']['local_'+n['id']+'_0'])
    need(len(local)==len(plan['feature_graph']['nodes']),'local call count')
    return {'local13':totals(local),'structural_checks':totals([checks])}

def trace_ledger(q,policy,choice,states,local,fallback,graphs,schemas,ap,raw):
    out=collections.Counter();missing=[];seen=set();tr=choice['trace'];stage='t0';owner=raw
    add_component(out,missing,'decomposition_original',graphs.get(q))
    # All methods use the common query's original graph; non-random methods also
    # require the revised schema or its routing decision. Audits are offline.
    if policy!='Random':add_component(out,missing,'decomposition_schema',schemas.get(q))
    def state_charge(st,terminal=False):
        if policy=='Random':return
        s=states.get((q,st));
        if s is None:missing.append('state:'+st+':missing_state');return
        sid=s['snapshot_id']
        if sid in seen:return
        seen.add(sid)
        if s['fallback_required']:
            add_component(out,missing,'terminal_fallback_local13' if terminal else 'fallback_local13',fallback.get(sid));return
        p=local.get(sid)
        if p is None:missing.append('state:'+st+':missing_features');return
        add_component(out,missing,'terminal_local13' if terminal else 'local13',p['local13'])
        if policy!='V0-original-frozen':add_component(out,missing,'terminal_structural_checks' if terminal else 'structural_checks',p['structural_checks'])
    for n,x in enumerate(tr):
        need(x['before_stage']==stage,'path discontinuity')
        state_charge(stage)
        qr=owner.get('query_common');add_component(out,missing,'query',usage(qr));need(usage(qr)==x['query_tokens'],'query usage drift')
        if not x['fallback'] and policy not in NO_MATCH:
            s=states[q,stage]
            for a in s['legal_agents']:
                target='R1_'+a if stage=='t0' else 'R2_'+stage[3:]+'_'+a
                v=ap[q,target];add_component(out,missing,'candidate_matching',{'tokens':v['match_logical_tokens'],'missing_usage':v['match_missing_usage'],'calls':0})
        br=next(b for b in owner['branches' if n==0 else 'paths'] if b['agent_id']==x['agent'])
        f=br.get('feedback');add_component(out,missing,'feedback',usage(f));need(usage(f)==x['feedback_tokens'],'feedback usage drift')
        if (f or {}).get('status') not in ('ok','no_evidence'):break
        owner=br;stage=x['after_stage']
    need(stage==choice['terminal_stage'],'terminal stage mismatch')
    if tr and stage!='t0':state_charge(stage,True)
    if choice['status']=='complete':add_component(out,missing,'answer',usage(owner.get('answer')))
    else:missing.append('outcome:'+choice['status'])
    return {'qid':q,'policy':policy,'terminal_stage':stage,'status':choice['status'],'component_tokens':dict(out),'known_tokens':sum(out.values()),'missing_components':missing,'complete_cached_ledger':not missing}

def self_test():
    u=lambda n:{'usage':{'total_tokens':n}}
    st={('q','t0'):{'snapshot_id':'s0','fallback_required':False,'legal_agents':['B']},('q','R1_B'):{'snapshot_id':'s1','fallback_required':False}}
    local={s:{'local13':totals([u(2)]),'structural_checks':totals([u(3)])} for s in ('s0','s1')}
    raw={'query_common':u(4),'branches':[{'agent_id':'B','feedback':dict(u(5),status='ok'),'answer':u(6)}]}
    c={'trace':[{'before_stage':'t0','after_stage':'R1_B','agent':'B','fallback':False,'query_tokens':4,'feedback_tokens':5}],'terminal_stage':'R1_B','status':'complete'}
    z=trace_ledger('q','V3-Joint',c,st,local,{}, {'q':totals([u(7)])},{'q':totals([u(8)])},{('q','R1_B'):{'match_logical_tokens':9,'match_missing_usage':0}},raw)
    assert z['known_tokens']==49 and z['complete_cached_ledger']
    z=trace_ledger('q','V0-original-frozen',c,st,local,{}, {'q':totals([u(7)])},{'q':totals([u(8)])},{},raw)
    assert z['known_tokens']==34
    st['q','R1_B']['snapshot_id']='s0';z=trace_ledger('q','V0-original-frozen',c,st,local,{}, {'q':totals([u(7)])},{'q':totals([u(8)])},{},raw);assert z['known_tokens']==32
    assert totals([u(3),{}])=={'tokens':3,'missing_usage':1,'calls':2}
    print('BUDGET_LEDGER_SELF_TEST_PASS')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--self-test',action='store_true');a.add_argument('--graph-report',type=Path);args=a.parse_args()
    if args.self_test:self_test();return
    root=args.root.resolve();hashes={}
    def load(rel,expected=None,lines=False):
        p=root/rel;h=sha(p);need(expected is None or h==expected,'hash mismatch '+str(rel));hashes[str(p.relative_to(root))]=h;return rows(p) if lines else read(p)
    fix=load(FIXED);need(fix['status']=='FIXED_ROLLOUT_DEVELOPMENT_PASS' and not any(fix['fallback']['pending_calls'].values()),'fixed rollout not complete')
    src=fix['config']['source_sha256'];choices=load(str(Path(FIXED).parent/'choices.json'),fix['output_sha256']['choices.json']);need(set(choices)==set(SEEDS),'seed mismatch')
    s=load(STATE,src[STATE]);a=load(ACTION,src[ACTION]);u=load(UNIFIED,src[UNIFIED]);old=load(RAW,u['config']['source_sha256']);raw=idx(u['records'],lambda x:x['qid']);need(len(raw)==60,'fixed cohort')
    def export(rel,rep,n):return load(str(Path(rel).parent/n),rep['output_sha256'][n],True)
    states=idx(export(STATE,s,'public_states.jsonl'),lambda x:(x['qid'],x['stage']));plans=idx(export(STATE,s,'feature_plans.jsonl'),lambda x:x['snapshot_id']);feat=idx(export(STATE,s,'online_features.jsonl'),lambda x:x['snapshot_id']);need(set(plans)==set(feat),'state feature coverage')
    ap=idx(export(ACTION,a,'action_predictions_seed_42.jsonl'),lambda x:(x['qid'],x['stage']))
    legacy=idx(load(LEGACY,src[LEGACY])['jobs'],lambda x:x['snapshot_id']);local={}
    for sid,p in plans.items():
        if feat[sid]['source']=='exact_historical_snapshot':
            rel=str(Path(OLD_FEATURES).parent/'snapshots'/(sid+'.json'));shard=load(rel,s['config']['old_feature_shards'][sid])
        else:
            shard=load(str(Path(STATE).parent/'snapshots'/(sid+'.json')))
        parts=local_parts(p,shard,legacy.get(sid));need(sum(x['tokens'] for x in parts.values())==feat[sid]['logical_feature_tokens'] and sum(x['missing_usage'] for x in parts.values())==feat[sid]['missing_usage_calls'],'local cost mismatch '+sid);local[sid]=parts
    fallback={};base=Path(FIXED).parents[2]/'fallback_draws'
    for st in states.values():
        sid=st['snapshot_id'];p=st['public_payload'];ns=p['graph']['nodes'];
        if not st['fallback_required'] or not ns or sid in fallback:continue
        payload={k:p[k] for k in ('question','graph','visible_evidence')};o=legacy.get(sid);cc={}
        if o and o['payload']==payload:cc={n['id']:o['calls']['local_'+n['id']+'_0'] for n in ns if 'local_'+n['id']+'_0' in o['calls']}
        path=base/(sid+'.json')
        if (root/path).exists():
            z=load(str(path));need(not set(cc)&set(z['calls']),'duplicate fallback draw');cc.update(z['calls'])
        if set(cc)=={n['id'] for n in ns}:fallback[sid]=totals(cc.values())
    schema=load(SCHEMA,s['config']['source_sha256'].get(SCHEMA));sc=idx([r for r in schema['records'] if r['split']=='val'],lambda x:x['qid']);need(set(sc)==set(raw),'schema qid mismatch')
    schemas={q:totals([r['generation']]+r.get('transport_failures',[])) for q,r in sc.items() if r.get('generation') is not None}
    gh=old['config']['graph_source_sha256'];candidates=[(root/args.graph_report).resolve()] if args.graph_report else sorted((root/'validation_graphs').glob('*/report.json'))
    candidates=[p for p in candidates if p.is_file() and sha(p)==gh];graphs={};graph_status='source_not_found'
    if candidates:
        g=load(str(candidates[0].relative_to(root)),gh);gi=idx(g['records'],lambda x:x['qid']);need(set(gi)==set(raw),'graph qid mismatch')
        for q,r in gi.items():
            cc=[r['decomposition']] if r.get('decomposition') is not None else []
            cc += [x['record'] for x in r.get('transport_failures',[]) if x.get('stage')=='decomposition' and x.get('record')!=r.get('decomposition')]
            if cc:graphs[q]=totals(cc)
        graph_status='verified'
    allrows=[];summary={}
    for ds in DS:
        ids=sorted(q for q,r in raw.items() if r['dataset']==ds);need(len(ids)==30,'dataset cohort')
        summary[ds]={}
        for rd in ('1','2'):
            summary[ds][rd]={}
            for m in choices['42']:
                rr=[];means=[];full=[];miss=collections.Counter()
                for seed in SEEDS:
                    rrr=[]
                    for q in ids:
                        v=trace_ledger(q,m,choices[seed][m][rd][q],states,local,fallback,graphs,schemas,ap,raw[q]);v.update(dataset=ds,round=int(rd),seed=int(seed));rrr.append(v);miss.update(v['missing_components'])
                    means.append(statistics.mean(v['known_tokens'] for v in rrr));full.append(sum(v['complete_cached_ledger'] for v in rrr));rr+=rrr
                allrows+=rr;summary[ds][rd][m]={'known_tokens_mean':statistics.mean(means),'known_tokens_std':statistics.stdev(means),'complete_cached_ledger_qids_by_seed':full,'missing_components':dict(miss)}
    gaps={ds:{'fixed_qids':30,'initial_answer_missing':sum(r['dataset']==ds and r['status']=='attempted' and not r.get('answer') for r in raw.values()),'terminal_fallback_snapshots_without_local_features':len({s['snapshot_id'] for s in states.values() if s['dataset']==ds and s['remaining_budget']==0 and s['fallback_required'] and s['public_payload']['graph']['nodes'] and s['snapshot_id'] not in fallback}),'original_decomposition_usage_missing_qids':sum(r['dataset']==ds and (q not in graphs or graphs[q]['missing_usage']) for q,r in raw.items()),'schema_usage_missing_qids':sum(r['dataset']==ds and (q not in schemas or schemas[q]['missing_usage']) for q,r in raw.items())} for ds in DS}
    report={'status':'BUDGET_LEDGER_COMPLETE','hard_budget_ready':False,'api_calls':0,'fit_calls':0,'graph_source_status':graph_status,'summary':summary,'gaps':gaps,'source_sha256':hashes,'script_sha256':sha(Path(__file__)),'notes':['Fixed committed paths only; no selection uses realized counterfactual costs.','Known tokens reconstructed from cached calls, no unrecorded cost treated as zero.','Original decomposition charged to all policies because query uses original graph; revised schema charged to nonrandom policies including V0 because they use revised facts or fallback routing. Offline graph audits excluded.','Exact state feature cache reuse within path; terminal state feature charge for model policies. Static currently charges the same current feature calls as dynamic because fixed runner actually uses those features.','Zero-round answer, forced answer, pre-call exact token upper bounds and train-only cost estimator remain required. No equal-budget result or threshold selection claimed.']}
    need(all(sha(root/k)==h for k,h in hashes.items()),'source changed during ledger build')
    out=root/'advanced_v1/A3-C/budget_ledger_1205_v1'/digest(json.dumps({'source':hashes,'script':report['script_sha256']},sort_keys=True).encode())[:16];out.mkdir(parents=True,exist_ok=True)
    pp=out/'per_path.json';pp.write_text(json.dumps(allrows,ensure_ascii=False,indent=2)+'\n');report['output_sha256']={'per_path.json':sha(pp)};(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'hard_budget_ready':False,'api_calls':0,'graph_source_status':graph_status,'gaps':gaps,'summary':{ds:{rd:{m:v for m,v in d.items() if m in ('V0-original-frozen','V3-Joint','Random')} for rd,d in ss.items()} for ds,ss in summary.items()}},ensure_ascii=False,indent=2));print('REPORT:',out/'report.json')

if __name__=='__main__':main()
