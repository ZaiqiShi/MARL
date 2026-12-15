#!/usr/bin/env python3
"""Fill only missing stop-state caches for A3-C validation. No fit, no gold,
no test, no new queries or communications. Does NOT certify a hard budget.
Default read-only; --live requires explicit logical-call cap. Separate outputs.
"""
import argparse, collections, fcntl, os
from pathlib import Path
import a3c_budget_ledger_1205 as bl
import a3c_state_refresh_1205 as sr
core=sr.core; ef=sr.ef; need=core.need
DS=bl.DS

def plan(records,states,legacy,existing,raw,step):
    tasks={}; reused={}; missing_graph=set()
    def put(key,z):
        need(key not in tasks or tasks[key]==z,'task collision');tasks[key]=z
    for r in records:
        if r['status']!='attempted':continue
        need(r['split']=='val','validation only')
        p=raw.answer_payload(dict(nodes=r['nodes'] or []),r['initial_observation'])
        key='answer_'+r['qid'];put(key,dict(kind='initial_answer',qid=r['qid'],dataset=r['dataset'],payload=p,prompt=raw.ANSWER,max_tokens=raw.LIMITS['answer'],temperature=0))
        if r.get('answer') is not None:reused[key]=r['answer']
    for st in states:
        if st['remaining_budget']!=0 or not st['fallback_required']:continue
        sid=st['snapshot_id'];p=st['public_payload'];nodes=p['graph']['nodes']
        if not nodes:missing_graph.add(st['qid']);continue
        need(1<=len(nodes)<=8,'unexpected original graph size')
        packet=dict(qid=st['qid'],dataset=st['dataset'],snapshot_id=sid,payload={k:p[k] for k in ('question','graph','visible_evidence')})
        old=legacy.get(sid); old=old if old and old['qid']==st['qid'] and old['dataset']==st['dataset'] and old['payload']==packet['payload'] else None
        shard=existing.get(sid,{})
        for n in nodes:
            i=n['id'];key='local_'+sid+'_'+i; payload=step.payload(packet,i)
            put(key,dict(kind='terminal_fallback_local13',qid=st['qid'],dataset=st['dataset'],snapshot_id=sid,node_id=i,packet=packet,payload=payload,prompt=step.LOCAL,max_tokens=2048,temperature=.7))
            c=old['calls'].get('local_'+i+'_0') if old else None
            if c is not None:
                sr.parse_call('local_'+i,c,step.LOCAL,payload,step,legacy=True); v={'record':c,'legacy':True,'source':'original_legacy'}
            elif i in shard:
                c=shard[i];sr.parse_call('local_'+i,c,step.LOCAL,payload,step);v={'record':c,'legacy':False,'source':'fixed_rollout'}
            else:continue
            need(key not in reused or reused[key]==v,'reuse collision');reused[key]=v
    return tasks,reused,sorted(missing_graph)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--live',action='store_true');ap.add_argument('--max-new-calls',type=int,default=0);a=ap.parse_args();root=a.root.resolve()
    fix=bl.read(root/bl.FIXED);need(fix['status']=='FIXED_ROLLOUT_DEVELOPMENT_PASS' and not any(fix['fallback']['pending_calls'].values()),'fixed rollout not ready');hashes={bl.FIXED:bl.sha(root/bl.FIXED)}
    def load(rel,expected=None,lines=False):
        p=root/rel;h=bl.sha(p);need(expected is None or h==expected,'source mismatch '+rel);hashes[rel]=h;return bl.rows(p) if lines else bl.read(p)
    src=fix['config']['source_sha256'];u=load(bl.UNIFIED,src[bl.UNIFIED]);s=load(bl.STATE,src[bl.STATE]);need(u['complete'] and s['complete'],'incomplete source')
    need(len(u['records'])==60 and all(sum(r['dataset']==ds for r in u['records'])==30 for ds in DS),'cohort changed')
    states=load(str(Path(bl.STATE).parent/'public_states.jsonl'),s['output_sha256']['public_states.jsonl'],True)
    raw=sr.collector.setup(root);step=ef.load_step09(root);uc=u['config'];need(uc['answer_prompt']==raw.ANSWER and uc['limits']==raw.LIMITS,'answer protocol mismatch')
    for rel,h in uc['dependencies'].items():need(bl.sha(root/rel)==h,'dependency changed '+rel);hashes[rel]=h
    for rel,h in src.items():
        if rel.endswith('.py'):need(bl.sha(root/rel)==h,'source script changed '+rel);hashes[rel]=h
    legacy,lh=ef.legacy_jobs(root,step);hashes.update(lh)
    base=Path(bl.FIXED).parents[2]/'fallback_draws';existing={}
    for st in states:
        if not st['fallback_required'] or st['remaining_budget']!=0 or not st['public_payload']['graph']['nodes']:continue
        sid=st['snapshot_id'];p=st['public_payload'];packet=dict(qid=st['qid'],dataset=st['dataset'],snapshot_id=sid,payload={k:p[k] for k in ('question','graph','visible_evidence')});rel=str(base/(sid+'.json'))
        if (root/rel).exists():
            z=load(rel);need(z['plan_sha256']==core.digest(packet),'fallback plan mismatch');existing[sid]=z['calls']
    tasks,reused,missing_graph=plan(u['records'],states,legacy,existing,raw,step)
    # Current unified report has no zero-round answer; explicit support for existing
    # answers is intentionally blocked until its provenance can be checked separately.
    need(not any(t['kind']=='initial_answer' and k in reused for k,t in tasks.items()),'unexpected existing initial answer')
    pending=[k for k in tasks if k not in reused];need(sum(tasks[k]['kind']=='initial_answer' for k in pending)==59,'initial answer count changed')
    new_sids={tasks[k]['snapshot_id'] for k in pending if tasks[k]['kind']=='terminal_fallback_local13'};need(len(new_sids)==4,'terminal gap count changed')
    cfg=dict(version='a3c-budget-stop-cache-1205-v1',source_sha256=hashes,script_sha256=bl.sha(Path(__file__)),helpers={Path(x.__file__).name:bl.sha(Path(x.__file__)) for x in (bl,sr,ef,core)},plan_sha256=core.digest(tasks),model=uc['online_model'],revision=uc['online_revision'],base_url=uc['base_url'])
    out=root/'advanced_v1/A3-C/budget_stop_cache_1205_v1'/core.digest(cfg)[:16];done={}
    def check(k,c):
        t=tasks[k];p=t['payload'];need(c['input']==p and c['served_model']==uc['online_model'],'record identity/model mismatch')
        if t['kind']=='initial_answer':
            need(c['prompt_sha256']==raw.pilot.digest(raw.ref.messages(raw.ANSWER,p)),'answer prompt mismatch')
            if c['status']=='ok':need(c['result']==raw.r2.parse_answer(c['raw_reply'],p),'answer parse drift')
        else:sr.parse_call('local_'+t['node_id'],c,t['prompt'],p,step)
    def restore():
        for k in pending:
            f=out/'records'/(k+'.json')
            if f.exists():
                z=bl.read(f);need(z['task_sha256']==core.digest(tasks[k]),'checkpoint task mismatch');check(k,z['record']);done[k]=z['record'];need(z['record']['status'] not in ('transport_error','model_mismatch'),'stored transport failure; inspect')
    def counts():
        return {ds:{kind:sum(tasks[k]['dataset']==ds and tasks[k]['kind']==kind and k not in done for k in pending) for kind in ('initial_answer','terminal_fallback_local13')} for ds in DS}
    restore();print(__import__('json').dumps(dict(status='BUDGET_STOP_CACHE_PREFLIGHT_PASS',pending_calls=counts(),total_pending=len(pending)-len(done),api_calls=0,output=str(out)),indent=2),flush=True)
    if not a.live:return
    need(a.max_new_calls>0 and len(pending)-len(done)<=a.max_new_calls,'cap below planned calls; no calls started')
    base_url,model,rev,key=(os.environ.get(k,'').strip() for k in ('MARL_BASE_URL','MARL_MODEL','MARL_MODEL_REVISION','MARL_API_KEY'))
    need(key and (base_url,model,rev)==(uc['base_url'],uc['online_model'],uc['online_revision']) and base_url.rstrip('/')==ef.ENDPOINT and model==rev==ef.MODEL,'frozen API configuration mismatch')
    out.mkdir(parents=True,exist_ok=True);new=0
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);restore();cp=out/'config.json'
        if cp.exists():need(bl.read(cp)==cfg,'config mismatch')
        else:core.atomic(cp,cfg)
        need(len(pending)-len(done)<=a.max_new_calls,'cap exceeded')
        try:
            for k in pending:
                if k in done:continue
                t=tasks[k];p=t['payload'];cache=out/'cache';cache.mkdir(exist_ok=True)
                if t['kind']=='initial_answer':
                    c=raw.pilot.StructuredClient(cache/(k+'.sqlite'),base_url,model,rev,key,max_tokens=t['max_tokens'])
                    try:v=raw.text_call(c,raw.ANSWER,p,model,lambda x:raw.r2.parse_answer(x,p),'result')
                    finally:c.close()
                else:
                    c=step.SamplingClient(cache/(k+'.sqlite'),base_url,model,rev,key,max_tokens=2048,temperature=.7)
                    try:v=ef.h.call(c,model,step.LOCAL,p,lambda x:step.valid(x,'local',p))
                    finally:c.close()
                new+=1;done[k]=v;core.atomic(out/'records'/(k+'.json'),dict(task_sha256=core.digest(t),record=v));need(v['status'] not in ('transport_error','model_mismatch'),'transport/model failure saved; inspect');check(k,v)
        finally:
            # Preserve all call statuses and actual costs, never fabricate unknown usage.
            need(all(bl.sha(root/r)==h for r,h in hashes.items()),'source changed')
            vals={k:(reused[k]['record'] if k in reused else done[k]) for k in tasks if k in reused or k in done}
            by={ds:{kind:dict(planned=sum(t['dataset']==ds and t['kind']==kind for t in tasks.values()),ready=sum(tasks[k]['dataset']==ds and tasks[k]['kind']==kind and v['status']=='ok' for k,v in vals.items()),new_logical_calls=sum(tasks[k]['dataset']==ds and tasks[k]['kind']==kind for k in done),new_reported_tokens=sum(bl.usage(v) or 0 for k,v in done.items() if tasks[k]['dataset']==ds and tasks[k]['kind']==kind),missing_usage=sum(bl.usage(v) is None for k,v in vals.items() if tasks[k]['dataset']==ds and tasks[k]['kind']==kind),statuses=dict(collections.Counter(v['status'] for k,v in vals.items() if tasks[k]['dataset']==ds and tasks[k]['kind']==kind))) for kind in ('initial_answer','terminal_fallback_local13')} for ds in DS}
            core.atomic(out/'initial_answers.json',{tasks[k]['qid']:v for k,v in vals.items() if tasks[k]['kind']=='initial_answer'})
            local={}
            for k,v in vals.items():
                t=tasks[k]
                if t['kind']=='terminal_fallback_local13':local.setdefault(t['snapshot_id'],{})[t['node_id']]=dict(record=v,legacy=reused.get(k,{}).get('legacy',False))
            core.atomic(out/'terminal_fallback_draws.json',local)
            complete=len(vals)==len(tasks);ready=complete and all(v['status']=='ok' and bl.usage(v) is not None for v in vals.values())
            rep=dict(status='BUDGET_STOP_CACHE_COMPLETE' if ready else 'BUDGET_STOP_CACHE_INCOMPLETE_OR_INVALID',complete=complete,cache_ready=ready,hard_budget_ready=False,api_calls_this_run=new,summary=by,pending_calls=counts(),original_graph_unavailable_qids=missing_graph,config=cfg,output_sha256={n:bl.sha(out/n) for n in ('initial_answers.json','terminal_fallback_draws.json')},notes=['Only zero-round abstention-capable answers and original terminal local draws. Existing branches, model weights and reports unchanged.','No forced answering, cost estimator, budget reservation or policy evaluation. No hard budget claim.'])
            core.atomic(out/'report.json',rep);print(__import__('json').dumps({k:v for k,v in rep.items() if k!='config'},indent=2));print('REPORT:',out/'report.json')
if __name__=='__main__':main()
