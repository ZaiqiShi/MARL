#!/usr/bin/env python3
"""A2-T v3: dynamic ID schema, one protocol-only retry, train-only 100-action pilot.
Requires unchanged v2 and its dependencies. Never reuses v2 match responses.
Default read-only preflight; --live --pilot or --live --full with an explicit call cap.
"""
import argparse, collections, fcntl, json, os, math, copy
from pathlib import Path
import torch
import a2t_action_features_1205_v2 as v2

core=v2.core; h=v2.h; need=v2.need; ef=v2.ef
VERSION='advanced-a2t-action-features-1205-v3'
PILOT_SEED=42; PILOT_N=100
# A development QA target, not a statistical or publication standard.
FIELD_LIMIT=0.01
OLD_REPORT='advanced_v1/A2-T/action_features_1205_v2/af1227a75d0fa590/report.json'
BASE_PROMPT=v2.PROMPT.split('Return JSON only,')[0].strip()
RULES='''Return exactly one JSON object and no commentary. The output skeleton below is generated for THIS request; copy its keys, row IDs and row counts exactly, including empty arrays. Replace each null with 1, 0 or null according to the preceding definitions. The skeleton's nulls are placeholders, not default answers. Evaluate every requested check independently. Do not force a known answer. Use only the supplied public candidate document IDs in doc_ids, without duplicates. A row with any positive check requires at least one such ID; a row without positive checks must have an empty doc_ids array. Never add a fact or slot. If slots is empty, return [].'''
RETRY='''This is the single protocol-repair attempt. Independently redo the same checks using the unchanged public input; the previous output was structurally invalid. Before returning, verify the exact keys, IDs, counts, types and candidate IDs. Do not change the uncertainty criteria or force a positive/negative answer.'''


def groups(p):
    return [('facts',[f['fact_id'] for f in p['facts']],v2.FACT),('slots',p['bridge_slot_ids'],v2.SLOT)]


def prompt(p,attempt):
    template={g:[dict(id=i,**{n:None for n in names},doc_ids=[]) for i in ids] for g,ids,names in groups(p)}
    return BASE_PROMPT+'\n'+RULES+'\n'+(RETRY+'\n' if attempt==2 else '')+'Exact output skeleton:\n'+h.canonical(template)


def parse(x,p):
    """Keep valid expected fields, mask invalid fields, distinguish abstention.
    Extra rows are never added to the graph. Any protocol defect triggers retry.
    """
    allowed={d['doc_id'] for d in p['candidate']['documents']}
    out={'errors':[],'field_status':{}};err=out['errors']
    if not isinstance(x,dict):err.append(['*','*','*','invalid_root']);x={}
    if set(x)!={'facts','slots'}:err.append(['*','*','*','root_keys'])
    for g,ids,names in groups(p):
        rr=x.get(g);out[g]={};out['field_status'][g]={}
        if not isinstance(rr,list):err.append([g,'*','*','missing_or_invalid_array']);rr=[]
        for row in rr:
            if not isinstance(row,dict) or row.get('id') not in ids:err.append([g,'*','*','unexpected_id'])
        for i in ids:
            hits=[r for r in rr if isinstance(r,dict) and r.get('id')==i]
            vals={};stat={};out[g][i]=vals;out['field_status'][g][i]=stat
            if len(hits)!=1:
                reason='missing_id' if not hits else 'duplicate_id'
                for n in names:vals[n]=None;stat[n]=reason;err.append([g,i,n,reason])
                continue
            r=hits[0];expected={'id','doc_ids',*names}
            if set(r)!=expected:err.append([g,i,'*','row_keys'])
            ds=r.get('doc_ids');valid_docs=isinstance(ds,list) and all(type(d)==str and d in allowed for d in ds) and len(ds)==len(set(ds))
            any_positive=any(type(r.get(n))==int and r[n]==1 for n in names)
            if not valid_docs or (any_positive and not ds) or (not any_positive and ds):err.append([g,i,'doc_ids','invalid_doc_ids'])
            for n in names:
                z=r.get(n)
                if n not in r:st='missing_field';z=None
                elif z is None:st='explicit_null'
                elif type(z)!=int or z not in (0,1):st='invalid_value';z=None
                elif z==1 and (not valid_docs or not ds):st='invalid_positive_doc_ids';z=None
                else:st='positive' if z==1 else 'negative'
                if st not in ('positive','negative','explicit_null'):err.append([g,i,n,st])
                vals[n]=z;stat[n]=st
    return out


def strict_json(s):
    def pairs(xs):
        d={}
        for k,v in xs:
            if k in d:raise ValueError('duplicate JSON key: '+k)
            d[k]=v
        return d
    def invalid_constant(s):raise ValueError('invalid JSON constant: '+s)
    return json.loads(s,object_pairs_hook=pairs,parse_constant=invalid_constant)


def checks(c,p):
    if c['status']=='ok':
        try:return parse(strict_json(c['raw_reply']),p)
        except (ValueError,TypeError):pass
    z=parse({},p);reason='invalid_json' if c['status']=='ok' else c['status']
    for g,ids,names in groups(p):
        for i in ids:
            for n in names:z['field_status'][g][i][n]=reason
    z['errors']=[['*','*','*',reason]]
    return z


def stratum(p):return (p['dataset'],str(p['round']),bool(p['payload']['bridge_slot_ids']))


def rank(*x):return core.digest([PILOT_SEED,*x])


def select_pilot(plans,n=PILOT_N):
    """Proportional allocation with at least one per observed stratum.
    Within each stratum prefer new qids (globally), hash tie-break. No labels.
    """
    bins=collections.defaultdict(list)
    for p in plans:
        if p['split']=='train':bins[stratum(p)].append(p)
    total=sum(map(len,bins.values()));need(total>=n>=len(bins)>0,'pilot allocation impossible')
    ideal={s:n*len(xs)/total for s,xs in bins.items()}
    quota={s:1 for s in bins}
    while sum(quota.values())<n:
        s=max((s for s in bins if quota[s]<len(bins[s])),key=lambda s:(ideal[s]-quota[s],rank(s)))
        quota[s]+=1
    used=set();selected=[]
    # Cycle strata, so large strata cannot monopolize distinct questions.
    pools={s:sorted(xs,key=lambda p:rank(v2.key(p))) for s,xs in bins.items()}
    for _ in range(max(quota.values())):
        for s in sorted(bins,key=lambda s:rank(s)):
            if quota[s]<=0:continue
            pool=pools[s];j=next((j for j,p in enumerate(pool) if p['qid'] not in used),0)
            p=pool.pop(j);selected.append(v2.key(p));used.add(p['qid']);quota[s]-=1
    need(len(selected)==n and len(set(selected))==n,'pilot selection invalid')
    return selected


def terminal(r):
    a=r['attempts'];c=a[-1];z=r['checks']
    if c['status'] in ('transport_error','model_mismatch'):return False
    return not z['errors'] or len(a)==2


def verify_record(r,p):
    need(r['action_id']==v2.key(p) and r['plan_sha256']==core.digest(p),'resume plan mismatch')
    aa=r['attempts'];need(1<=len(aa)<=2,'attempt count invalid')
    for j,c in enumerate(aa,1):
        expected=h.digest([{'role':'system','content':prompt(p['payload'],j)},{'role':'user','content':h.canonical(p['payload'])}])
        need(c['input']==p['payload'] and c['prompt_sha256']==expected,'resume request mismatch')
        if j==1 and len(aa)==2:need(c['status'] not in ('transport_error','model_mismatch') and bool(checks(c,p['payload'])['errors']),'unjustified retry')
    need(r['call']==aa[-1] and r['checks']==checks(aa[-1],p['payload']),'resume parse mismatch')
    need(aa[-1]['status'] not in ('transport_error','model_mismatch'),'stored transport/model failure; inspect before resume')


def field_stats(z):
    return collections.Counter(v for gr in z['field_status'].values() for row in gr.values() for v in row.values())


def summarize(plans,records,keys):
    ids=set(keys);out=collections.Counter();first=collections.Counter();final=collections.Counter();err=collections.Counter();first_err=collections.Counter();status=collections.Counter();by=collections.defaultdict(collections.Counter);detail=collections.defaultdict(collections.Counter)
    for p in plans:
        i=v2.key(p)
        if i not in ids or i not in records:continue
        r=records[i];aa=r['attempts'];out['attempted_actions']+=1;out['logical_attempts']+=len(aa);out['retries']+=len(aa)-1
        z0=checks(aa[0],p['payload']);first.update(field_stats(z0));first_err.update(e[-1] for e in z0['errors']);out['first_error_actions']+=bool(z0['errors'])
        for c in aa:
            status[c['status']]+=1;t=(c.get('usage') or {}).get('total_tokens');out['cache_hits']+=bool(c.get('cache_hit'))
            if type(t)!=int or t<0:out['missing_usage_calls']+=1
            else:
                out['reported_tokens']+=t
                if not c.get('cache_hit'):out['uncached_reported_tokens']+=t
        if not terminal(r):continue
        z=r['checks'];s=field_stats(z);final.update(s);err.update(e[-1] for e in z['errors']);out['completed_actions']+=1;out['final_error_actions']+=bool(z['errors']);by['|'.join(map(str,stratum(p)))].update(s)
        for g,ii in z['field_status'].items():
            for row in ii.values():
                for nm,st in row.items():detail[g+'/'+nm][st]+=1
    fields=sum(final.values());bad=fields-sum(final[k] for k in ('positive','negative','explicit_null'))
    return dict(planned_actions=len(ids),**{k:out[k] for k in ('attempted_actions','completed_actions','logical_attempts','retries','first_error_actions','final_error_actions','reported_tokens','uncached_reported_tokens','missing_usage_calls','cache_hits')},first_field_status=dict(first),final_field_status=dict(final),first_parse_errors=dict(first_err),final_parse_errors=dict(err),call_status_counts=dict(status),total_fields=fields,invalid_required_fields=bad,invalid_required_field_rate=bad/fields if fields else None,known_rate=(final['positive']+final['negative'])/fields if fields else None,explicit_null_rate=final['explicit_null']/fields if fields else None,by_stratum={k:dict(v) for k,v in sorted(by.items())},by_check={k:dict(v) for k,v in sorted(detail.items())})


def pilot_gate(s):
    # No known-rate target. Extra rows are protocol errors even when ignored.
    return (s['completed_actions']==PILOT_N and s['missing_usage_calls']==0 and s['invalid_required_field_rate'] is not None and s['invalid_required_field_rate']<FIELD_LIMIT and s['final_error_actions']/PILOT_N<=0.01)


def config_for(root):
    cfg,plans,features,post,bg,step=v2.load(root)
    pilot=select_pilot(plans)
    old=root/OLD_REPORT;prior=None
    if old.exists():
        s=core.read(old)['summary'];prior=dict(report=OLD_REPORT,sha256=core.sha(old),logical_attempts=s['logical_attempts'],reported_tokens=s['reported_tokens'],uncached_reported_tokens=s['uncached_reported_tokens'],missing_usage_calls=s['missing_usage_calls'])
    cfg.update(version=VERSION,script_sha256=core.sha(Path(__file__)),v2_sha256=core.sha(Path(v2.__file__)),prompt=BASE_PROMPT,prompt_rules=RULES,retry_prompt=RETRY,retry_policy='one retry only for protocol failure; no retry for null alone; final attempt chosen without label access; transport/model failure halts',pilot_seed=PILOT_SEED,pilot_size=PILOT_N,pilot_ids=pilot,pilot_gate=dict(required_field_error_rate_lt=FIELD_LIMIT,final_error_action_rate_le=0.01,missing_usage_calls=0),prior_v2_cost=prior)
    cfg['public_prompt_hashes_sha256']=core.digest({v2.key(p):[h.digest(prompt(p['payload'],j)) for j in (1,2)] for p in plans})
    return cfg,plans,features,post,bg,step


def export(out,plans,records,features,post,bg):
    hashes={}
    for seed in v2.a1.SEEDS:
        dst=out/f'seed_{seed}'/'online_action_features.jsonl';dst.parent.mkdir(exist_ok=True);rows=[]
        for p in plans:
            i=v2.key(p);sid=p['before_snapshot_id'];r=records[i]
            rows.append(dict(**{k:p[k] for k in ('qid','split','dataset','stage','round','agent','before_snapshot_id')},action_id=i,seed=seed,public_match_status=r['call']['status'],**v2.vectors(p,features[sid],post[seed][sid],bg[i],r['checks'])))
        ef.atomic_lines(dst,rows);hashes[str(dst.relative_to(out))]=core.sha(dst)
    return hashes


def self_test():
    v2.self_test()
    p=dict(question='q',candidate={'documents':[{'doc_id':'d1','title':'Title'}]},facts=[{'fact_id':'f02'},{'fact_id':'f03'}],bridge_slot_ids=[])
    x={'facts':[{'id':i,'entity_match':None,'relation_match':0,'doc_ids':[]} for i in ('f02','f03')],'slots':[]}
    assert 'f01' not in prompt(p,1) and 'e01' not in prompt(p,1) and '"slots":[]' in prompt(p,1) and prompt(p,1)!=prompt(p,2)
    z=parse(x,p);assert not z['errors'] and field_stats(z)=={'explicit_null':2,'negative':2}
    bad=copy.deepcopy(x);bad['slots']=[{'id':'e01','possible_slot_value':None,'doc_ids':[]}];bad['facts'].pop();z=parse(bad,p);assert field_stats(z)['missing_id']==2 and any(e[-1]=='unexpected_id' for e in z['errors'])
    bad=copy.deepcopy(x);bad['facts'][0].update(entity_match=1,doc_ids=['invented']);z=parse(bad,p);assert z['facts']['f02']['entity_match'] is None and field_stats(z)['invalid_positive_doc_ids']==1
    bad=copy.deepcopy(x);bad['facts'][0]['entity_match']=True;assert field_stats(parse(bad,p))['invalid_value']==1
    bad=copy.deepcopy(x);bad['facts'].append(bad['facts'][0]);assert field_stats(parse(bad,p))['duplicate_id']==2
    try:strict_json('{"a":1,"a":2}')
    except ValueError:pass
    else:raise AssertionError('duplicate JSON accepted')
    ps=[dict(qid=f'q{i//2}',stage=str(i),split='train' if i<120 else 'val',dataset=['hotpotqa','musique'][i%2],round=i%3,payload={'bridge_slot_ids':['x'] if i%4<2 else []}) for i in range(140)]
    sel=select_pilot(ps);assert len(sel)==100 and sel==select_pilot(list(reversed(ps))) and set(sel)<={v2.key(p) for p in ps if p['split']=='train'}
    assert {stratum(p) for p in ps if v2.key(p) in sel}=={stratum(p) for p in ps if p['split']=='train'}
    pp=dict(ps[0],payload=p);c={'status':'ok','raw_reply':h.canonical(x),'input':p,'prompt_sha256':h.digest([{'role':'system','content':prompt(p,1)},{'role':'user','content':h.canonical(p)}]),'usage':{'total_tokens':10},'cache_hit':False}
    r=dict(action_id=v2.key(pp),plan_sha256=core.digest(pp),attempts=[c],call=c,checks=checks(c,p));verify_record(r,pp);assert terminal(r);s=summarize([pp],{v2.key(pp):r},[v2.key(pp)]);assert s['known_rate']==.5 and s['invalid_required_fields']==0 and s['logical_attempts']==1 and s['reported_tokens']==10
    c0=dict(c,raw_reply=h.canonical(bad));r.update(attempts=[c0],call=c0,checks=checks(c0,p));assert not terminal(r);c2=dict(c,prompt_sha256=h.digest([{'role':'system','content':prompt(p,2)},{'role':'user','content':h.canonical(p)}]));r.update(attempts=[c0,c2],call=c2,checks=checks(c2,p));verify_record(r,pp);assert terminal(r);s=summarize([pp],{v2.key(pp):r},[v2.key(pp)]);assert s['retries']==1 and s['first_error_actions']==1 and s['final_error_actions']==0 and s['reported_tokens']==20
    print('V3 SELF-TEST PASS: dynamic IDs, K=0, abstention, missing/extra/duplicate ID, invalid positive citation, bool rejection, strict JSON, deterministic train-only stratification, one-retry replay, cost accounting (synthetic; 0 API)')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');ap.add_argument('--live',action='store_true');mode=ap.add_mutually_exclusive_group();mode.add_argument('--pilot',action='store_true');mode.add_argument('--full',action='store_true');ap.add_argument('--split',choices=['train','val'],default='train');ap.add_argument('--max-new-calls',type=int,default=0);a=ap.parse_args();torch.set_num_threads(1)
    if a.self_test:self_test();return
    root=a.root.resolve();cfg,plans,features,post,bg,step=config_for(root);out=root/'advanced_v1/A2-T/action_features_1205_v3'/core.digest(cfg)[:16];ix={v2.key(p):p for p in plans};pilot=cfg['pilot_ids'];pc=collections.Counter('|'.join(map(str,stratum(ix[i]))) for i in pilot)
    print(json.dumps(dict(status='V3_ACTION_PREFLIGHT_PASS',planned_actions=len(plans),pilot_actions=len(pilot),pilot_unique_qids=len({ix[i]['qid'] for i in pilot}),pilot_strata=dict(pc),pilot_max_logical_calls=2*len(pilot),prior_v2_cost=cfg['prior_v2_cost'],api_calls=0,output=str(out)),indent=2),flush=True)
    if not a.live:return
    need(a.pilot or a.full,'choose --pilot or --full');need(not a.pilot or a.split=='train','pilot is train only');need(a.max_new_calls>0,'explicit positive call budget required');need(os.environ.get('MARL_BASE_URL','').rstrip('/')==v2.ENDPOINT and os.environ.get('MARL_API_KEY'),'configure MARL API environment')
    out.mkdir(parents=True,exist_ok=True);sh=out/'actions';sh.mkdir(exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';core.atomic(cp,cfg) if not cp.exists() else need(core.read(cp)==cfg,'config mismatch')
        records={};n=0
        for path in sh.glob('*.json'):
            i=path.stem;need(i in ix,'unexpected stored action');r=core.read(path);verify_record(r,ix[i]);records[i]=r
        if a.full:need(pilot_gate(summarize(plans,records,pilot)),'pilot gate not passed; inspect report before full run')
        if a.split=='val':need(all(i in records and terminal(records[i]) for i,p in ix.items() if p['split']=='train'),'finish train first')
        todo=pilot if a.pilot else [i for i,p in ix.items() if p['split']==a.split]
        def report():
            ps=summarize(plans,records,pilot);ss=summarize(plans,records,ix);splits={s:summarize(plans,records,[i for i,p in ix.items() if p['split']==s]) for s in ('train','val')};complete=ss['completed_actions']==len(plans);outputs=export(out,plans,records,features,post,bg) if complete else {};ss.update(new_calls_this_run=n,seed_exports=len(outputs),by_split={k:v['completed_actions'] for k,v in splits.items()});gate=pilot_gate(ps);d=dict(config=cfg,summary=ss,pilot=ps,pilot_gate_pass=gate,split_diagnostics=splits,complete=complete,output_sha256=outputs,notes=['Prior v2 calls are development costs only; no v2 match values reused.','Final attempt only; valid expected fields retained, malformed fields masked.','All calls, including repairs, accounted. No future feedback or labels in prompt. No model training.']);core.atomic(out/'report.json',d);print(json.dumps(dict(summary=ss,pilot=ps,pilot_gate_pass=gate),indent=2),flush=True);print('PILOT_COMPLETE:',ps['completed_actions']==PILOT_N,'PILOT_GATE_PASS:',gate,'COMPLETE:',complete,flush=True);print('REPORT:',out/'report.json',flush=True)
        try:
            for i in todo:
                p=ix[i]
                while i not in records or not terminal(records[i]):
                    if n>=a.max_new_calls:break
                    old=records.get(i);aa=[] if old is None else old['attempts'];j=len(aa)+1;need(j<=2,'retry limit');client=step.SamplingClient(out/'matching.sqlite',v2.ENDPOINT,v2.MODEL,v2.MODEL,os.environ['MARL_API_KEY'],max_tokens=4096,temperature=0)
                    try:c=h.call(client,v2.MODEL,prompt(p['payload'],j),p['payload'],lambda x:parse(x,p['payload']))
                    finally:client.close()
                    z=checks(c,p['payload']);r=dict(plan_sha256=core.digest(p),action_id=i,attempts=[*aa,c],call=c,checks=z);core.atomic(sh/(i+'.json'),r);records[i]=r;n+=1
                    print(p['split'],p['dataset'],p['qid'],p['stage'],'attempt',j,c['status'],'errors',len(z['errors']),flush=True)
                    need(c['status'] not in ('transport_error','model_mismatch'),'transport/model failure saved; stop')
                if n>=a.max_new_calls:break
        finally:
            v2.validate_hashes(root,cfg['source_sha256']);report()

if __name__=='__main__':main()
