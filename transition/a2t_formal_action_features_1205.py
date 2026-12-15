#!/usr/bin/env python3
'''Formal train250/val200 A2-T public candidate matching. Default zero-API plan.
Only current public payload, frozen OOF/val posterior and train-only lexical fit.
Exact historical request reuse. Protocol retry unchanged; transport failure separate.
'''
import argparse, collections, fcntl, json, os, time, uuid
from pathlib import Path
import torch
import a2t_action_features_1205_v4 as v4
import a0d_formal_labels_resume_1205 as resume
v3=v4.v3;v2=v3.v2;core=v2.core;h=v3.h;ef=v3.ef;need=core.need
VERSION='formal-a2t-action-features-1205-v1'
A1='advanced_v1/A1-U/formal_fit_1205_v1/04a6d05de962f953'
FR='advanced_v1/A1-U/formal_features_1205_v1/bf6188805f1eb9e0/report.json'
ER='advanced_v1/A0-D/formal_events_1205_v1/9b7556cb85a3f1be/report.json'
OLD='advanced_v1/A2-T/action_features_1205_v4/6cd09a983ae8bb78/report.json'
REF='advanced_v1/A3-C/action_refresh_1205_v1/202bc8927aaaffd4/report.json'
SEEDS=(42,43,44)
IDENTITY=('qid','split','dataset','stage','round','agent','before_snapshot_id')

def index(rr,key):
    out={}
    for r in rr:
        k=key(r);need(k not in out,'duplicate identity '+str(k));out[k]=r
    return out

def filter_tag(c):
    tag=(c.get('transport_detail') or {}).get('provider_code','').lower()
    return c['status']=='transport_error' and ('datainspectionfailed' in tag.replace('_','').replace('-','') or 'contentfilter' in tag.replace('_','').replace('-',''))

def public_plan(a,p,f):
    need(all(a[k]==f[k] for k in ('qid','dataset','split')) and a['before_snapshot_id']==f['snapshot_id'],'state identity')
    need(set(p)=={'question','facts','slots','bridge_slot_ids','visible_evidence'},'unexpected public snapshot fields')
    need(f['fact_order']==[x['fact_id'] for x in p['facts']] and f['bridge_order']==p['bridge_slot_ids'],'graph order')
    need(set(a['candidate'])=={'agent_id','documents'} and a['candidate']['agent_id']==a['agent'] and all(set(d)=={'doc_id','title'} for d in a['candidate']['documents']),'candidate visibility')
    need(all(set(u)=={'unit_id','title','text'} for u in p['visible_evidence']) and all(set(z)=={'agent_id','query','status'} for z in a['previous_communication']),'public evidence/history')
    need(a['remaining_budget']==3-a['round'] and len(a['previous_communication'])==a['round']-1 and a['agent'] in a['legal_agents'] and a['agent'] not in [z['agent_id'] for z in a['previous_communication']],'action legality')
    return dict(**{k:a[k] for k in (*IDENTITY,'before_stage')},payload={**p,**{k:a[k] for k in ('query','candidate','remaining_budget','previous_communication')}})

def verify_record(r,p):
    aa=r['attempts'];need(r['action_id']==v2.key(p) and r['plan_sha256']==core.digest(p) and 1<=len(aa)<=2,'record identity')
    if filter_tag(aa[-1]):
        for j,c in enumerate(aa,1):
            need(c['input']==p['payload'] and c['prompt_sha256']==h.digest([{'role':'system','content':v3.prompt(p['payload'],j)},{'role':'user','content':h.canonical(p['payload'])}]),'filtered request mismatch')
            if j<len(aa):need(c['status'] not in ('transport_error','model_mismatch') and bool(v3.checks(c,p['payload'])['errors']),'invalid retry')
        need(r['call']==aa[-1] and r['checks']==v3.checks(aa[-1],p['payload']),'filtered parse mismatch')
    else:v3.verify_record(r,p)
    for c in aa:
        if c['status'] not in ('transport_error','model_mismatch'):need(c.get('served_model')==v2.MODEL,'served model mismatch')

def terminal(r):return filter_tag(r['call']) or v3.terminal(r)

def make_record(p,aa):return dict(action_id=v2.key(p),plan_sha256=core.digest(p),attempts=aa,call=aa[-1],checks=v3.checks(aa[-1],p['payload']))

def load(root):
    hashes={}
    def checked(path,expected=None):
        sha=core.sha(path);need(expected is None or sha==expected,'source hash mismatch '+str(path));hashes[str(path.relative_to(root))]=sha;return path
    def read_export(rp,report,name):return core.rows(checked(rp.parent/name,report['output_sha256'][name]))
    fr=checked(root/FR);er=checked(root/ER);frep=core.read(fr);erep=core.read(er)
    need(frep['status']=='FORMAL_A1_FEATURES_COMPLETE' and frep['complete'] and erep['status']=='FORMAL_EVENTS_COMPLETE','incomplete data')
    features=index(read_export(fr,frep,'online_features.jsonl'),lambda r:r['snapshot_id']);fp=index(read_export(fr,frep,'feature_plans.jsonl'),lambda r:r['snapshot_id']);need(set(features)==set(fp) and len(fp)==1990,'feature cohort')
    ready={k:v for k,v in features.items() if v['status']=='feature_ready'};need(len(ready)==1985,'ready coverage')
    ev=index(read_export(er,erep,'offline_events.jsonl'),lambda r:(r['qid'],r['stage']));need(len(ev)==6683,'event cohort')
    actions={};source_qids={}
    for rel,sha in erep['config']['sources'].items():
        rp=checked(root/rel,sha);rep=core.read(rp);sp='train' if rep['status']=='FORMAL_SILVER_LABELS_COMPLETE' else 'val' if rep['status']=='FORMAL_VAL_SILVER_LABELS_COMPLETE' else None;need(sp is not None,'source split')
        for r in read_export(rp,rep,'actions.jsonl'):
            need(r['split']==sp and source_qids.get(r['qid'],sp)==sp,'split mismatch')
            source_qids[r['qid']]=sp;k=(r['qid'],r['stage']);need(k not in actions,'duplicate action');actions[k]=r
    need(len(actions)==8003,'valid action coverage')
    plans=[];excluded=[];groups=collections.defaultdict(set)
    for key,e in ev.items():
        a=actions[key];need(all(a[k]==e[k] for k in IDENTITY),'event identity')
        sid=a['before_snapshot_id'];need(sid in fp,'missing joint state')
        if sid not in ready:excluded.append(dict(**{k:a[k] for k in IDENTITY},reason='before_feature_unavailable'));continue
        p=public_plan(a,fp[sid]['public_payload'],ready[sid]);plans.append(p);groups[a['qid'],a['before_stage']].add(a['query'])
    need(all(len(x)==1 for x in groups.values()),'non-common query')
    plans.sort(key=lambda p:(p['split']!='train',p['dataset'],p['qid'],p['stage']));ix=index(plans,v2.key)
    # Check stored A1 manifests, exact input identity and qid-level OOF membership.
    af=root/A1;fit=core.read(checked(af/'fit_report.json'));oof=core.read(checked(af/'oof_report.json'));cfg=core.read(checked(af/'config.json'))
    need(fit['status']=='FORMAL_A1_TRAIN_COMPLETE' and oof['status']=='FORMAL_A1_TRAIN_ONLY_OOF_COMPLETE' and fit['config']==cfg==oof['config'] and af.name==core.digest(cfg)[:16] and cfg['policy']=='primary_dev','A1 source mismatch')
    v2.validate_hashes(root,cfg['source_sha256']);hashes.update(cfg['source_sha256'])
    trainq={f['qid'] for f in ready.values() if f['split']=='train'};valq={f['qid'] for f in ready.values() if f['split']=='val'};need(not trainq&valq,'split leakage')
    post={}
    for seed in SEEDS:
        t=af/'oof'/f'seed_{seed}';v=af/'joint19'/f'seed_{seed}'
        for folder in (t,v):
            man=core.read(checked(folder/'done.json'))
            for k,sha in man.items():checked(folder/k,sha)
        folds=core.read(t/'folds.json');need(len(folds)==5,'fold count');hold={}
        for f in folds:
            tr=set(f['fit_qids']);he=set(f['heldout_qids']);need(not tr&he and tr|he==trainq and not set(f['inner_selection_qids'])&he and not set(f['inner_fit_qids'])&he,'OOF leakage')
            for q in he:need(q not in hold,'duplicate heldout qid');hold[q]=f['fold']
        need(set(hold)==trainq,'OOF qid coverage')
        tt=core.rows(t/'oof_predictions.jsonl');vv=core.rows(v/'validation_predictions.jsonl');need(len(tt)==1121 and len(vv)==864 and all(r['split']=='train' and r['seed']==seed and r['fold']==hold[r['qid']] for r in tt) and all(r['split']=='val' for r in vv),'posterior split/fold')
        pp=index(tt+vv,lambda r:r['snapshot_id']);need(set(pp)==set(ready),'posterior coverage')
        for sid,r in pp.items():v2.posterior_identity(r,ready[sid],seed)
        post[seed]=pp
    lex=v2.Lexical([p['payload'] for p in plans if p['split']=='train']);bg={v2.key(p):lex.compute(p['payload'],ready[p['before_snapshot_id']]['lexical_node_texts']) for p in plans}
    # Historical requests may be reused only if the complete public payload and frozen protocol match.
    reuse={};reuse_src={}
    for rel in (OLD,REF):
        rp=checked(root/rel);r=core.read(rp);c=r['config'];need(r['complete'] and c['model']==v2.MODEL and c['endpoint']==v2.ENDPOINT and c['temperature']==0 and c['max_tokens']==4096,'historical settings mismatch')
        need(c['prompt']==v3.BASE_PROMPT and c.get('prompt_rules',c.get('rules'))==v3.RULES and c.get('retry_prompt',c.get('retry'))==v3.RETRY,'historical prompt mismatch')
        if rel==OLD:
            need(r['confirmation_gate_pass'] and c['v3_sha256']==core.sha(Path(v3.__file__)) and c['script_sha256']==core.sha(Path(v4.__file__)),'old v4 mismatch')
            pp=root/v2.PREFLIGHT;oldp=pp.parent/'public_action_plans.jsonl';need(c['source_sha256'][str(oldp.relative_to(root))]==core.sha(oldp),'old public plan hash');checked(oldp);oldplans=core.rows(oldp)
        else:oldplans=read_export(rp,r,'public_action_plans.jsonl')
        for old in oldplans:
            i=v2.key(old)
            if i not in ix or i in reuse or old['payload']!=ix[i]['payload']:continue
            path=checked(rp.parent/'actions'/(i+'.json'));z=core.read(path);verify_record(z,old);need(terminal(z),'historical incomplete');z=dict(z,plan_sha256=core.digest(ix[i]));verify_record(z,ix[i]);reuse[i]=z;reuse_src[i]=str(path.relative_to(root))
    config=dict(version=VERSION,source_sha256=hashes,script_sha256=core.sha(Path(__file__)),helpers={Path(m.__file__).name:core.sha(Path(m.__file__)) for m in (v2,v3,v4,core,ef,resume)},model=v2.MODEL,endpoint=v2.ENDPOINT,prompt=v3.BASE_PROMPT,rules=v3.RULES,retry=v3.RETRY,temperature=0,max_tokens=4096,plans_sha256=core.digest(plans),excluded_sha256=core.digest(excluded),reuse_sources=reuse_src,lexical=lex.provenance(),lexical_values_sha256=core.digest(bg),seeds=list(SEEDS),selection='joint valid feedback paths, current feature ready; no after-feature requirement',torch=str(torch.__version__),sklearn=v2.sklearn.__version__)
    return config,plans,excluded,ready,post,bg,reuse

def selftest():
    p=dict(qid='q',dataset='hotpotqa',split='train',snapshot_id='s',fact_order=['f1'],bridge_order=[],status='feature_ready',feature_u=[[0.]*19],feature_v=[])
    x=dict(question='Who directed X?',facts=[dict(fact_id='f1',J=[])],slots=[],bridge_slot_ids=[],visible_evidence=[])
    a=dict(qid='q',dataset='hotpotqa',split='train',stage='R1_B',before_stage='t0',before_snapshot_id='s',round=1,agent='B',query='Who directed X?',candidate=dict(agent_id='B',documents=[dict(doc_id='d1',title='X')]),remaining_budget=2,previous_communication=[],legal_agents=['B','C','D'])
    q=public_plan(a,x,p);payload=q['payload'];lex=v2.Lexical([payload]);bg=lex.compute(payload,['director']);pr=dict(p_BMS=[[0.,.5,.5]])
    def response(status='ok'):
        c=dict(input=payload,prompt_sha256=h.digest([{'role':'system','content':v3.prompt(payload,1)},{'role':'user','content':h.canonical(payload)}]),status=status,served_model=v2.MODEL,raw_reply=json.dumps(dict(facts=[dict(id='f1',entity_match=1,relation_match=None,doc_ids=['d1'])],slots=[])))
        if status=='transport_error':c['transport_detail']={'provider_code':'DataInspectionFailed','kind':'item'}
        return c
    for status in ('ok','transport_error'):
        r=make_record(q,[response(status)]);verify_record(r,q);need(terminal(r),'terminal');f=v2.vectors(q,p,pr,bg,r['checks']);need(len(f['x17'][0])==17 and len(f['w_fact'][0])==40 and not f['w_slot'],'K0 vector');need(f['w_fact'][0][-4:]==([1.,1.,0.,0.] if status=='ok' else [0.]*4),'check masks')
    try:public_plan(dict(a,candidate=dict(agent_id='B',documents=[dict(doc_id='d1',title='X',text='private')])),x,p)
    except ValueError:pass
    else:raise AssertionError('private candidate not rejected')
    print('FORMAL_A2_PUBLIC_PLAN_SELF_TEST_PASS (synthetic, zero API)')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--live',action='store_true');ap.add_argument('--max-new-calls',type=int,default=0);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();torch.set_num_threads(1)
    if args.self_test:selftest();return
    root=args.root.resolve();cfg,plans,excluded,features,post,bg,reuse=load(root);ix=index(plans,v2.key);out=root/'advanced_v1/A2-T/formal_action_features_1205_v1'/core.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True);sh=out/'actions';sh.mkdir(exist_ok=True);(out/'failures').mkdir(exist_ok=True);n=0;stop=None
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';need(not cp.exists() or core.read(cp)==cfg,'resume config mismatch');core.atomic(cp,cfg);records=dict(reuse)
        for path in sh.glob('*.json'):
            i=path.stem;need(i in ix,'unexpected stored action');z=core.read(path);verify_record(z,ix[i]);need(i not in reuse or z==reuse[i],'reuse mismatch');records[i]=z
        def pending():return [i for i in ix if i not in records or not terminal(records[i])]
        def summary():
            result={}
            for sp in ('train','val'):
                for ds in ('hotpotqa','musique'):
                    ids=[i for i,p in ix.items() if p['split']==sp and p['dataset']==ds];rr=[records[i] for i in ids if i in records];good=[r for r in rr if terminal(r)];fields=collections.Counter(x for r in good for g in r['checks']['field_status'].values() for row in g.values() for x in row.values());calls=[c for r in rr for c in r['attempts']];new=[c for i in ids if i in records and i not in reuse for c in records[i]['attempts']];result[sp+'/'+ds]=dict(planned=len(ids),exact_reuse=sum(i in reuse for i in ids),completed=len(good),pending_first_or_retry=sum(i not in records or not terminal(records[i]) for i in ids),provider_filtered=sum(filter_tag(r['call']) for r in good),fields=dict(fields),logical_calls=len(calls),new_recorded_calls=len(new),new_reported_tokens=sum((c.get('usage') or {}).get('total_tokens') or 0 for c in new),missing_usage=sum(type((c.get('usage') or {}).get('total_tokens'))!=int for c in new),effective_error_actions=sum(bool(v4.audit_call(r['call'],ix[r['action_id']]['payload'])['effective_errors']) for r in good))
            return result
        for i,z in reuse.items():
            if not (sh/(i+'.json')).exists():core.atomic(sh/(i+'.json'),z)
        ef.atomic_lines(out/'public_action_plans.jsonl',plans);ef.atomic_lines(out/'excluded_actions.jsonl',excluded)
        def report():
            complete=not pending();outputs={k:core.sha(out/k) for k in ('public_action_plans.jsonl','excluded_actions.jsonl')}
            if complete:outputs.update(v3.export(out,plans,records,features,post,bg))
            failures=[core.read(p)['call'] for p in sorted((out/'failures').glob('*.json'))];r=dict(status='FORMAL_A2_ACTION_FEATURES_COMPLETE' if complete else 'FORMAL_A2_ACTION_FEATURES_PARTIAL' if args.live else 'FORMAL_A2_ACTION_FEATURE_PLAN_COMPLETE',complete=complete,config=cfg,api_calls_this_run=n,stop_reason=stop,summary=summary(),pending_actions=len(pending()),max_remaining_protocol_attempts=sum(2-len(records.get(i,{}).get('attempts',[])) for i in pending()),transport_failures=dict(count=len(failures),missing_usage=sum(type((c.get('usage') or {}).get('total_tokens'))!=int for c in failures)),output_sha256=outputs,notes=['Current public inputs only; train-only TFIDF; train OOF posterior, val full-train posterior.','Original v3/v4 checks and single protocol retry; exact request reuse. Network failures stored outside protocol attempts; provider content-filter terminal, unknown masks retained.','Only valid joint supervised action paths with ready pre-state. Not all online candidates or fallback features; A3 evaluation preparation remains. No training, no test.']);core.atomic(out/'report.json',r);print(json.dumps({k:v for k,v in r.items() if k!='config'},indent=2),flush=True);print('REPORT:',out/'report.json',flush=True)
        print(json.dumps(dict(status='FORMAL_A2_ACTION_FEATURE_PREFLIGHT_PASS',api_calls=0,pending_actions=len(pending()),max_remaining_protocol_attempts=sum(2-len(records.get(i,{}).get('attempts',[])) for i in pending()),excluded_current_feature=len(excluded),summary=summary(),output=str(out)),indent=2),flush=True)
        if not args.live:report();return
        need(args.max_new_calls>0 and os.environ.get('MARL_BASE_URL','').rstrip('/')==v2.ENDPOINT and os.environ.get('MARL_API_KEY'),'explicit cap and API environment required');step=ef.load_step09(root)
        try:
            for i in pending():
                p=ix[i];aa=list(records.get(i,{}).get('attempts',[]))
                while i not in records or not terminal(records[i]):
                    if n>=args.max_new_calls:stop='call_cap';break
                    j=len(aa)+1;need(j<=2,'protocol retry cap')
                    for retry in range(2):
                        if n>=args.max_new_calls:stop='call_cap';break
                        client=step.SamplingClient(out/'matching.sqlite',v2.ENDPOINT,v2.MODEL,v2.MODEL,os.environ['MARL_API_KEY'],max_tokens=4096,temperature=0);cap=resume.Capture(client)
                        try:c=h.call(cap,v2.MODEL,v3.prompt(p['payload'],j),p['payload'],lambda x:v3.parse(x,p['payload']))
                        finally:client.close()
                        n+=1
                        if c['status'] in ('transport_error','model_mismatch'):
                            c['transport_detail']=cap.error or {'kind':'unknown'};core.atomic(out/'failures'/(uuid.uuid4().hex+'.json'),dict(action_id=i,protocol_attempt=j,call=c))
                            if not filter_tag(c):
                                if c['status']=='transport_error' and c['transport_detail']['kind']=='transient' and retry==0 and n<args.max_new_calls:time.sleep(3);continue
                                stop='request_failure:'+c['transport_detail']['kind'];break
                        aa.append(c);r=make_record(p,aa);verify_record(r,p);core.atomic(sh/(i+'.json'),r);records[i]=r;print('match',p['split'],p['dataset'],p['qid'],p['stage'],j,c['status'],len(r['checks']['errors']),flush=True);break
                    if stop:break
                if stop:break
        finally:v2.validate_hashes(root,cfg['source_sha256']);report()

if __name__=='__main__':main()
