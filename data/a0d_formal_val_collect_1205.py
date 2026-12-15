#!/usr/bin/env python3
"""Formal VAL-only collection, identical frozen common-query protocol.
Reuse 60 development validation rows and zero-round answers iff exact source identity.
No gold/test/labels/training. Explicit attempt cap; atomic checkpoints and failure ledger.
Transient network failures pause rather than quarantine data; same command resumes.
"""
from __future__ import annotations
import argparse, copy, fcntl, json, os, re, time, urllib.error, uuid
from collections import Counter
from pathlib import Path
import a3c_unified_collect_1205 as u
import a0d_formal_train_collect_1205 as t
from a3c_budget_ledger_1205 import FIXED, UNIFIED
STOP='advanced_v1/A3-C/budget_stop_cache_1205_v1/73de849cff56c7b2'
TRAIN='advanced_v1/A0-D/formal_supervision_1205_v1/09fd40858b9fc2f1/report.json'
DS=t.DS; need=t.need; sha=t.sha; read=t.read

# Distinguish actual request rejection from transient connection failures.
def classify(reason):
    r=str(reason or ''); low=r.lower()
    if 'data_inspection_failed' in low or 'content_filter' in low:return 'provider_filter'
    if r in ('URLError','TimeoutError','ConnectionError','ConnectionResetError','RemoteDisconnected','BrokenPipeError','OSError','SSLError'):return 'transient'
    m=re.match(r'API HTTP (\d{3}); provider code=',r)
    if m:
        if any(x in low for x in ('quota','balance','payment','insufficient','unauthorized','apikey','accessdenied')):return 'global'
        if int(m[1]) in (408,409,425,429,500,502,503,504):return 'transient'
        return 'global_or_request_error'
    return 'unknown'
def safe_reason(exc):
    s=str(exc)
    if re.fullmatch(r'API HTTP \d{3}; provider code=[A-Za-z0-9_.-]{1,120}',s):return s
    return type(exc).__name__
def filter_record(c):return c and (c.get('finish_reason')=='content_filter' or c.get('status')=='provider_rejected' or classify(c.get('reason'))=='provider_filter')
def record_slots(row):
    yield 't0_query',row,'query_common'
    for b in row['branches']:
        s='R1_'+b['agent_id'];yield s+'_feedback',b,'feedback';yield s+'_answer',b,'answer';yield s+'_query',b,'query_common'
        for p in b['paths']:
            st='R2_'+b['agent_id']+'_'+p['agent_id'];yield st+'_feedback',p,'feedback';yield st+'_answer',p,'answer'
def pending(z):
    if z['source']=='historical_val':return 0
    r=z['row'];g=z['graph'];a=z['initial_answer']
    if r and r['status'] in ('provider_rejected','prior_excluded'):return 0
    for c in [g,a]+([c for _,c in u.records(r)] if r else []):
        if c and (c['status'] in ('transport_error','model_mismatch') or c.get('reason')=='served model mismatch') and not filter_record(c):
            need(c['status']=='transport_error' and classify(c.get('reason'))=='transient','nontransient failure; inspect saved record before continuing '+z['qid'])
    if r and r['status']=='attempted':return int(a is None or (a['status']=='transport_error' and not filter_record(a)))
    return int(g is None or g['status']=='transport_error')+(22 if r is None else sum(c is None or c['status']=='transport_error' for _,c in u.records(r)))+int(a is None or a['status']=='transport_error')
def clear_transient(z):
    # Keep every old failure in the checkpoint; reset ONLY explicit transient slots.
    if z['source']=='historical_val':return
    r=z['row']
    if r and r['status'] in ('provider_rejected','prior_excluded'):return
    slots=[('decompose',z,'graph'),('t0_answer',z,'initial_answer')]+(list(record_slots(r)) if r else [])
    for stage,owner,key in slots:
        c=owner[key]
        if c and c['status']=='transport_error' and not filter_record(c) and classify(c.get('reason'))=='transient':
            z['archived_transport'].append(dict(stage=stage,record=c));owner[key]=None
    if r and r['status']=='blocked_transport':r['status']='planned';r.pop('disposition',None)

def selftest(root):
    assert classify('URLError')=='transient' and classify('API HTTP 429; provider code=insufficient_quota')=='global' and classify('API HTTP 400; provider code=data_inspection_failed')=='provider_filter'
    z=dict(source='new',qid='toy',graph={'status':'transport_error','reason':'URLError'},row=None,initial_answer=None,archived_transport=[])
    assert pending(z)==24;clear_transient(z);assert z['graph'] is None and len(z['archived_transport'])==1
    u.self_test(u.setup(root));print('FORMAL_VAL_COLLECT_SELF_TEST_PASS: exact shared-query/answer replay, transient archive, provider discrimination; no API')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--live',action='store_true');ap.add_argument('--max-new-calls',type=int,default=0);ap.add_argument('--self-test',action='store_true');a=ap.parse_args();root=a.root.resolve()
    if a.self_test:selftest(root);return
    raw=u.setup(root);formal=root/t.FORMAL;fr=read(formal/'report.json');fm=read(formal/'environments/manifest.json');need(fr['summary']['status']=='FORMAL_DATA_FREEZE_PASS' and fm['n']==3400 and sha(formal/'environments/manifest.json')==fr['output_sha256']['environments/manifest.json'],'formal freeze mismatch')
    tr=read(root/TRAIN);need(tr['status']=='FORMAL_SILVER_LABELS_COMPLETE' and tr['train_size']==250,'train supervision not complete')
    fix=read(root/FIXED);need(fix['status']=='FIXED_ROLLOUT_DEVELOPMENT_PASS' and sha(root/UNIFIED)==fix['config']['source_sha256'][UNIFIED],'historical unified source mismatch')
    hist=read(root/UNIFIED);hc=hist['config'];need(hist['complete'] and len(hist['records'])==60 and hc['query_prompt']==u.QUERY and hc['answer_prompt']==raw.ANSWER and hc['feedback_prompt']==raw.ref.step.EXTRACT_SYSTEM and hc['limits']==raw.LIMITS and hc['temperature']==0 and hc['enable_thinking'] is False,'historical protocol mismatch')
    need(sha(Path(u.__file__))==hc['script_sha256'] and all(sha(root/n)==h for n,h in hc['dependencies'].items()),'historical helper changed')
    old=t.idx(hist['records']); oldraw=read(root/u.RAW);need(sha(root/u.RAW)==u.RAW_SHA==hc['source_sha256'],'old raw hash'); oldr=t.idx(oldraw['records'])
    sp=root/STOP;sr=read(sp/'report.json');need(sr['complete'] and sha(sp/'initial_answers.json')==sr['output_sha256']['initial_answers.json'] and sr['config']['source_sha256'][UNIFIED]==sha(root/UNIFIED),'historical zero-round source mismatch');initial=read(sp/'initial_answers.json');need(set(initial)=={q for q,r in old.items() if r['status']=='attempted'},'zero-round cohort mismatch')
    pub={};private={};selected=[];oldenv=root/'environments_v2_1';em=read(oldenv/'manifest.json');need(sha(oldenv/'manifest.json')==hc['environment_manifest_sha256'],'historical environment manifest changed')
    for d in DS:
        rel=f'{d}/val/public.jsonl';p=formal/'environments'/rel;need(sha(p)==fm['files_sha256'][rel]==fr['output_sha256']['environments/'+rel],'formal val hash');pub[d]=t.load_index(p);need(len(pub[d])==200,'val cohort size');reltr=f'{d}/train/public.jsonl';need(sha(formal/'environments'/reltr)==fm['files_sha256'][reltr],'train manifest hash');need(not set(pub[d])&set(t.load_index(formal/'environments'/reltr)),'train val overlap')
        oq={q for q,r in old.items() if r['dataset']==d};need(len(oq)==30 and oq<=set(pub[d]),'historical val not retained');selected.extend((d,q) for q in pub[d]);
        for q in oq:
            r=old[q];n=u.make_row(raw,oldr[q],pub[d][q]);need(all(r[k]==n[k] for k in ('qid','dataset','split','nodes','graph_id','initial_observation','initial_units','source_status','fallback_required')),'old val input mismatch '+q)
            if q in initial:
                c=initial[q];p0=raw.answer_payload(dict(nodes=r['nodes'] or []),r['initial_observation']);need(c['input']==p0 and c['prompt_sha256']==raw.pilot.digest(raw.ref.messages(raw.ANSWER,p0)) and c['served_model']==hc['online_model'],'old initial answer mismatch '+q)
                if c['status']=='ok':need(c['result']==raw.r2.parse_answer(c['raw_reply'],p0),'old answer parse mismatch')
    need(len({q for d,q in selected})==400,'val qid overlap')
    cfg=dict(version='formal-val-common-query-1205-v1',split='val',formal_report_sha256=sha(formal/'report.json'),formal_environment_sha256=sha(formal/'environments/manifest.json'),source_sha256={UNIFIED:sha(root/UNIFIED),u.RAW:sha(root/u.RAW),STOP+'/report.json':sha(sp/'report.json'),STOP+'/initial_answers.json':sha(sp/'initial_answers.json')},script_sha256=sha(Path(__file__)),unified_helper_sha256=sha(Path(u.__file__)),train_helper_sha256=sha(Path(t.__file__)),dependencies=hc['dependencies'],online_model=hc['online_model'],online_revision=hc['online_revision'],base_url=hc['base_url'],query_prompt=u.QUERY,feedback_prompt=raw.ref.step.EXTRACT_SYSTEM,answer_prompt=raw.ANSWER,original_graph_prompt=raw.ref.DECOMPOSE,limits=dict(decompose=1536,**raw.LIMITS),temperature=0,enable_thinking=False,zero_round_answer=True,forced_answer=False)
    digest=raw.pilot.digest(cfg);out=root/'advanced_v1/A0-D/formal_val_collect_1205_v1'/digest[:16]
    def path(q):return out/'checkpoints'/(q+'.json')
    def fresh(d,q):return dict(config_digest=digest,qid=q,dataset=d,source='historical_val' if q in old else 'new',graph=None,row=copy.deepcopy(old.get(q)),initial_answer=copy.deepcopy(initial.get(q)),archived_transport=[])
    def load():
        zs=[]
        for d,q in selected:
            p=path(q);z=read(p) if p.exists() else fresh(d,q)
            need(z['config_digest']==digest and z['qid']==q and z['dataset']==d,'checkpoint identity')
            if q in old:need(z==fresh(d,q),'historical row modified')
            if z['row']:need(z['row']['split']=='val' and z['row']['initial_observation']==raw.initial_obs(pub[d][q]),'checkpoint observation mismatch')
            zs.append(z)
        return zs
    def pre(zs):
        up=sum(pending(z) for z in zs);print(json.dumps(dict(status='FORMAL_VAL_COLLECT_PREFLIGHT_PASS',fixed_qids=400,historical_reused=60,new_qids=340,pending_logical_upper=up,by_dataset={d:sum(pending(z) for z in zs if z['dataset']==d) for d in DS},api_calls=0,output=str(out)),indent=2),flush=True);return up
    zs=load();up=pre(zs)
    if not a.live:return
    need(a.max_new_calls>=up,'cap below pending upper; no API started');base,model,rev,key=(os.environ.get(k,'').strip() for k in ('MARL_BASE_URL','MARL_MODEL','MARL_MODEL_REVISION','MARL_API_KEY'));need(key and (base,model,rev)==(hc['base_url'],hc['online_model'],hc['online_revision']),'frozen endpoint/model/revision required')
    # Verify private env identity only on environment side, never feed all bodies to query/answer.
    for d in DS:
        rel=f'{d}/val/private_env_only.jsonl';p=formal/'environments'/rel;need(sha(p)==fm['files_sha256'][rel]==fr['output_sha256']['environments/'+rel],'val private hash');private[d]=t.load_index(p);need(set(private[d])==set(pub[d]),'val private identity');op=oldenv/rel;need(sha(op)==em['files_sha256'][rel],'old private hash');oi=t.load_index(op)
        for q in pub[d]:
            raw.ref.step.GroundedEnvironment(pub[d][q],private[d][q])
            if q in old:need(oi[q]==private[d][q],'old private environment mismatch '+q)
    out.mkdir(parents=True,exist_ok=True);attempts=0;stop=None
    with (out/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);zs=load();need(sum(pending(z) for z in zs)<=a.max_new_calls,'cap changed')
        def factory(q,s,k):
            cl=raw.pilot.StructuredClient(out/'cache'/q/(s+'.sqlite'),base,model,rev,key,max_tokens=cfg['limits'][k])
            class Bounded:
                def close(self):cl.close()
                def complete(self,msg):
                    nonlocal attempts
                    for i in range(2):
                        if attempts>=a.max_new_calls:raise RuntimeError('logical attempt cap reached')
                        attempts+=1
                        try:return cl.complete(msg)
                        except Exception as exc:
                            reason=safe_reason(exc);raw.pilot.atomic_json(out/'failures'/q/(s+'_'+uuid.uuid4().hex+'.json'),dict(qid=q,stage=s,reason=reason,classification=classify(reason),usage=None,attempt=attempts))
                            if i or classify(reason)!='transient' or attempts>=a.max_new_calls:raise
                            time.sleep(3)
            return Bounded()
        try:
            for i,z in enumerate(zs,1):
                q,d=z['qid'],z['dataset'];p=pub[d][q];save=lambda:raw.pilot.atomic_json(path(q),z)
                if z['source']=='historical_val':
                    if not path(q).exists():save()
                    continue
                n=pending(z)
                if n==0 and z['row']:continue
                # Reserve one retry per remaining logical slot in this question. Never
                # interrupt an otherwise healthy row solely by exhausting the attempt cap.
                if attempts+2*n>a.max_new_calls:
                    stop='attempt_cap_before_question';break
                clear_transient(z);save()
                if z['graph'] is None:
                    c=factory(q,'decompose','decompose')
                    try:z['graph']=raw.ref.decompose(p,c,model)
                    finally:c.close()
                    z['graph']['source']='new_decomposition';save()
                g=z['graph']
                if filter_record(g):
                    z['row']=u.make_row(raw,raw.row_for(q,d,p,g['nodes'],g['graph_id']),p);z['row']['status']='provider_rejected';save();continue
                if g['status'] in raw.FATAL:raise u.Blocked('decompose '+q)
                if z['row'] is None:z['row']=u.make_row(raw,raw.row_for(q,d,p,g['nodes'],g['graph_id']),p);save()
                r=z['row']
                if r['status']=='planned':u.collect(raw,r,p,private[d][q],model,factory,save)
                if r['status']=='attempted' and z['initial_answer'] is None:
                    pp=raw.answer_payload(dict(nodes=r['nodes'] or []),r['initial_observation']);c=factory(q,'t0_answer','answer')
                    try:z['initial_answer']=raw.text_call(c,raw.ANSWER,pp,model,lambda x:raw.r2.parse_answer(x,pp),'result')
                    finally:c.close()
                    save();v=z['initial_answer']
                    if v['status'] in raw.FATAL and not filter_record(v):raise u.Blocked('zero-round '+q)
                print(f'{i}/400 {d} {q} {r["status"]} attempts={attempts}',flush=True)
        except u.Blocked as exc:
            stop=str(exc);print('PAUSED: saved exact failed request; inspect failure ledger and reconnect before same-command resume',flush=True)
        finally:
            # All already acquired results remain in their checkpoint; no giant duplicate raw report.
            rr=[z['row'] for z in zs if z['row']];summary=u.summary(rr)
            for d in DS:
                sub=[z for z in zs if z['dataset']==d];s=summary[d];s.update(fixed_qids=200,old_reused=30,new_selected=170,not_started=sum(z['row'] is None for z in sub),new_graph_calls=sum(z['graph'] is not None for z in sub),new_graph_tokens=sum((z['graph'].get('usage') or {}).get('total_tokens',0) or 0 for z in sub if z['graph']),zero_round_status=dict(Counter(z['initial_answer']['status'] for z in sub if z['initial_answer'])),zero_round_tokens=sum((z['initial_answer'].get('usage') or {}).get('total_tokens',0) or 0 for z in sub if z['initial_answer']),archived_transport=sum(len(z['archived_transport']) for z in sub))
            done=all(z['row'] and z['row']['status'] in ('attempted','provider_rejected','prior_excluded') and (z['row']['status']!='attempted' or (z['initial_answer'] is not None and (z['initial_answer']['status'] not in raw.FATAL or filter_record(z['initial_answer'])))) for z in zs)
            report=dict(status='FORMAL_VAL_COLLECT_COMPLETE' if done else 'FORMAL_VAL_COLLECT_PARTIAL',complete=done,config=cfg,api_attempts_this_run=attempts,stop_reason=stop,summary=summary,checkpoint_index=[dict(qid=z['qid'],dataset=z['dataset'],checkpoint=str(path(z['qid']).relative_to(out)),sha256=sha(path(z['qid']))) for z in zs if path(z['qid']).exists()],notes=['Validation only; no gold/test or training. Historical common-query and initial answer caches reused without alteration; original failures retained.','Counts include old reused logical calls. New attempt count includes retries and cache hits, not exact billable calls. Failed requests have unknown usage.','Abstention-capable answers only. No forced answer, advanced schema/labels, features, online hard-budget certification or policy evaluation.'])
            raw.pilot.atomic_json(out/'report.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('config','checkpoint_index')},indent=2));print('REPORT:',out/'report.json')
if __name__=='__main__':main()
