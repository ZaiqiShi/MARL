#!/usr/bin/env python3
"""Formal validation-only A0-D2/D3; exact historical reuse, bounded schema and optional silver labels.
One command builds supervision inputs; optional label cap enables same-run/resumable dual annotation.
No test, gold, private corpus, communication or answer calls. Invalid branches remain audited.
"""
import argparse, collections, copy, fcntl, hashlib, importlib.util, json, os, sys, tempfile, time, uuid
import a0d_formal_labels_resume_1205 as resume
import a0d_formal_train_collect_1205 as train
from pathlib import Path
import a0d_prepare as prep
import a0d_batch_schema_1205 as batch
import a0d_recover_schema_1205 as recovery
import a0d_batch_labels_1205 as lab
import a3c_unified_collect_1205 as unified
h=batch.h
DS=('hotpotqa','musique')
FORMAL='advanced_v1/A0-D/formal_data_1205_v1/3f896f9b23512f58'
OLD_SCHEMA='advanced_v1/A0-D/batch_schema_1205_recovery_v1/983faa235ed8238c/report.json'
OLD_LABEL='advanced_v1/A0-D/batch_labels_1205_v1/bca1c8634d227ae7/report.json'
VERSION='formal-val-supervision-1205-v1'
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return h.sha(p)
def idx(rr,key):
    d={key(r):r for r in rr};need(len(d)==len(rr),'duplicate record');return d
def lines(path,rr):
    with tempfile.NamedTemporaryFile('w',encoding='utf8',dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            for r in rr:f.write(h.canonical(r)+'\n')
            f.flush();os.fsync(f.fileno())
        except BaseException:tmp.unlink(missing_ok=True);raise
    os.replace(tmp,path)
def provenance(c,prompt,p,model):
    need(c['input']==p and c['prompt_sha256']==h.digest([{'role':'system','content':prompt},{'role':'user','content':h.canonical(p)}]),'call input/prompt mismatch')
    need(c['status'] not in ('transport_error','model_mismatch') and c.get('served_model')==model,'unfinished or mismatched historical call')
def compiled(r):
    g=r['generation'];p=r['payload'];provenance(g,batch.PROMPT,p,batch.MODEL)
    if g['status']=='ok':
        x=json.loads(g['raw_reply']);need(g['parsed']==x,'schema parsed mismatch')
        s,m,route=batch.compile_checked(x,p);r.update(schema=s,structure=m,routing=route)
        r['status']='fallback_unresolved' if s['status']!='ok' else 'fallback_unsupported' if route['fallback_reason'] else 'auto_released_candidate'
    else:r['status']='fallback_invalid'
    return recovery.replay(r)
def walk(r,raw):
    q,ds,g=r['qid'],r['dataset'],r['graph_id'];obs0=r['initial_observation'];snaps={};stages=[];actions=[];feedback=[];bad=[]
    def visit(stage,obs,us,qr,branches):
        need(obs['qid']==q and obs['question']==obs0['question'] and prep.units_from_observation(obs)==us,'evidence mismatch '+q+' '+stage)
        ev=prep.digest(us);sid=prep.digest(dict(qid=q,graph_id=g,evidence_version_id=ev));s=dict(qid=q,dataset=ds,split='val',graph_id=g,snapshot_id=sid,evidence_version_id=ev,payload=dict(question=obs['question'],graph={'nodes':r['nodes']},visible_evidence=prep.visible(us)))
        need(sid not in snaps or snaps[sid]==s,'snapshot collision');snaps[sid]=s;stages.append(dict(qid=q,dataset=ds,split='val',stage=stage,snapshot_id=sid))
        remaining=obs['remaining_budget'];legal=obs['legal_agents'];hist=[{k:v[k] for k in ('agent_id','query','status')} for v in obs['history']]
        need(remaining==2-len(hist) and legal==([a for a in unified.AGENTS if a not in {x['agent_id'] for x in hist}] if remaining else []),'history/legal mismatch')
        if not remaining:return sid
        if not qr or qr['status']!='ok':
            bad.append(dict(qid=q,dataset=ds,stage=stage,reason='query_'+(qr['status'] if qr else 'missing')));return sid
        need(qr['input']==unified.payload(raw,r,obs) and qr['prompt_sha256']==prep.digest([{'role':'system','content':unified.QUERY},{'role':'user','content':raw.core.canonical(qr['input'])}]),'common query mismatch')
        query=qr['query'];need(isinstance(query,str) and query.strip(),'empty query');need([b['agent_id'] for b in branches]==legal,'branch order')
        for b in branches:
            a=b['agent_id'];st='R1_'+a if stage=='t0' else 'R2_'+stage[3:]+'_'+a;f=b['feedback'];cand=next(c for c in obs['candidates'] if c['agent_id']==a)
            need(set(cand)=={'agent_id','documents'} and all(set(d)=={'doc_id','title'} for d in cand['documents']),'nonpublic candidate')
            if f is None or f['status'] not in unified.GOOD:
                bad.append(dict(qid=q,dataset=ds,stage=st,reason='feedback_'+(f['status'] if f else 'missing')));continue
            link=b['query'];need(link['query']==query and link['common_prompt_sha256']==qr['prompt_sha256'] and f['query']==query and f['agent_id']==a and f['observation_before']==obs and f['parent_state_id']==prep.digest(obs),'feedback provenance')
            quotes=f['verified_evidence'];allowed={d['doc_id'] for d in cand['documents']};need(all(set(v)=={'doc_id','quote'} and v['doc_id'] in allowed and v['quote'].strip() for v in quotes) and bool(quotes)==(f['status']=='ok') and json.loads(f['raw_reply'])=={'evidence':quotes},'feedback quote verification')
            after=dict(obs,remaining_budget=remaining-1,legal_agents=[x for x in legal if x!=a] if remaining>1 else [],history=obs['history']+[dict(agent_id=a,query=query,status=f['status'],evidence=quotes)])
            need(f['observation_after']==after and prep.digest(b['evidence_after'])==b['evidence_version_id'],'after observation mismatch')
            end=visit(st,after,b['evidence_after'],b.get('query_common'),b.get('paths',[]));key=dict(qid=q,dataset=ds,split='val',stage=st,before_snapshot_id=sid)
            actions.append(dict(**key,before_stage=stage,round=3-remaining,agent=a,query=query,candidate=cand,remaining_budget=remaining,legal_agents=legal,previous_communication=hist))
            feedback.append(dict(**key,after_snapshot_id=end,feedback_status=f['status'],verified_evidence=quotes,response_id=f.get('response_id'),request_sha256=f.get('request_sha256'),usage=f.get('usage'),same_evidence=end==sid))
        return sid
    # Provider-quarantined qids retained, not sent again; no training snapshots from quarantined partial trajectories.
    if r['status']=='attempted':visit('t0',obs0,r['initial_units'],r['query_common'],r['branches'])
    else:bad.append(dict(qid=q,dataset=ds,stage='t0',reason=r['status']))
    return list(snaps.values()),stages,actions,feedback,bad

def selftest():
    batch.self_test();recovery.self_test();lab.self_test()
    q='toy';obs=dict(qid=q,question='Who directs X?',initial_evidence=[dict(doc_id='e0',title='X',text='X is a film.')],candidates=[dict(agent_id=a,documents=[dict(doc_id=a,title=a)]) for a in unified.AGENTS],remaining_budget=2,legal_agents=list(unified.AGENTS),history=[]);us=prep.units_from_observation(obs)
    r=dict(qid=q,dataset='hotpotqa',graph_id='g',nodes=None,initial_observation=obs,initial_units=us,status='attempted',query_common=None,branches=[])
    s,t,a,f,b=walk(r,None);assert len(s)==len(t)==len(b)==1 and not a and not f
    r['status']='provider_rejected';s,t,a,f,b=walk(r,None);assert not s and len(b)==1
    test_requests();print('FORMAL_VAL_SUPERVISION_SELF_TEST_PASS (synthetic schema/recovery/label masks and missing/quarantined paths; zero API)')
class Paused(RuntimeError):pass

def bounded_request(client,model,prompt,payload,validator,out,identity,budget,sleep=time.sleep):
    for i in range(2):
        if budget['used']>=budget['cap']:raise Paused('attempt cap')
        cap=resume.Capture(client);budget['used']+=1
        c=h.call(cap,model,prompt,payload,validator)
        if c['status'] not in ('transport_error','model_mismatch'):return c
        c['transport_detail']=cap.error or {'kind':'unknown'}
        h.atomic(out/'failures'/(uuid.uuid4().hex+'.json'),dict(identity=identity,model=model,call=c))
        detail=c['transport_detail'];tag=detail.get('provider_code','').lower()
        print('request_failure',identity,model,c['status'],detail,flush=True)
        if 'data_inspection_failed' in tag or 'content_filter' in tag:
            return None # terminal provider filter; never fabricate a label
        if c['status']=='transport_error' and detail['kind']=='transient' and i==0 and budget['used']<budget['cap']:
            sleep(10);continue
        raise Paused('request failed; saved failure; inspect before same-command resume: '+str(identity))

def test_requests():
    from types import SimpleNamespace
    from urllib.error import URLError
    class Fake:
        def __init__(self,fail):self.fail=list(fail)
        def complete(self,msg):
            if self.fail:raise self.fail.pop(0)
            return SimpleNamespace(content='{}',usage={'total_tokens':1},cache_hit=False,served_model='toy',finish_reason='stop',response_id='toy')
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp);(out/'failures').mkdir();b=dict(used=0,cap=2)
        assert bounded_request(Fake([URLError('x')]),'toy','prompt',{},lambda x:x,out,'a',b,sleep=lambda _:None)['status']=='ok' and b['used']==2
        b=dict(used=0,cap=2)
        try:bounded_request(Fake([URLError('x'),URLError('x')]),'toy','prompt',{},lambda x:x,out,'b',b,sleep=lambda _:None)
        except Paused:pass
        else:raise AssertionError('persistent network must pause')
        b=dict(used=0,cap=2);assert bounded_request(Fake([RuntimeError('API HTTP 400; provider code=data_inspection_failed')]),'toy','prompt',{},lambda x:x,out,'c',b,sleep=lambda _:None) is None and b['used']==1
        assert len(list((out/'failures').glob('*.json')))==4

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--raw-report',type=Path);ap.add_argument('--live',action='store_true');ap.add_argument('--max-schema-calls',type=int,default=0);ap.add_argument('--max-label-calls',type=int,default=0);ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:selftest();return
    root=a.root.resolve();raw=unified.setup(root);formal=root/FORMAL;fr=h.read(formal/'report.json');need(fr['summary']['status']=='FORMAL_DATA_FREEZE_PASS','freeze not PASS')
    rp=(root/a.raw_report).resolve() if a.raw_report else root/'advanced_v1/A0-D/formal_val_collect_1205_v1/f864b40760276f6d/report.json'
    rr=h.read(rp);cfg=rr['config'];need(rr['status']=='FORMAL_VAL_COLLECT_COMPLETE' and rr['complete'] and cfg['split']=='val' and cfg['formal_report_sha256']==sha(formal/'report.json') and cfg['query_prompt']==unified.QUERY and cfg['online_model']==cfg['online_revision']==batch.MODEL and cfg['base_url']==batch.ENDPOINT,'raw protocol mismatch')
    need(sha(formal/'environments/manifest.json')==cfg['formal_environment_sha256'],'environment manifest changed')
    ix=idx(rr['checkpoint_index'],lambda r:r['qid']);wanted={};pub={}
    for d in DS:
        rel=f'environments/{d}/val/public.jsonl';p=formal/rel;need(sha(p)==fr['output_sha256'][rel],'val public hash');vv=train.load_index(p);need(len(vv)==200 and not set(vv)&set(wanted),'val cohort mismatch');wanted.update({q:d for q in vv});pub.update(vv)
        rel=f'environments/{d}/train/public.jsonl';p=formal/rel;need(sha(p)==fr['output_sha256'][rel] and not set(vv)&set(train.load_index(p)),'train/val overlap')
    need(set(ix)==set(wanted) and len(wanted)==400,'fixed cohort mismatch')
    # Historical structure generation / deterministic recovery provenance.
    oldp=root/OLD_SCHEMA;old=h.read(oldp);oc=old['config']['source_config'];need(old['complete'] and oc['prompt']==batch.PROMPT and oc['model']==batch.MODEL and oc['temperature']==0 and oc['max_tokens']==4096 and oc['revision']==batch.MODEL and oc['endpoint']==batch.ENDPOINT,'historical schema protocol mismatch')
    for k,m in [('script_sha256',batch),('compiler_sha256',batch.v3),('helper_sha256',h)]:need(oc[k]==sha(Path(m.__file__)),'historical helper mismatch '+k)
    need(old['config']['script_sha256']==sha(Path(recovery.__file__)),'recovery helper mismatch');oldidx=idx(old['records'],lambda r:r['qid']);
    src=root/old['summary']['source_report'];need(sha(src)==old['config']['source_report_sha256'],'historical raw schema hash');origidx=idx(h.read(src)['records'],lambda r:r['qid'])
    allsn=[];stages=[];actions=[];feedback=[];bad=[];plans=[];reuse={}
    for q,d in wanted.items():
        it=ix[q];p=(rp.parent/it['checkpoint']).resolve();need(p.is_relative_to(rp.parent.resolve()) and sha(p)==it['sha256'],'checkpoint hash '+q);z=h.read(p);r=z['row'];need(z['qid']==q==r['qid'] and z['dataset']==d==r['dataset'] and r['split']=='val' and r['status'] in ('attempted','provider_rejected','prior_excluded'),'checkpoint identity '+q)
        need(r['initial_observation']==raw.initial_obs(pub[q]) and prep.units_from_observation(r['initial_observation'])==r['initial_units'],'initial evidence identity');s,t,ac,f,b=walk(r,raw);allsn+=s;stages+=t;actions+=ac;feedback+=f;bad+=b
        public=dict(question=r['initial_observation']['question'],graph={'nodes':prep.graph_nodes(r['nodes'])},visible_evidence=prep.visible(r['initial_units']));p=h.payload({'payload':public});p['initial_visible_evidence']=public['visible_evidence'];plan=dict(qid=q,split='val',dataset=d,graph_id=r['graph_id'],initial_snapshot_id=t[0]['snapshot_id'] if t else None,snapshot_count=len(s),payload=p,status='pending',source_status=r['status']);plans.append(plan)
        if r['status']!='attempted':plan['status']='fallback_source_unavailable';continue
        oldr=oldidx.get(q)
        if oldr and oldr['split']=='val' and oldr['payload']==p and oldr['graph_id']==r['graph_id']:
            need(recovery.replay(origidx[q])==oldr,'old recovery mismatch '+q);rec=compiled(dict(plan,generation=copy.deepcopy(oldr['generation'])));need(all(rec.get(k)==oldr.get(k) for k in ('schema','structure','routing','status')),'historical compile differs '+q);rec['schema_source']='historical_exact';reuse[q]=rec
    # Verify historical label dependencies before any paid schema generation.
    lp=root/OLD_LABEL;lr=h.read(lp);lc=lr['config'];need(lr['complete'] and lc['prompt']==lab.PROMPT and lc['models']==list(lab.MODELS) and lc['temperature']==0 and lc['max_tokens']==4096 and lc['endpoint']==batch.ENDPOINT and lc['script_sha256']==sha(Path(lab.__file__)),'historical label protocol')
    for name,v in lc['helpers'].items():need(sha(Path(lab.__file__).parent/name)==v,'historical label helper changed '+name)
    label_file=lp.parent/'snapshot_labels.jsonl';need(sha(label_file)==lr['output_sha256'][label_file.name],'historical label export hash');oldlabels=idx(batch.rows(label_file),lambda r:r['snapshot_id'])
    conf=dict(version=VERSION,script_sha256=sha(Path(__file__)),raw_report_sha256=sha(rp),formal_report_sha256=sha(formal/'report.json'),old_schema_sha256=sha(oldp),old_label_report_sha256=sha(lp),old_label_export_sha256=sha(label_file),helpers={Path(m.__file__).name:sha(Path(m.__file__)) for m in (prep,batch,batch.v3,h,recovery,lab,lab.seed,lab.replay,unified,resume,train)},schema_prompt=batch.PROMPT,label_prompt=lab.PROMPT,split="val",val_size=200,selection=list(wanted))
    out=root/'advanced_v1/A0-D/formal_val_supervision_1205_v1'/h.digest(conf)[:16];pending=sum(p['status']=='pending' and p['qid'] not in reuse and not (out/'schema'/f"{p['qid']}.json").exists() for p in plans)
    print(json.dumps(dict(status='FORMAL_SUPERVISION_PREFLIGHT_PASS',output=str(out),by_dataset={d:dict(qids=sum(p['dataset']==d for p in plans),schema_reuse=sum(p['dataset']==d for p in reuse.values()),snapshots=sum(s['dataset']==d for s in allsn),valid_actions=sum(s['dataset']==d for s in actions)) for d in DS},pending_schema_calls=pending,max_possible_label_calls=2*len(allsn),api_calls=0),indent=2),flush=True)
    if not a.live:return
    need(a.max_schema_calls>=pending,'schema cap below pending; no API started');need(a.max_label_calls>=0,'invalid label cap');need(os.environ.get('MARL_BASE_URL','').strip().rstrip('/')==batch.ENDPOINT and os.environ.get('MARL_API_KEY'),'configure frozen MARL API') if pending or a.max_label_calls else None
    out.mkdir(parents=True,exist_ok=True);(out/'schema').mkdir(exist_ok=True);(out/'labels').mkdir(exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';need(not cp.exists() or h.read(cp)==conf,'resume config mismatch');h.atomic(cp,conf)
        (out/'failures').mkdir(exist_ok=True)
        client=None;ns=nl=0;schemas=[];sb=dict(used=0,cap=a.max_schema_calls);lb=dict(used=0,cap=a.max_label_calls);stop=None
        try:
            for p in plans:
                q=p['qid'];f=out/'schema'/f'{q}.json'
                if f.exists():
                    r=h.read(f);need(all(r[k]==v for k,v in p.items() if k!='status'),'schema shard input mismatch');need(r['status']!='pending','unfinished schema shard')
                    if 'generation' in r:need(all(compiled(dict(p,generation=r['generation'])).get(k)==r.get(k) for k in ('schema','structure','routing','status')),'schema shard compile mismatch')
                elif q in reuse:r=reuse[q];h.atomic(f,r)
                elif p['status']!='pending':r=p;h.atomic(f,r)
                else:
                    
                    if client is None:client=raw.pilot.StructuredClient(out/'schema.sqlite',batch.ENDPOINT,batch.MODEL,batch.MODEL,os.environ['MARL_API_KEY'],max_tokens=4096)
                    g=bounded_request(client,batch.MODEL,batch.PROMPT,p['payload'],lambda x:(batch.compile_checked(x,p['payload']),x)[1],out,q,sb);ns=sb['used']
                    if g is None:r=dict(p,status='fallback_provider_filtered',schema_source='provider_filtered')
                    else:r=compiled(dict(p,generation=g));r['schema_source']='new'
                    h.atomic(f,r)
                schemas.append(r)
                if r.get('schema_source')=='new':print('schema',q,r['status'],flush=True)
        except Paused as exc:
            print(json.dumps(dict(status="FORMAL_VAL_SCHEMA_PAUSED",reason=str(exc),new_schema_attempts=sb["used"],output=str(out)),indent=2),flush=True);return
        finally:
            if client:client.close()
        si=idx(schemas,lambda r:r['qid']);packets=[lab.make_packet(si[s['qid']],s) for s in allsn if si[s['qid']]['status']=='auto_released_candidate'];packets.sort(key=lambda p:(p['dataset'],p['qid'],p['snapshot_id']));
        # Reuse dual labels only on identical schema, structure, snapshot and public payload, verified against raw prior shard.
        labelrows={};labelreuse=0;pendinglabels=0;qpath=out/'label_provider_filtered.json';quarantine=h.read(qpath) if qpath.exists() else {};need(set(quarantine)<={p['snapshot_id'] for p in packets},'unknown filtered snapshot')
        for p in packets:
            sid=p['snapshot_id'];f=out/'labels'/f'{sid}.json';r=None
            if f.exists():r=h.read(f);need(all(r[k]==v for k,v in p.items()),'label shard mismatch')
            elif sid in oldlabels and all(oldlabels[sid].get(k)==v for k,v in p.items()):
                r=h.read(lp.parent/'snapshots'/f'{sid}.json');need(all(r[k]==v for k,v in p.items()) and {k:v for k,v in r.items() if k not in ('calls','failed_calls')}==oldlabels[sid],'old label provenance');r['label_source']='historical_exact';h.atomic(f,r)
            if r is None:r=dict(**p,calls={})
            for m,c in r['calls'].items():
                need(m in lab.MODELS,'unexpected model');provenance(c,lab.PROMPT,p['payload'],m)
                if c['status']=='ok':need(c['parsed']==lab.parse(json.loads(c['raw_reply']),p['payload']),'label parse mismatch')
            if 'policies' in r:need(set(r['calls'])==set(lab.MODELS) and r['policies']=={pol:lab.merge(p['payload'],r['calls'],pol) for pol in lab.POLICIES},'label merge mismatch')
            labelrows[sid]=r;labelreuse+=r.get('label_source')=='historical_exact';pendinglabels+=2-len(r['calls'])
        outputs={'schemas.jsonl':schemas,'snapshots.jsonl':allsn,'stages.jsonl':stages,'actions.jsonl':actions,'offline_feedback.jsonl':feedback,'excluded_paths.jsonl':bad,'label_packets.jsonl':packets}
        for name,rows in outputs.items():lines(out/name,rows)
        clients={}
        try:
            for p in packets:
                sid=p['snapshot_id'];r=labelrows[sid];f=out/'labels'/f'{sid}.json'
                if 'policies' in r or sid in quarantine:continue
                for m in lab.MODELS:
                    if m in r['calls']:continue
                    if lb['used']>=a.max_label_calls:break
                    if m not in clients:clients[m]=raw.pilot.StructuredClient(out/(m+'.sqlite'),batch.ENDPOINT,m,m,os.environ['MARL_API_KEY'],max_tokens=4096)
                    c=bounded_request(clients[m],m,lab.PROMPT,p['payload'],lambda x:lab.parse(x,p['payload']),out,sid,lb);nl=lb['used']
                    if c is None:
                        quarantine[sid]=dict(model=m,reason='provider_content_filter');h.atomic(qpath,quarantine);break
                    r['calls'][m]=c;r['label_source']='new';h.atomic(f,r)
                if len(r['calls'])==2:
                    r['policies']={pol:lab.merge(p['payload'],r['calls'],pol) for pol in lab.POLICIES};h.atomic(f,r)
                    print('labels',p['dataset'],p['qid'],sid[:12],flush=True)
                if lb['used']>=a.max_label_calls:break
        except Paused as exc:
            stop=str(exc);print("PAUSED",stop,flush=True)
        finally:
            ns=sb["used"];nl=lb["used"]
            for c in clients.values():c.close()
            done=[r for r in labelrows.values() if 'policies' in r];lines(out/'snapshot_labels.jsonl',[{k:v for k,v in r.items() if k not in ('calls','failed_calls')} for r in done]);
            summary={}
            for d in DS:
                ss=[r for r in schemas if r['dataset']==d];ps=[p for p in packets if p['dataset']==d];ls=[labelrows[p['snapshot_id']] for p in ps];newc=[r['generation'] for r in ss if r.get('schema_source')=='new'];newl=[c for r in ls if r.get('label_source')=='new' for c in r['calls'].values()];
                def costs(cs):return dict(calls=len(cs),reported_tokens=sum((c.get('usage') or {}).get('total_tokens') or 0 for c in cs),missing_usage=sum(not isinstance((c.get('usage') or {}).get('total_tokens'),int) for c in cs))
                summary[d]=dict(fixed_qids=len(ss),schema_status=dict(collections.Counter(r['status'] for r in ss)),schema_reused=sum(r.get('schema_source')=='historical_exact' for r in ss),schema_new_cost=costs(newc),valid_actions=sum(r['dataset']==d for r in actions),excluded_path_records=sum(r['dataset']==d for r in bad),planned_label_snapshots=len(ps),labeled_snapshots=sum('policies' in r for r in ls),reused_label_snapshots=sum(r.get('label_source')=='historical_exact' for r in ls),pending_label_calls=sum(2-len(r['calls']) for r in ls if r['snapshot_id'] not in quarantine),provider_filtered_snapshots=sum(r['snapshot_id'] in quarantine for r in ls),label_new_cost=costs(newl))
            complete=len(done)==len(packets);rep=dict(status='FORMAL_VAL_SILVER_LABELS_COMPLETE' if complete else 'FORMAL_VAL_SILVER_LABELS_PARTIAL_FILTERED' if all(x['pending_label_calls']==0 for x in summary.values()) else 'FORMAL_VAL_SCHEMA_AND_LABEL_PLAN_COMPLETE',stop_reason=stop,provider_filtered_snapshots=quarantine,failed_attempt_records=len(list((out/'failures').glob('*.json'))),split="val",val_size=200,api_calls_this_run=ns+nl,new_schema_calls_this_run=ns,new_label_calls_this_run=nl,human_approved=0,summary=summary,output_sha256={name:sha(out/name) for name in (*outputs,'snapshot_labels.jsonl')},notes=['Validation only. No gold or private evidence read by this script. Provider quarantines retained; partial valid paths used only for attempted rows.','Exact old schema and dual labels reused, original costs retained in shards. All new labels automatic silver. No formal human review or independent whole-question sufficiency.','Event pairing and feature generation subsequent, no old candidate-specific action labels pooled.'])
            h.atomic(out/'report.json',dict(config=conf,**rep));print(json.dumps(rep,indent=2,ensure_ascii=False));print('REPORT:',out/'report.json')
if __name__=='__main__':main()
