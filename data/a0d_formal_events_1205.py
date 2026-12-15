
#!/usr/bin/env python3
'''Formal train250/val200 event export and exact-reuse A1 feature request planning. Zero API. No test or gold.'''
import argparse, collections, json, os, fcntl, time, uuid
from pathlib import Path
import a0d_events_features_1205 as ef
import a0d_batch_labels_1205 as lab
import a0d_formal_labels_resume_1205 as resume
import a3c_state_refresh_1205 as sr
h=ef.h
DS=('hotpotqa','musique')
TRAIN='advanced_v1/A0-D/formal_supervision_1205_v1/09fd40858b9fc2f1/report.json'
VAL='advanced_v1/A0-D/formal_val_supervision_1205_v1'
OLD='advanced_v1/A1-U/batch_features_1205_v1/a35777a99e5a0f43/report.json'
REFRESH='advanced_v1/A3-C/state_refresh_1205_v1/be412e0c378f6caa/report.json'
VERSION='formal-events-feature-plan-1205-v1'
need=ef.need
idx=ef.index
rows=lab.batch.rows

def read_source(rp,sp,n):
    d=h.read(rp);p=rp.parent;cfg=h.read(p/'config.json')
    need(d['config']==cfg and p.name==h.digest(cfg)[:16], 'config mismatch '+sp)
    need(d['status']==('FORMAL_SILVER_LABELS_COMPLETE' if sp=='train' else 'FORMAL_VAL_SILVER_LABELS_COMPLETE'),'labels not complete '+sp)
    need(cfg['schema_prompt']==lab.batch.PROMPT and cfg['label_prompt']==lab.PROMPT,'prompt mismatch')
    for k,v in cfg['helpers'].items():need(h.sha(Path(lab.__file__).parent/k)==v,'helper changed '+k)
    names=('schemas','snapshots','stages','actions','offline_feedback','excluded_paths','label_packets','snapshot_labels')
    a={}
    for k in names:
        f=p/(k+'.jsonl');need(h.sha(f)==d['output_sha256'][f.name],'export hash '+str(f));a[k]=rows(f)
    si=idx(a['schemas'],lambda r:r['qid']);ss=idx(a['snapshots'],lambda r:r['snapshot_id']);pp=idx(a['label_packets'],lambda r:r['snapshot_id']);ll=idx(a['snapshot_labels'],lambda r:r['snapshot_id'])
    need(len(si)==2*n and set(si)==set(cfg['selection']),'fixed cohort '+sp)
    need(all(r['split']==sp for k in names if k!='excluded_paths' for r in a[k]) and all(r.get('split',sp)==sp for r in a['excluded_paths']),'split mismatch '+sp)
    need(set(pp)==set(ll),'label coverage '+sp)
    rebuilt={s:lab.make_packet(si[r['qid']],r) for s,r in ss.items() if si[r['qid']]['status']=='auto_released_candidate'}
    need(rebuilt==pp,'packet rebuild '+sp)
    for sid,pk in pp.items():
        z=h.read(p/'labels'/(sid+'.json'));resume.check_record(z,pk)
        need({k:v for k,v in z.items() if k not in ('calls','failed_calls')}==ll[sid],'label export/shard mismatch '+sid)
    for ds in DS:
        su=d['summary'][ds];need(sum(r['dataset']==ds for r in si.values())==n and sum(r['dataset']==ds for r in ll.values())==su['labeled_snapshots'] and su['pending_label_calls']==0,'summary mismatch '+ds)
    return a,d

def events(a,sp):
    ll=idx(a['snapshot_labels'],lambda r:r['snapshot_id']);ss=idx(a['snapshots'],lambda r:r['snapshot_id']);si=idx(a['schemas'],lambda r:r['qid']);st=idx(a['stages'],lambda r:(r['qid'],r['stage']));aa=idx(a['actions'],lambda r:(r['qid'],r['stage']));ff=idx(a['offline_feedback'],lambda r:(r['qid'],r['stage']));need(aa.keys()==ff.keys(),'action feedback key mismatch');out=[];excluded=[]
    for key,x in aa.items():
        q,stage=key;y=ff[key];b,t=x['before_snapshot_id'],y['after_snapshot_id'];need(x['dataset']==y['dataset']==si[q]['dataset'] and x['split']==y['split']==sp and y['before_snapshot_id']==b,'action identity')
        need(st[q,x['before_stage']]['snapshot_id']==b and st[key]['snapshot_id']==t,'stage linkage')
        need(x['agent'] in x['legal_agents'] and x['remaining_budget']>0 and y['feedback_status'] in ('ok','no_evidence') and y['same_evidence']==(b==t),'invalid transition')
        need(b in ss and t in ss and ss[b]['qid']==ss[t]['qid']==q,'snapshot identity')
        if b not in ll or t not in ll:
            excluded.append(dict(qid=q,dataset=x['dataset'],split=sp,stage=stage,reason=si[q]['status']));continue
        u,v=ll[b],ll[t];p=u['payload'];p2=v['payload'];need(all(p[k]==p2[k] for k in ('question','facts','slots','bridge_slot_ids')),'schema drift')
        be={z['unit_id']:z for z in p['visible_evidence']};ae={z['unit_id']:z for z in p2['visible_evidence']};need(all(ae.get(k)==z for k,z in be.items()),'noncumulative evidence')
        out.append(dict(qid=q,split=sp,dataset=x['dataset'],stage=stage,round=x['round'],agent=x['agent'],before_snapshot_id=b,after_snapshot_id=t,same_evidence=b==t,feedback_status=y['feedback_status'],new_unit_ids=sorted(ae.keys()-be.keys()),policies={k:ef.pair_policy(u['policies'][k],v['policies'][k],p) for k in lab.POLICIES}))
    need(len(out)+len(excluded)==len(aa),'action accounting');return out,excluded

def features(root,data,args):
    step=ef.load_step09(root);old,_=ef.legacy_jobs(root,step)
    historical=[]
    for rel in (OLD,REFRESH):
        rp=root/rel;rep=h.read(rp);cfg=rep['config'];need(rep['complete'] and cfg['local_prompt']==step.LOCAL and cfg['checks_prompt']==ef.core.PROMPT and cfg['model']==ef.MODEL and cfg['endpoint']==ef.ENDPOINT and cfg['local_temperature']==.7 and cfg['checks_temperature']==0 and cfg['local_max_tokens']==2048 and cfg['checks_max_tokens']==4096,'historical feature protocol mismatch')
        fp=rp.parent/'online_features.jsonl';need(h.sha(fp)==rep['output_sha256'][fp.name],'historical feature export hash');historical.append((rp.parent,idx(rows(fp),lambda r:r['snapshot_id'])))
    plans=[];legacy={};reuse={}
    for sp,a in data.items():
        si=idx(a['schemas'],lambda r:r['qid'])
        for p in a['label_packets']:
            sid=p['snapshot_id'];s=si[p['qid']];j=old.get(sid)
            if j is not None:
                plan=ef.route(p,s,j,step)
            else:
                g,ids=ef.graph_for(p,s['structure'],False);plan=dict(qid=p['qid'],split=sp,dataset=p['dataset'],snapshot_id=sid,structure=s['structure'],public_payload=p['payload'],feature_graph=g,fact_to_feature_node=ids,route='fresh_unified_state',base13=None)
            if plan['base13'] is not None:legacy[sid]={n['id']:j['calls']['local_'+n['id']+'_0'] for n in plan['feature_graph']['nodes']}
            plans.append(plan)
            for folder,export in historical:
                if sid not in export:continue
                f=folder/'snapshots'/(sid+'.json');z=h.read(f)
                if z['plan_sha256']!=h.digest(plan):continue
                result=sr.finalize(plan,z['calls'],step,legacy.get(sid));plain={k:v for k,v in result.items() if k!='lexical_node_texts'}
                need(z['feature']==result or z['feature']==plain,'historical feature replay mismatch')
                need(all(export[sid].get(k)==v for k,v in plain.items()),'historical export mismatch')
                reuse[sid]=dict(plan_sha256=h.digest(plan),calls=z['calls'],feature=result,source='exact_historical_reuse');break
    cfg=dict(version=VERSION+'-a1',plans_sha256=h.digest(plans),model=ef.MODEL,endpoint=ef.ENDPOINT,local_prompt=step.LOCAL,checks_prompt=ef.core.PROMPT,local_temperature=.7,checks_temperature=0,local_max_tokens=2048,checks_max_tokens=4096,helpers={Path(m.__file__).name:h.sha(Path(m.__file__)) for m in (ef,ef.core,sr)})
    out=root/'advanced_v1/A1-U/formal_features_1205_v1'/h.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True);(out/'snapshots').mkdir(exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';need(not cp.exists() or h.read(cp)==cfg,'resume config mismatch');h.atomic(cp,cfg)
        records=dict(reuse)
        for p in plans:
            sid=p['snapshot_id'];f=out/'snapshots'/(sid+'.json')
            if f.exists():
                z=h.read(f);need(z['plan_sha256']==h.digest(p),'resume plan mismatch');tasks={t[0]:t for t in sr.feature_tasks(p,step)}
                for k,c in z['calls'].items():_,pr,pl,_,_=tasks[k];sr.parse_call(k,c,pr,pl,step)
                if 'feature' in z:need(z['feature']==sr.finalize(p,z['calls'],step,legacy.get(sid)),'resume feature mismatch')
                if sid in reuse:need(z==reuse[sid],'historical feature mismatch')
                records[sid]=z
            elif sid in reuse:h.atomic(f,reuse[sid])
        ef.atomic_lines(out/'feature_plans.jsonl',plans)
        def summary():
            ss={}
            for sp in ('train','val'):
                for ds in DS:
                    pp=[p for p in plans if p['split']==sp and p['dataset']==ds];sids=[p['snapshot_id'] for p in pp];done=[records[s]['feature'] for s in sids if 'feature' in records.get(s,{})];cc=[c for s in sids if s not in reuse for c in records.get(s,{}).get('calls',{}).values()]
                    ss[sp+'/'+ds]=dict(planned_snapshots=len(pp),exact_feature_reuse=sum(s in reuse for s in sids),legacy_base13=sum(s in legacy for s in sids),completed_snapshots=len(done),ready_snapshots=sum(f['status']=='feature_ready' for f in done),pending_calls=sum(len(sr.feature_tasks(p,step))-len(records.get(p['snapshot_id'],{}).get('calls',{})) for p in pp if 'feature' not in records.get(p['snapshot_id'],{})),new_recorded_calls=len(cc),new_reported_tokens=sum((c.get('usage') or {}).get('total_tokens') or 0 for c in cc),missing_usage=sum(type((c.get('usage') or {}).get('total_tokens'))!=int for c in cc))
            return ss
        ss=summary();pending=sum(v['pending_calls'] for v in ss.values());print(json.dumps(dict(status='FORMAL_A1_FEATURE_PREFLIGHT_PASS',summary=ss,pending_calls=pending,api_calls=0,output=str(out)),indent=2),flush=True)
        n=0;stop=None
        if args.live:
            need(args.max_new_calls>=pending,'cap below missing calls; no API started');need(os.environ.get('MARL_BASE_URL','').rstrip('/')==ef.ENDPOINT and os.environ.get('MARL_API_KEY') and os.environ.get('MARL_MODEL')==ef.MODEL and os.environ.get('MARL_MODEL_REVISION')==ef.MODEL,'frozen API environment required')
            (out/'failures').mkdir(exist_ok=True)
        try:
            if args.live:
                for p in plans:
                    sid=p['snapshot_id'];z=records.get(sid,dict(plan_sha256=h.digest(p),calls={},source='new_formal_snapshot'))
                    if 'feature' in z:continue
                    def save():h.atomic(out/'snapshots'/(sid+'.json'),z);records[sid]=z
                    for k,pr,pl,temp,mt in sr.feature_tasks(p,step):
                        if k in z['calls']:continue
                        cache=out/'cache'/sid;cache.mkdir(parents=True,exist_ok=True)
                        for attempt in range(2):
                            if n>=args.max_new_calls:stop='call_cap';break
                            client=step.SamplingClient(cache/(k+'.sqlite'),ef.ENDPOINT,ef.MODEL,ef.MODEL,os.environ['MARL_API_KEY'],max_tokens=mt,temperature=temp);cap=resume.Capture(client)
                            try:c=h.call(cap,ef.MODEL,pr,pl,lambda x:ef.check_parse(x,pl) if k=='checks' else step.valid(x,'local',pl))
                            finally:client.close()
                            n+=1
                            if c['status'] in ('transport_error','model_mismatch'):
                                detail=cap.error or {'kind':'unknown'};h.atomic(out/'failures'/(uuid.uuid4().hex+'.json'),dict(snapshot_id=sid,task=k,call=c,detail=detail))
                                if c['status']=='transport_error' and detail.get('kind')=='transient' and attempt==0:time.sleep(2);continue
                                stop='request_failure:'+str(detail.get('kind'));break
                            sr.parse_call(k,c,pr,pl,step);z['calls'][k]=c;save();break
                        if stop:break
                    if stop:break
                    z['feature']=sr.finalize(p,z['calls'],step,legacy.get(sid));save();print('features',p['split'],p['dataset'],sid[:12],z['feature']['status'],flush=True)
        finally:
            complete=all('feature' in records.get(p['snapshot_id'],{}) for p in plans);outputs={'feature_plans.jsonl':h.sha(out/'feature_plans.jsonl')}
            if complete:
                ff=[]
                for p in plans:
                    z=records[p['snapshot_id']];ff.append(dict(**{k:p[k] for k in ('qid','split','dataset','snapshot_id','structure','route')},**z['feature']))
                f=out/'online_features.jsonl';ef.atomic_lines(f,ff);outputs[f.name]=h.sha(f)
            rep=dict(config=cfg,status='FORMAL_A1_FEATURES_COMPLETE' if complete else 'FORMAL_A1_FEATURES_PARTIAL' if args.live else 'FORMAL_A1_FEATURE_PLAN_COMPLETE',complete=complete,stop_reason=stop,api_calls_this_run=n,summary=summary(),output_sha256=outputs,notes=['Public snapshot features only, no silver target or future reply in request. Exact historical plan and parsed responses replayed; invalid prior features not resampled. Transport failures preserved separately. No fallback model training or test access.'])
            h.atomic(out/'report.json',rep);print(json.dumps({k:v for k,v in rep.items() if k!='config'},indent=2),flush=True);print('FEATURE REPORT:',out/'report.json',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--val-report',type=Path);ap.add_argument('--self-test',action='store_true');ap.add_argument('--live',action='store_true');ap.add_argument('--max-new-calls',type=int,default=0);args=ap.parse_args()
    if args.self_test:ef.self_test();print('FORMAL_EVENT_RULE_TEST_PASS');return
    root=args.root.resolve();vs=[(root/args.val_report).resolve()] if args.val_report else [p for p in sorted((root/VAL).glob('*/report.json')) if h.read(p).get('status')=='FORMAL_VAL_SILVER_LABELS_COMPLETE'];need(len(vs)==1,'expected exactly one completed validation report; use --val-report');src={'train':root/TRAIN,'val':vs[0]};data={};hashes={};ee=[];excluded=[];cohort=[]
    for sp,n in [('train',250),('val',200)]:
        a,d=read_source(src[sp],sp,n);data[sp]=a;hashes[str(src[sp].relative_to(root))]=h.sha(src[sp]);e,b=events(a,sp);ee+=e;excluded+=b;cohort.extend(dict(qid=s['qid'],dataset=s['dataset'],split=sp,schema_status=s['status']) for s in a['schemas']);print('verified',sp,len(e),'joint events',flush=True)
    need(len({r['qid'] for r in cohort})==900,'cross-split or cross-dataset qid overlap')
    cfg=dict(version=VERSION,script_sha256=h.sha(Path(__file__)),sources=hashes,event_rules_sha256=h.sha(Path(ef.__file__)),label_rules_sha256=h.sha(Path(lab.__file__)))
    out=root/'advanced_v1/A0-D/formal_events_1205_v1'/h.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    stats=ef.event_summary(ee);coverage={}
    for k,g in stats.items():
        sp,ds=k.split('/')
        for pol,v in g['policies'].items():
            for event in ('B->M','M->S'):
                hits=[e for e in ee if e['split']==sp and e['dataset']==ds and any(f['state_event']==event for f in e['policies'][pol]['facts'])]
                v[event+'_distinct_snapshot_pairs']=len({(e['qid'],e['before_snapshot_id'],e['after_snapshot_id']) for e in hits})
                v[event+'_distinct_qids']=len({e['qid'] for e in hits})
    for sp in data:
        for ds in DS:
            k=sp+'/'+ds;g=[e for e in ee if e['split']==sp and e['dataset']==ds];p=[e for e in excluded if e['split']==sp and e['dataset']==ds];z=[r for r in data[sp]['excluded_paths'] if r['dataset']==ds];coverage[k]=dict(fixed_qids=sum(c['split']==sp and c['dataset']==ds for c in cohort),joint_events=len(g),fallback_action_records=len(p),unavailable_path_records=len(z),joint_qids=len({e['qid'] for e in g}))
    exports={'offline_events':ee,'fallback_actions':excluded,'cohort':cohort};files={}
    for k,v in exports.items():
        f=out/(k+'.jsonl');ef.atomic_lines(f,v);files[f.name]=h.sha(f)
    report=dict(status='FORMAL_EVENTS_COMPLETE',config=cfg,api_calls=0,human_approved=0,coverage=coverage,event_summary=stats,output_sha256=files,notes=['Both label policies retained. Distinct transitions deduplicated by qid and before/after snapshot; counts not distinct questions. Partial valid paths included, failed paths and fallback actions counted separately. No independent whole-question sufficiency; automatic silver only. No feature acquisition or model fitting.'])
    h.atomic(out/'report.json',report);print(json.dumps({k:v for k,v in report.items() if k!='config'},indent=2),flush=True);print('REPORT:',out/'report.json',flush=True)
    features(root,data,args)
if __name__=='__main__':main()
