#!/usr/bin/env python3
"""Frozen formal TRAIN trajectory acquisition. Default preflight; --live bounded.
Same common query and grounded feedback as A3-C development. No gold/test/answer calls.
Existing old graph reused only on identical initial observation. All branches collected offline.
"""
from __future__ import annotations
import argparse, copy, fcntl, hashlib, importlib.util, json, os, sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import a3c_unified_collect_1205 as u
VERSION='formal-train-common-query-1205-v1'
FORMAL='advanced_v1/A0-D/formal_data_1205_v1/3f896f9b23512f58'
OLD_RAW=('pilot_step07_raw/ec063284ead084f9/report.json','train_supervision_ready/48cb3e1124b37ee3/report.json')
DS=('hotpotqa','musique')
PRIOR_EXCLUDED=('provider_rejected','provider_excluded','excluded_transport','blocked_transport')
def need(x,m):
    if not x: raise ValueError(m)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf8'))
def idx(rr):
    out={}
    for r in rr:
        q=r['qid'];need(q not in out,'duplicate qid '+q);out[q]=r
    return out
def load_index(path):
    with path.open(encoding='utf8') as f:return idx(json.loads(l) for l in f if l.strip())
def graph_check(raw,r,p):
    need(r['initial_observation']==raw.initial_obs(p) and r['initial_units']==raw.units(raw.initial_obs(p)), 'old graph initial observation differs '+r['qid'])
    n=r['nodes'];g=r['graph_id']
    if n is not None:
        need(raw.ref.step.validate_graph(raw.core.canonical({'nodes':n}))==n,'old graph invalid')
        need(g==raw.pilot.digest({'version':raw.ref.VERSION,'qid':r['qid'],'nodes':n}),'old graph ID mismatch '+r['qid'])
    return n,g

def row_for(raw,p,d,graph):
    r=raw.row_for(p['qid'],d,p,graph['nodes'],graph['graph_id']);r=u.make_row(raw,r,p);r.update(split='train',source_status=graph.get('source_status',graph.get('status','frozen_graph')),status='planned')
    if graph.get('source_status') in PRIOR_EXCLUDED:r['status']='prior_excluded'
    return r

def collect_train(raw,row,pub,priv,model,factory,save):
    """Same common query, feedback, and replay as unified dev collector; omit answers."""
    def guard(rec,stage):
        if rec is None:return
        if 'data_inspection_failed' in str(rec.get('reason','')) or rec.get('finish_reason')=='content_filter' or rec.get('status')=='provider_rejected':
            row.update(status='provider_rejected',disposition={'stage':stage,'reason':rec.get('reason')});save();raise u.Quarantine(stage)
        if rec['status'] in raw.FATAL or rec.get('reason')=='served model mismatch' or rec.get('served_model') not in (None,model):
            row.update(status='blocked_transport',disposition={'stage':stage,'reason':rec.get('reason')});save();raise u.Blocked(stage)
    def call(owner,key,stage,kind,fn):
        if owner[key] is None:
            c=factory(row['qid'],stage,kind)
            try:owner[key]=fn(c)
            finally:c.close()
            save()
        rec=owner[key];guard(rec,stage);return rec
    def query(owner,obs,stage):
        p=u.payload(raw,row,obs)
        rec=call(owner,'query_common',stage,'query',lambda c:raw.text_call(c,u.QUERY,p,model,raw.r1.parse_query,'query'))
        need(rec['input']==p,'stored query input mismatch');return rec
    def feedback(owner,obs,qr,stage,fn):
        owner['query']=dict(status='ok',query=qr['query'],common_prompt_sha256=qr['prompt_sha256']);save()
        f=call(owner,'feedback',stage,'feedback',fn)
        need(f['query']==qr['query'] and f['agent_id']==owner['agent_id'] and f['observation_before']==obs,'feedback input mismatch')
        if f['status'] in u.GOOD:raw.set_evidence(owner);save()
        return f
    try:
        for st,rec in u.records(row):guard(rec,st)
        obs0=raw.initial_obs(pub);q0=query(row,obs0,'t0_query')
        if q0['status']=='ok':
            for b in row['branches']:
                a=b['agent_id'];s='R1_'+a
                f=feedback(b,obs0,q0,s+'_feedback',lambda c:raw.r1.feedback(pub,priv,a,q0['query'],c,model))
                if f['status'] in u.GOOD:raw.r2.replay(pub,priv,f,model)
            for b in row['branches']:
                f=b['feedback'];a=b['agent_id'];s='R1_'+a
                if not f or f['status'] not in u.GOOD:continue
                obs1=f['observation_after'];q1=query(b,obs1,s+'_query')
                if q1['status']!='ok':continue
                for p in b['paths']:
                    a2=p['agent_id'];st='R2_'+a+'_'+a2
                    def run(c):return raw.r2.feedback(raw.r2.replay(pub,priv,f,model),a2,q1['query'],c,model)
                    f2=feedback(p,obs1,q1,st+'_feedback',run)
                    if f2['status'] not in u.GOOD:continue
                    env=raw.r2.replay(pub,priv,f,model)
                    class Replay:
                        def complete(self,m):
                            need(raw.pilot.digest(m)==f2['request_sha256'],'R2 request hash mismatch')
                            return SimpleNamespace(content=f2['raw_reply'],usage=f2['usage'],cache_hit=False,served_model=model,finish_reason='stop')
                    z=env.query(a2,q1['query'],Replay());need(z['status']==f2['status'] and z['evidence']==f2['verified_evidence'] and env.observation()==f2['observation_after'],'R2 replay mismatch')
        row['status']='attempted';save()
    except u.Quarantine:pass

def self_test(raw):
    q='toy';pub=dict(qid=q,question='Where was the director of X born?',budget=2,initial_evidence=[dict(doc_id='e00',title='X',text='X is a film.')],candidates=[dict(agent_id=a,documents=[dict(doc_id='e0'+str(i),title=a)]) for i,a in enumerate(u.AGENTS,1)])
    priv=dict(qid=q,agents={a:[dict(doc_id='e0'+str(i),title=a,text={'B':'Y directs X.','C':'Y was born in Z.','D':'SECRET D'}[a])] for i,a in enumerate(u.AGENTS,1)})
    ns=[dict(id='s01',question='Who directs X?',depends_on=[]),dict(id='s02',question='Where was [[s01]] born?',depends_on=['s01'])];g=dict(nodes=ns,graph_id='toy');row=row_for(raw,pub,'hotpotqa',g);seen=[]
    class Stub:
        def __init__(self,s,k):self.s,self.k=s,k
        def close(self):pass
        def complete(self,m):
            seen.append((self.s,self.k));x=json.loads(m[1]['content'])
            if self.k=='query':
                assert 'candidate' not in x and len(x['candidates'])==x['remaining_budget']+1 and all(set(d)=={'doc_id','title'} for c in x['candidates'] for d in c['documents'])
                v={'query':'Where was Y born?' if any(t['text']=='Y directs X.' for t in x['visible_evidence']) else 'Who directs X?'}
            else:
                assert self.k=='feedback';d=x['documents'][0];v={'evidence':[dict(doc_id=d['doc_id'],quote=d['text'])] if d['title']=='B' or (d['title']=='C' and 'Y' in x['query']) else []}
            return SimpleNamespace(content=raw.core.canonical(v),usage={'total_tokens':10},cache_hit=False,served_model='online',finish_reason='stop',response_id=self.s)
    fac=lambda q,s,k:Stub(s,k)
    collect_train(raw,row,pub,priv,'online',fac,lambda:None)
    assert len(seen)==13 and Counter(k for s,k in seen)=={'query':4,'feedback':9} and row['status']=='attempted' and row['split']=='train'
    assert row['branches'][0]['query_common']['query']=='Where was Y born?'
    assert all(b['answer'] is None and all(p['answer'] is None for p in b['paths']) for b in row['branches'])
    collect_train(raw,row,pub,priv,'online',fac,lambda:None);assert len(seen)==13
    print('FORMAL_TRAIN_COLLECT_SELF_TEST_PASS: 13 mock calls, exact branch replay, resume, no answers or API')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--formal',type=Path);ap.add_argument('--train-size',type=int,choices=(100,250,500,1000),default=250);ap.add_argument('--live',action='store_true');ap.add_argument('--max-new-calls',type=int,default=0);ap.add_argument('--self-test',action='store_true');a=ap.parse_args();root=a.root.resolve();raw=u.setup(root)
    if a.self_test:self_test(raw);return
    need(sha(Path(u.__file__))=='36c4cee8630d51366ee42472ae138b114028b73011893c20a382421d1e294ae2','unified helper differs from development source');formal=(a.formal or root/FORMAL).resolve();fr=read(formal/'report.json');need(fr['summary']['status']=='FORMAL_DATA_FREEZE_PASS','formal freeze report not PASS')
    fm=read(formal/'environments/manifest.json');need(fm['n']==3400 and fm['config']['schema_version']=='formal-2.1','formal environment manifest')
    sources={};pub={};private={};learning=read(formal/'learning_curve_qids.json');old={}
    for rel in ('learning_curve_qids.json','environments/manifest.json','data_processed/manifest.json'):
        need(sha(formal/rel)==fr['output_sha256'][rel],'formal hash '+rel)
    for rel in OLD_RAW:
        p=root/rel;rep=read(p);sources[rel]=sha(p)
        for r in rep['records']:
            need(r['split']=='train' and r['qid'] not in old,'old train graph cohort mismatch');old[r['qid']]=r
    need(len(old)==200,'expected 200 old train rows')
    selected={};old_graph={};allq=set()
    for d in DS:
        rel=f'{d}/train/public.jsonl';p=formal/'environments'/rel;need(sha(p)==fm['files_sha256'][rel] and sha(p)==fr['output_sha256']['environments/'+rel],'public hash '+rel);pub[d]=load_index(p)
        l=learning[d];need(len(pub[d])==1000 and set(l['1000'])==set(pub[d]) and all(l[str(n)]==l['1000'][:n] for n in (100,250,500,1000)),'nested cohort mismatch '+d)
        need(not allq&set(pub[d]),'train qid overlap');allq.update(pub[d]);selected[d]=l[str(a.train_size)]
        for q in l['1000']:
            if q in old:
                n,g=graph_check(raw,old[q],pub[d][q]);old_graph[q]=dict(nodes=n,graph_id=g,source='historical_train_graph',source_status=old[q]['status'])
    need(len(old_graph)==200,'old train reuse mismatch')
    hist=root/u.RAW;need(sha(hist)==u.RAW_SHA,'frozen endpoint source mismatch');hc=read(hist)['config'];sources[u.RAW]=sha(hist)
    for rel,h in hc['dependencies'].items():need(sha(root/rel)==h,'original source changed '+rel)
    need(sha(root/'07_collect_raw_trajectories.py')==hc['script_sha256'],'raw collector source changed')
    cfg=dict(version=VERSION,formal_report_sha256=sha(formal/'report.json'),formal_environment_sha256=sha(formal/'environments/manifest.json'),source_sha256=sources,script_sha256=sha(Path(__file__)),unified_helper_sha256=sha(Path(u.__file__)),dependencies=hc['dependencies'],online_model=hc['online_model'],online_revision=hc['online_revision'],base_url=hc['base_url'],query_prompt=u.QUERY,feedback_prompt=raw.ref.step.EXTRACT_SYSTEM,original_graph_prompt=raw.ref.DECOMPOSE,limits={'decompose':1536,'query':raw.LIMITS['query'],'feedback':raw.LIMITS['feedback']},temperature=0,enable_thinking=False,answers_collected=False,split='train')
    digest=raw.pilot.digest(cfg);out=root/'advanced_v1/A0-D/formal_train_collect_1205_v1'/digest[:16]
    def path(q):return out/'checkpoints'/(q+'.json')
    def restore(q,d):
        p=path(q)
        if p.exists():
            z=read(p);need(z['config_digest']==digest and z['qid']==q and z['dataset']==d,'checkpoint identity')
            if z['row'] is not None:need(z['row']['split']=='train' and z['row']['initial_observation']==raw.initial_obs(pub[d][q]),'checkpoint observation mismatch')
            return z
        return dict(config_digest=digest,qid=q,dataset=d,graph=copy.deepcopy(old_graph.get(q)),row=None)
    def pending(z):
        if z['row'] is not None and z['row']['status'] in ('attempted','provider_rejected','prior_excluded'):return 0
        if z['graph'] is not None and z['graph'].get('status') in raw.FATAL:raise ValueError('stored decomposition transport failure '+z['qid'])
        if z['row'] is not None and z['row']['status']=='blocked_transport':raise ValueError('stored trajectory transport failure '+z['qid'])
        return int(z['graph'] is None)+(13 if z['row'] is None else sum(rec is None for st,rec in u.records(z['row']) if not st.endswith('_answer')))
    def report(zs,status,calls):
        summary={}
        for d in DS:
            sub=[z for z in zs if z['dataset']==d];rr=[z['row'] for z in sub if z['row'] is not None];s=u.summary(rr)[d];s['selected_qids']=len(sub);s['not_started']=len(sub)-len(rr);s['old_graph_reused']=sum(z['graph'] is not None and z['graph'].get('source')=='historical_train_graph' for z in sub);s['new_graph_calls']=sum(z['graph'] is not None and z['graph'].get('source')=='new_decomposition' for z in sub);s['new_graph_tokens']=sum((z['graph'].get('usage') or {}).get('total_tokens',0) or 0 for z in sub if z['graph'] is not None and z['graph'].get('source')=='new_decomposition');s['new_graph_missing_usage']=sum(not isinstance((z['graph'].get('usage') or {}).get('total_tokens'),int) for z in sub if z['graph'] is not None and z['graph'].get('source')=='new_decomposition');summary[d]=s
        rep=dict(status=status,config=cfg,train_size=a.train_size,api_calls_this_run=calls,summary=summary,notes=['Training raw common-query acquisition only; no gold, test, silver labels or branch answers.','Old graph reuse; old candidate-specific replies not pooled.','New original tentative graph is question-only; independent advanced schema from initial visible evidence is a subsequent stage.','Invalid calls retained; complete acquisition does not imply all paths valid.'])
        if a.live:
            # A small index references per-qid checkpoints; no huge repeated raw report in memory/on terminal.
            index=[dict(qid=z['qid'],dataset=z['dataset'],checkpoint=str(path(z['qid']).relative_to(out)),sha256=sha(path(z['qid']))) for z in zs if path(z['qid']).exists()]
            rep['checkpoint_index']=index;rp=out/f'train_{a.train_size}_report.json';raw.pilot.atomic_json(rp,rep);print('REPORT:',rp)
        print(json.dumps({k:v for k,v in rep.items() if k not in ('config','checkpoint_index')},ensure_ascii=False,indent=2))
    def load():return [restore(q,d) for d in DS for q in selected[d]]
    zs=load();upper=sum(pending(z) for z in zs);print(json.dumps(dict(status='FORMAL_TRAIN_COLLECT_PREFLIGHT_PASS',train_size=a.train_size,selected_qids=len(zs),pending_logical_call_upper_bound=upper,by_dataset={d:sum(pending(z) for z in zs if z['dataset']==d) for d in DS},api_calls=0,output=str(out)),indent=2),flush=True)
    if not a.live:return
    need(a.max_new_calls>=upper,'call cap below full selected prefix upper bound; no API started')
    base,model,rev,key=(os.environ.get(k,'').strip() for k in ('MARL_BASE_URL','MARL_MODEL','MARL_MODEL_REVISION','MARL_API_KEY'));need(key and (base,model,rev)==(cfg['base_url'],cfg['online_model'],cfg['online_revision']),'frozen endpoint/model/revision required')
    for d in DS:
        rel=f'{d}/train/private_env_only.jsonl';p=formal/'environments'/rel;need(sha(p)==fm['files_sha256'][rel] and sha(p)==fr['output_sha256']['environments/'+rel],'private hash '+rel);private[d]=load_index(p);need(set(private[d])==set(pub[d]),'private qid mismatch')
        # Validate actual environment constructors before any paid calls.
        for q in selected[d]:raw.ref.step.GroundedEnvironment(pub[d][q],private[d][q])
    out.mkdir(parents=True,exist_ok=True);calls=0
    with (out/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);zs=load();need(sum(pending(z) for z in zs)<=a.max_new_calls,'cap exceeded')
        def factory(q,s,k):
            nonlocal calls
            need(calls<a.max_new_calls,'call cap reached');calls+=1
            return raw.pilot.StructuredClient(out/'cache'/q/(s+'.sqlite'),base,model,rev,key,max_tokens=cfg['limits'][k])
        try:
            for i,z in enumerate(zs,1):
                if pending(z)==0:continue
                q,d=z['qid'],z['dataset'];p=pub[d][q];save=lambda:raw.pilot.atomic_json(path(q),z)
                if z['graph'] is None:
                    c=factory(q,'decompose','decompose')
                    try:g=raw.ref.decompose(p,c,model)
                    finally:c.close()
                    g['source']='new_decomposition';z['graph']=g;save()
                    if g['status'] in raw.FATAL:raise u.Blocked('decompose '+q)
                    if 'data_inspection_failed' in str(g.get('reason','')) or g.get('finish_reason')=='content_filter':
                        z['row']=row_for(raw,p,d,g);z['row']['status']='provider_rejected';save();continue
                if z['row'] is None:z['row']=row_for(raw,p,d,z['graph']);save()
                if z['row']['status']=='prior_excluded':continue
                collect_train(raw,z['row'],p,private[d][q],model,factory,save)
                print(f'{i}/{len(zs)} {d} {q} {z["row"]["status"]} logical_calls={calls}',flush=True)
        finally:
            done=all(z['row'] is not None and z['row']['status'] in ('attempted','provider_rejected','prior_excluded') for z in zs)
            report(zs,'FORMAL_TRAIN_COLLECT_COMPLETE' if done else 'FORMAL_TRAIN_COLLECT_PARTIAL',calls)
if __name__=='__main__':main()
