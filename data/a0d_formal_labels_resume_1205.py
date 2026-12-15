#!/usr/bin/env python3
"""Resume the existing 250/train formal silver labels, preserving frozen protocol/config.
Do not rerun structure or communication. Keep incomplete/transport failures out of dual labels.
Default preflight is read-only; --live is required for any request. Linux flock matches original writer.
"""
import argparse, collections, copy, fcntl, json, os, re, shutil, sys, time, uuid, urllib.error
from pathlib import Path
import a0d_formal_supervision_1205 as orig
h=orig.h; lab=orig.lab; batch=orig.batch
DEFAULT='advanced_v1/A0-D/formal_supervision_1205_v1/09fd40858b9fc2f1'
KNOWN='d5314a5419344ba75b74e863221b3afe5b01371fc4aa98b35e89d8d6433dca4c'
DS=orig.DS
need=orig.need

def safe_error(exc):
    # Never record exception bodies, credentials, URLs or prompts beyond the original frozen input.
    m=re.fullmatch(r'API HTTP (\d{3}); provider code=([A-Za-z0-9_.-]{1,120})',str(exc))
    if m:
        code=int(m[1]); tag=m[2];low=tag.lower()
        if code in (401,402,403,404) or any(x in low for x in ('quota','balance','payment','insufficient','unauthorized','apikey','accessdenied')): kind='global'
        elif code in (408,409,425,429,500,502,503,504):kind='transient'
        elif 400<=code<500:kind='item'
        else:kind='unknown'
        return dict(kind=kind,http_status=code,provider_code=tag)
    if isinstance(exc,(TimeoutError,ConnectionError,urllib.error.URLError,OSError)) and not isinstance(exc,(FileNotFoundError,PermissionError)):
        return dict(kind='transient',exception_type=type(exc).__name__)
    return dict(kind='unknown',exception_type=type(exc).__name__)

class Capture:
    def __init__(self,client):self.client=client;self.error=None
    def complete(self,msg):
        try:return self.client.complete(msg)
        except Exception as exc:self.error=safe_error(exc);raise

def request(client,p,m):
    cap=Capture(client);c=h.call(cap,m,lab.PROMPT,p['payload'],lambda x:lab.parse(x,p['payload']))
    if c['status']=='transport_error':c['transport_detail']=cap.error or {'kind':'unknown'}
    return c

def check_record(r,p):
    need(all(r.get(k)==v for k,v in p.items()),'label shard identity mismatch '+p['snapshot_id'])
    need(isinstance(r.get('calls'),dict),'missing calls map')
    for m,c in r['calls'].items():
        need(m in lab.MODELS,'unexpected model');orig.provenance(c,lab.PROMPT,p['payload'],m)
        if c['status']=='ok':need(c['parsed']==lab.parse(json.loads(c['raw_reply']),p['payload']),'label parse mismatch')
    if 'policies' in r:
        need(set(r['calls'])==set(lab.MODELS) and r['policies']=={pol:lab.merge(p['payload'],r['calls'],pol) for pol in lab.POLICIES},'existing merge mismatch')

def merge_if_complete(p,r,f):
    if set(r['calls'])==set(lab.MODELS) and 'policies' not in r:
        r['policies']={pol:lab.merge(p['payload'],r['calls'],pol) for pol in lab.POLICIES};h.atomic(f,r)

def load(out):
    rep=h.read(out/'report.json');conf=h.read(out/'config.json');need(rep['config']==conf,'report/config mismatch')
    need(conf['version']==orig.VERSION and conf['train_size']==250 and out.name==h.digest(conf)[:16],'wrong frozen run')
    need(conf['script_sha256']==h.sha(Path(orig.__file__)) and conf['schema_prompt']==batch.PROMPT and conf['label_prompt']==lab.PROMPT,'frozen protocol mismatch')
    for name,sha in conf['helpers'].items():need(h.sha(Path(orig.__file__).parent/name)==sha,'helper hash mismatch '+name)
    for name,sha in rep['output_sha256'].items():
        if name=='snapshot_labels.jsonl':continue # derived export; shards are authoritative after interrupted write
        need(h.sha(out/name)==sha,'source export hash mismatch '+name)
    schemas=orig.idx(batch.rows(out/'schemas.jsonl'),lambda r:r['qid']);ss=batch.rows(out/'snapshots.jsonl');pp=batch.rows(out/'label_packets.jsonl')
    rebuilt=sorted((lab.make_packet(schemas[s['qid']],s) for s in ss if schemas[s['qid']]['status']=='auto_released_candidate'),key=lambda p:(p['dataset'],p['qid'],p['snapshot_id']))
    need(pp==rebuilt and len(pp)==1124 and collections.Counter(p['dataset'] for p in pp)=={'hotpotqa':647,'musique':477},'unexpected frozen packet cohort')
    need(all(p['split']=='train' for p in pp) and set(schemas)==set(conf['selection']) and len(schemas)==500,'train cohort mismatch')
    pi=orig.idx(pp,lambda p:p['snapshot_id']);rows={}
    for f in (out/'labels').glob('*.json'):need(f.stem in pi,'unexpected label shard '+f.name)
    for p in pp:
        sid=p['snapshot_id'];f=out/'labels'/f'{sid}.json';r=h.read(f) if f.exists() else dict(**p,calls={});check_record(r,p);rows[sid]=r
    return rep,pp,rows

def historical_failures(out,pi):
    files=sorted(out.glob('label_failure*.json'));result=[]
    for f in files:
        x=h.read(f);sid=x['snapshot_id'];m=x['model'];c=x['call'];need(sid in pi and m in lab.MODELS and c['status'] in ('transport_error','model_mismatch'),'unexpected historical failure')
        p=pi[sid];need(c['input']==p['payload'] and c['prompt_sha256']==h.digest([{'role':'system','content':lab.PROMPT},{'role':'user','content':h.canonical(p['payload'])}]),'failure provenance mismatch')
        result.append(dict(file=f.name,sha256=h.sha(f),snapshot_id=sid,model=m,call=c))
    return result

def counts(pp,rows,quarantine):
    return {d:dict(planned=sum(p['dataset']==d for p in pp),completed=sum(p['dataset']==d and 'policies' in rows[p['snapshot_id']] for p in pp),quarantined=sum(p['dataset']==d and p['snapshot_id'] in quarantine and 'policies' not in rows[p['snapshot_id']] for p in pp),pending_calls=sum(2-len(rows[p['snapshot_id']]['calls']) for p in pp if p['dataset']==d and p['snapshot_id'] not in quarantine)) for d in DS}

def process(out,pp,rows,quarantine,factory,cap,save_failure,save_quarantine,sleeper=time.sleep,progress=None):
    """Bounded attempts including cache hits. Only call missing models. Quarantine per snapshot; circuit breaker on consecutive failed snapshots."""
    clients={};attempts=0;consecutive=0;stop=None
    try:
        for p in pp:
            sid=p['snapshot_id'];r=rows[sid];f=out/'labels'/f'{sid}.json'
            if 'policies' in r or sid in quarantine:continue
            merge_if_complete(p,r,f)
            if 'policies' in r:continue
            failed=False
            for m in lab.MODELS:
                if m in r['calls']:continue
                if attempts>=cap:stop='attempt_cap';break
                if m not in clients:clients[m]=factory(m)
                for i in range(2):
                    if attempts>=cap:stop='attempt_cap';break
                    c=request(clients[m],p,m);attempts+=1
                    if progress is not None:progress['attempts']=attempts
                    if c['status'] not in ('transport_error','model_mismatch'):
                        orig.provenance(c,lab.PROMPT,p['payload'],m);r['calls'][m]=c;r['label_source']='new';h.atomic(f,r);break
                    save_failure(p,m,c)
                    kind=c.get('transport_detail',{}).get('kind','unknown')
                    print('label_failure',p['dataset'],sid[:12],m,c['status'],c.get('transport_detail',{}),flush=True)
                    if c['status']=='model_mismatch' or kind=='global':stop='global_or_model_failure';break
                    if kind=='transient' and i==0 and attempts<cap:
                        sleeper(10);continue
                    if kind=='transient' and i==0 and attempts>=cap:stop='attempt_cap';break
                    # Do not convert failure to a negative label or synthesize a model response.
                    quarantine[sid]=dict(reason='isolated_transport_failure',model=m,detail=c.get('transport_detail',{}));save_quarantine(quarantine);failed=True;break
                if stop or failed:break
            if stop:break
            if failed:
                consecutive+=1
                if consecutive>=3:stop='circuit_breaker_three_consecutive_failed_snapshots';break
            else:
                merge_if_complete(p,r,f);need('policies' in r,'unexpected incomplete snapshot');consecutive=0
                print('labels',p['dataset'],p['qid'],sid[:12],flush=True)
    finally:
        for client in clients.values():client.close()
    return attempts,stop

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--live',action='store_true');ap.add_argument('--max-label-calls',type=int,default=950);a=ap.parse_args();need(0<=a.max_label_calls<=950,'allowed attempt cap 0..950');root=a.root.resolve();out=root/DEFAULT;need(out.is_dir(),'missing existing run directory')
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);rep,pp,rows=load(out);pi={p['snapshot_id']:p for p in pp};old=historical_failures(out,pi)
        qpath=out/'label_resume_quarantine.json';quarantine=h.read(qpath) if qpath.exists() else {};need(set(quarantine)<=set(pi),'unknown quarantined snapshot')
        # Same snapshot already failed twice according to user logs. No third automatic request.
        known=[x for x in old if x['snapshot_id']==KNOWN];need(known or KNOWN in quarantine,'expected failure record missing; stop without calls')
        need(not any(x['call']['status']=='model_mismatch' for x in old),'historical model mismatch needs explicit inspection')
        if 'policies' not in rows[KNOWN]:quarantine.setdefault(KNOWN,dict(reason='repeated_failure_previously_observed',model=known[-1]['model'] if known else None,source_files=[x['file'] for x in known]))
        print(json.dumps(dict(status='FORMAL_LABEL_RESUME_PREFLIGHT_PASS',output=str(out),summary=counts(pp,rows,quarantine),quarantined_snapshot_ids=list(quarantine),api_calls=0,max_logical_attempts=a.max_label_calls),indent=2),flush=True)
        if not a.live:return
        need(os.environ.get('MARL_BASE_URL','').strip().rstrip('/')==batch.ENDPOINT and os.environ.get('MARL_API_KEY'),'configure frozen MARL API')
        need(not (out/'schema_failure.json').exists(),'unexpected schema failure');raw=orig.unified.setup(root)
        logdir=out/'label_resume_attempt_failures';logdir.mkdir(exist_ok=True)
        backup=out/'report_before_label_resume.json';
        if not backup.exists():shutil.copy2(out/'report.json',backup)
        h.atomic(qpath,quarantine)
        def save_failure(p,m,c):h.atomic(logdir/(uuid.uuid4().hex+'.json'),dict(snapshot_id=p['snapshot_id'],dataset=p['dataset'],model=m,call=c))
        def factory(m):return raw.pilot.StructuredClient(out/(m+'.sqlite'),batch.ENDPOINT,m,m,os.environ['MARL_API_KEY'],max_tokens=4096)
        attempts=0;stop=None;progress={'attempts':0}
        try:attempts,stop=process(out,pp,rows,quarantine,factory,a.max_label_calls,save_failure,lambda q:h.atomic(qpath,q),progress=progress)
        except BaseException:
            stop='interrupted_or_unexpected_exception';raise
        finally:
            attempts=progress['attempts']
            done=[r for r in rows.values() if 'policies' in r];orig.lines(out/'snapshot_labels.jsonl',[{k:v for k,v in r.items() if k not in ('calls','failed_calls')} for r in done]);summary=copy.deepcopy(rep['summary']);newfail=[h.read(p) for p in sorted(logdir.glob('*.json'))];cc=counts(pp,rows,quarantine)
            for d in DS:
                ls=[r for r in rows.values() if r['dataset']==d];newl=[c for r in ls if r.get('label_source')=='new' for c in r['calls'].values()];fail=[x['call'] for x in old if pi[x['snapshot_id']]['dataset']==d]+[x['call'] for x in newfail if x['dataset']==d]
                def cost(cs):return dict(calls=len(cs),reported_tokens=sum((c.get('usage') or {}).get('total_tokens') or 0 for c in cs),missing_usage=sum(not isinstance((c.get('usage') or {}).get('total_tokens'),int) for c in cs))
                summary[d].update(labeled_snapshots=cc[d]['completed'],reused_label_snapshots=sum(r.get('label_source')=='historical_exact' for r in ls),pending_label_calls=cc[d]['pending_calls'],quarantined_snapshots=cc[d]['quarantined'],missing_model_labels_in_quarantine=sum(2-len(r['calls']) for r in ls if r['snapshot_id'] in quarantine and 'policies' not in r),label_new_cost=cost(newl),transport_failure_records_cost=cost(fail))
            status='FORMAL_SILVER_LABELS_COMPLETE' if len(done)==len(pp) else 'FORMAL_SILVER_LABELS_PARTIAL_QUARANTINED' if all(x['pending_calls']==0 for x in cc.values()) else 'FORMAL_SILVER_LABELS_RESUME_INCOMPLETE'
            rep.update(status=status,api_calls_this_run=attempts,new_schema_calls_this_run=0,new_label_calls_this_run=attempts,summary=summary,resume=dict(script_sha256=h.sha(Path(__file__)),stop_reason=stop,quarantine=quarantine,historical_failure_files=[{k:v for k,v in x.items() if k!='call'} for x in old],new_failure_records=len(newfail),attempt_cap=a.max_label_calls,dual_label_complete=len(done)==len(pp)))
            rep['output_sha256']['snapshot_labels.jsonl']=h.sha(out/'snapshot_labels.jsonl');h.atomic(out/'report.json',rep);print(json.dumps({k:v for k,v in rep.items() if k!='config'},indent=2,ensure_ascii=False),flush=True);print('REPORT:',out/'report.json',flush=True)
if __name__=='__main__':main()
