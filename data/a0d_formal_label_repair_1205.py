#!/usr/bin/env python3
"""Repair only seven missing model responses in the four known network quarantines.
Read-only raw-trajectory audit before any paid call; no changes to raw trajectories.
No retries on a fresh transport failure. Keep original prompt, model, cache and run.
"""
import argparse, copy, collections, fcntl, json, os, shutil, uuid
from pathlib import Path
import a0d_formal_labels_resume_1205 as r
h=r.h; orig=r.orig; lab=r.lab; batch=r.batch; need=r.need
TARGETS={
'd5314a5419344ba75b74e863221b3afe5b01371fc4aa98b35e89d8d6433dca4c',
'd93359a08e0820e6729ea414357c436ee31b9248405bb77b330b55140581d7f6',
'f5cab1d42ec03eae7d2fc61c0e6ea5212ef035e6e80d59da80f8d3c268e9e7e2',
'305981ec6620dea3a9f5f67ae04182635aab325f730bddd4329d3ae9cf77a9a3'}

def raw_audit(root,conf):
    paths=[p for p in (root/'advanced_v1/A0-D/formal_train_collect_1205_v1').glob('*/train_250_report.json') if h.sha(p)==conf['raw_report_sha256']]
    need(len(paths)==1,'frozen raw report not found or ambiguous; no calls')
    rp=paths[0];rr=h.read(rp);ix=rr['checkpoint_index'];need(len(ix)==500 and {x['qid'] for x in ix}==set(conf['selection']),'raw cohort mismatch')
    counts={d:collections.Counter() for d in r.DS};issues=[]
    for it in ix:
        p=(rp.parent/it['checkpoint']).resolve();need(p.is_relative_to(rp.parent.resolve()) and h.sha(p)==it['sha256'],'raw checkpoint changed '+it['qid']);z=h.read(p);row=z['row'];d=it['dataset'];need(z['qid']==row['qid']==it['qid'] and z['dataset']==row['dataset']==d,'raw checkpoint identity')
        counts[d]['qid_'+row['status']]+=1
        for stage,c in orig.unified.records(row):
            if c is None:continue
            st=c['status'];counts[d]['call_'+st]+=1
            if st not in ('ok','no_evidence'):
                issues.append(dict(dataset=d,qid=it['qid'],stage=stage,status=st,question_status=row['status'],usage_known=isinstance((c.get('usage') or {}).get('total_tokens'),int),content_filter=c.get('finish_reason')=='content_filter' or 'data_inspection_failed' in str(c.get('reason',''))))
    return dict(raw_report=str(rp.relative_to(root)),raw_report_sha256=h.sha(rp),by_dataset={d:dict(v) for d,v in counts.items()},non_success_records=issues,notes=['Read-only current 250/train raw audit. No historical development run audit; no private corpus read. A provider refusal is not automatically a network failure.'])

def tasks(pp,rows,q):
    need(set(q)<=TARGETS,'unexpected quarantine; stop')
    missing=[(p,m) for p in pp for m in lab.MODELS if m not in rows[p['snapshot_id']]['calls']]
    need(all(p['snapshot_id'] in TARGETS and p['dataset']=='hotpotqa' for p,m in missing),'unexpected missing label; stop')
    need(all(p['snapshot_id'] in q for p,m in missing),'missing task outside active quarantine')
    need(len(missing)<=7,'more than seven missing; stop')
    return missing

def cost(cs):
    return dict(calls=len(cs),reported_tokens=sum((c.get('usage') or {}).get('total_tokens') or 0 for c in cs),missing_usage=sum(not isinstance((c.get('usage') or {}).get('total_tokens'),int) for c in cs))

def repair(out,pp,rows,q,missing,factory,savefail,saveq,progress):
    clients={}
    try:
        for p,m in missing:
            sid=p['snapshot_id'];row=rows[sid];f=out/'labels'/f'{sid}.json'
            if m not in clients:clients[m]=factory(m)
            progress['attempts']+=1
            c=r.request(clients[m],p,m)
            if c['status'] in ('transport_error','model_mismatch'):
                savefail(p,m,c);progress['stop']='fresh_transport_or_model_failure';print('STOP',sid[:12],m,c['status'],c.get('transport_detail',{}),flush=True);break
            orig.provenance(c,lab.PROMPT,p['payload'],m);row['calls'][m]=c;row['label_source']='new';h.atomic(f,row)
            r.merge_if_complete(p,row,f)
            if 'policies' in row:q.pop(sid,None);saveq(q)
            print('repaired',p['dataset'],sid[:12],m,c['status'],flush=True)
    finally:
        for c in clients.values():c.close()

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--live',action='store_true');ap.add_argument('--max-label-calls',type=int,default=7);a=ap.parse_args();need(0<=a.max_label_calls<=7,'cap must be 0..7')
    root=a.root.resolve();out=root/r.DEFAULT;need(out.is_dir(),'missing frozen run')
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);rep,pp,rows=r.load(out);qpath=out/'label_resume_quarantine.json';q=h.read(qpath);need(set(q)<=TARGETS,'unexpected quarantines')
        pi={p['snapshot_id']:p for p in pp};old=r.historical_failures(out,pi);need(not any(x['call']['status']=='model_mismatch' for x in old),'historical model mismatch')
        # Recover an interruption after a successful shard write but before merging.
        for p in pp:
            sid=p['snapshot_id'];row=rows[sid]
            if sid in TARGETS and len(row['calls'])==2 and 'policies' not in row:
                if a.live:r.merge_if_complete(p,row,out/'labels'/f'{sid}.json')
                else:row['policies']={pol:lab.merge(p['payload'],row['calls'],pol) for pol in lab.POLICIES}
            if 'policies' in row:q.pop(sid,None)
        missing=tasks(pp,rows,q);audit=raw_audit(root,rep['config'])
        print(json.dumps(dict(status='TARGETED_LABEL_REPAIR_PREFLIGHT_PASS',pending=len(missing),max_calls=a.max_label_calls,raw_audit_counts=audit['by_dataset'],raw_transport_or_provider_records=[x for x in audit['non_success_records'] if x['status']=='transport_error' or x['content_filter'] or x['question_status']=='provider_rejected'],api_calls=0),indent=2,ensure_ascii=False),flush=True)
        if not a.live:return
        need(len(missing)<=a.max_label_calls,'cap below pending; no API started')
        if missing:need(os.environ.get('MARL_BASE_URL','').strip().rstrip('/')==batch.ENDPOINT and os.environ.get('MARL_API_KEY'),'configure frozen MARL API')
        work=out/'label_network_repair_1205';work.mkdir(exist_ok=True);backup=work/'report_before_repair.json';qb=work/'quarantine_before_repair.json'
        if not backup.exists():shutil.copy2(out/'report.json',backup)
        if not qb.exists():shutil.copy2(qpath,qb)
        h.atomic(work/'raw_network_audit.json',audit);h.atomic(qpath,q)
        logdir=out/'label_resume_attempt_failures';logdir.mkdir(exist_ok=True)
        def savefail(p,m,c):h.atomic(logdir/('repair_'+uuid.uuid4().hex+'.json'),dict(snapshot_id=p['snapshot_id'],dataset=p['dataset'],model=m,call=c))
        raw=orig.unified.setup(root) if missing else None
        def factory(m):return raw.pilot.StructuredClient(out/(m+'.sqlite'),batch.ENDPOINT,m,m,os.environ['MARL_API_KEY'],max_tokens=4096)
        progress=dict(attempts=0,stop=None)
        try:repair(out,pp,rows,q,missing,factory,savefail,lambda v:h.atomic(qpath,v),progress)
        except BaseException:progress['stop']='interrupted_or_unexpected_exception';raise
        finally:
            done=[v for v in rows.values() if 'policies' in v];orig.lines(out/'snapshot_labels.jsonl',[{k:v for k,v in x.items() if k not in ('calls','failed_calls')} for x in done]);cc=r.counts(pp,rows,q);nf=[h.read(p) for p in sorted(logdir.glob('*.json'))]
            for d in r.DS:
                ls=[v for v in rows.values() if v['dataset']==d];rep['summary'][d].update(labeled_snapshots=cc[d]['completed'],pending_label_calls=cc[d]['pending_calls'],quarantined_snapshots=cc[d]['quarantined'],missing_model_labels_in_quarantine=sum(2-len(x['calls']) for x in ls if x['snapshot_id'] in q and 'policies' not in x),label_new_cost=cost([c for x in ls if x.get('label_source')=='new' for c in x['calls'].values()]),transport_failure_records_cost=cost([x['call'] for x in old if pi[x['snapshot_id']]['dataset']==d]+[x['call'] for x in nf if x['dataset']==d]))
            rep.update(status='FORMAL_SILVER_LABELS_COMPLETE' if len(done)==len(pp) else 'FORMAL_SILVER_LABELS_PARTIAL_QUARANTINED',api_calls_this_run=progress['attempts'],new_schema_calls_this_run=0,new_label_calls_this_run=progress['attempts']);rep['resume'].update(quarantine=q,stop_reason=progress['stop'],dual_label_complete=len(done)==len(pp),new_failure_records=len(nf));rep['network_repair']=dict(**progress,missing_before=len(missing),missing_after=sum(2-len(x['calls']) for x in rows.values()),raw_audit=str((work/'raw_network_audit.json').relative_to(out)),prior_report_sha256=h.sha(backup),script_sha256=h.sha(Path(__file__)));rep['output_sha256']['snapshot_labels.jsonl']=h.sha(out/'snapshot_labels.jsonl');h.atomic(out/'report.json',rep);print(json.dumps({k:v for k,v in rep.items() if k!='config'},indent=2,ensure_ascii=False),flush=True);print('REPORT:',out/'report.json',flush=True)
if __name__=='__main__':main()
