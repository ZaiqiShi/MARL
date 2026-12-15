#!/usr/bin/env python3
'''Read-only A0-D2 audit on frozen train250/val200. No API, no test, no repair writes.
Writes only a new audit directory; offline strata are never used as model inputs.
'''
import argparse, collections, contextlib, copy, fcntl, json, re
from pathlib import Path
import a0d_batch_schema_1205 as batch
import a0d_recover_schema_1205 as rec
h=batch.h
FORMAL='advanced_v1/A0-D/formal_data_1205_v1/3f896f9b23512f58'
TRAIN='advanced_v1/A0-D/formal_supervision_1205_v1/09fd40858b9fc2f1/report.json'
VAL='advanced_v1/A0-D/formal_val_supervision_1205_v1'
DS=('hotpotqa','musique'); OK='auto_released_candidate'

def need(ok,msg):
    if not ok:raise ValueError(msg)
def index(rows,key):
    out={}
    for x in rows:
        k=key(x);need(k not in out,'duplicate keys');out[k]=x
    return out

def category(reason):
    s=re.sub(r'^[a-z][a-z0-9_]*:\s*','',str(reason or 'unspecified')).lower()
    if 'null query' in s or 'coverage/exclusion' in s or 'old node mapping' in s or 'source/output role/kind' in s or 'excluded node' in s:return 'provenance_or_role_mapping'
    if 'dead fact' in s or 'dead slots' in s or 'unused' in s or 'goal' in s:return 'goal_or_unused_fact'
    if 'duplicate slot description' in s:return 'duplicate_slot_description'
    if any(x in s for x in ('dependency','dependencies','reference','required_slots','placeholders','producer','output_slots')):return 'dependency_or_reference'
    if any(x in s for x in ('json','expecting','unterminated','extra data','invalid control character')):return 'json_parse'
    if any(x in s for x in ('fields','size','step key','schema status','plan status','invalid query','empty','kind')):return 'format_or_schema_constraint'
    return 'other_or_unspecified'

def inspect(r):
    st=r['status'];g=r.get('generation');p=r['payload'];rawstatus=None;reason=None;after=None;detail=None;edits=[];matches=None
    if g is None:
        return dict(raw_generation_status=None,raw_compile_status=None,raw_reason=None,remaining_reason=st,category='source_or_provider_unavailable',replay_status=st,replay_matches=None,recovery_edits=0)
    need(g.get('input')==p,'generation payload mismatch '+r['qid'])
    need(g.get('prompt_sha256')==h.digest([{'role':'system','content':batch.PROMPT},{'role':'user','content':h.canonical(p)}]),'generation prompt mismatch '+r['qid'])
    need(g.get('served_model')==batch.MODEL,'model mismatch '+r['qid'])
    rawstatus=g['status'];reason=g.get('reason')
    if g.get('finish_reason')=='stop' and rawstatus in ('ok','invalid_output'):
        try:
            plan=json.loads(g['raw_reply'])
            s,m,route=batch.compile_checked(plan,p)
            after='fallback_unresolved' if s['status']!='ok' else 'fallback_unsupported' if route['fallback_reason'] else OK
            detail=None if after==OK else (route or {}).get('fallback_reason') or 'planner_unresolved'
            if rawstatus=='ok':need(g.get('parsed')==plan,'parsed record differs '+r['qid'])
        except (ValueError,TypeError,KeyError,AttributeError,StopIteration,IndexError) as exc:
            after='fallback_invalid';detail=str(exc) or type(exc).__name__
        if rawstatus=='invalid_output':
            original={k:copy.deepcopy(v) for k,v in r.items() if k not in ('schema','structure','routing','offline_recovery')};original['status']='fallback_invalid'
            rr=rec.replay(original);replay=rr['status'];info=rr.get('offline_recovery',{});edits=info.get('edits',[])
            matches=replay==st and all(rr.get(k)==r.get(k) for k in ('schema','structure','routing','offline_recovery'))
            remaining=info.get('remaining_reason') or detail or reason
        else:
            replay=after;matches=after==st and (after=='fallback_invalid' or all(r.get(k)==v for k,v in [('schema',s),('structure',m),('routing',route)]));remaining=detail
    else:
        after='not_complete_response';replay='fallback_invalid';matches=st==replay;remaining=reason or 'finish_reason='+str(g.get('finish_reason'))
    if st==OK:cat='valid_candidate'
    elif st=='fallback_unsupported':cat='unsupported_kernel'
    elif st=='fallback_unresolved':cat='planner_unresolved'
    elif after=='not_complete_response':cat='incomplete_model_response'
    else:cat=category(remaining)
    return dict(raw_generation_status=rawstatus,raw_compile_status=after,raw_reason=detail or reason,remaining_reason=remaining,category=cat,replay_status=replay,replay_matches=matches,recovery_edits=len(edits))

def stat(rr):
    n=len(rr);k=sum(r['status']==OK for r in rr)
    return dict(n=n,candidate=k,fallback=n-k,coverage_pct=round(100*k/n,2) if n else None,status_counts=dict(collections.Counter(r['status'] for r in rr)),failure_categories=dict(collections.Counter(r['category'] for r in rr if r['status']!=OK)))

def groups(rr,keys):
    g=collections.defaultdict(list)
    for r in rr:g['/'.join(str(r[k]) for k in keys)].append(r)
    return {k:stat(v) for k,v in sorted(g.items())}

def run(root,train,val):
    formal=root/FORMAL;fr=h.read(formal/'report.json');need(fr['summary']['status']=='FORMAL_DATA_FREEZE_PASS','formal freeze incomplete')
    checks={formal/'report.json':h.sha(formal/'report.json')};selected=[]
    with contextlib.ExitStack() as stack:
        for sp,rp,n in [('train',train,250),('val',val,200)]:
            rp=rp.resolve();d=h.read(rp);cfg=h.read(rp.parent/'config.json');need(cfg==d['config'],'report config mismatch '+sp)
            need(cfg['schema_prompt']==batch.PROMPT and cfg['formal_report_sha256']==checks[formal/'report.json'],'schema prompt/formal freeze mismatch '+sp)
            need(d['status']==('FORMAL_SILVER_LABELS_COMPLETE' if sp=='train' else 'FORMAL_VAL_SILVER_LABELS_COMPLETE'),'incomplete supervision '+sp)
            lock=stack.enter_context((rp.parent/'run.lock').open('r'));fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
            # Verify exact frozen compiler and recovery code before replay.
            for mod in (batch,batch.v3,h,rec):
                p=Path(mod.__file__);need(cfg['helpers'].get(p.name)==h.sha(p),'compiler/recovery hash mismatch '+p.name)
            f=rp.parent/'schemas.jsonl';need(h.sha(f)==d['output_sha256'][f.name],'schema export hash mismatch '+sp)
            checks[rp]=h.sha(rp);checks[f]=h.sha(f)
            si=index(batch.rows(f),lambda r:r['qid']);need(len(si)==2*n and set(si)==set(cfg['selection']),'fixed selection mismatch '+sp)
            for ds in DS:
                rel=f'environments/{ds}/{sp}/audit_offline_only.jsonl';p=formal/rel;need(h.sha(p)==fr['output_sha256'][rel],'offline audit hash mismatch '+rel);checks[p]=h.sha(p)
                # Only preassigned strata for offline evaluation, no support IDs/text or answer fields retained.
                meta=index(({k:r[k] for k in ('qid','dataset','split','hop_count','question_type','missing_support_docs')} for r in batch.rows(p)),lambda r:r['qid'])
                rows=[r for r in si.values() if r['dataset']==ds];need(len(rows)==n and all(r['split']==sp for r in rows),'cohort mismatch '+ds+'/'+sp)
                need(dict(collections.Counter(r['status'] for r in rows))==d['summary'][ds]['schema_status'],'reported counts differ '+ds+'/'+sp)
                for r in rows:
                    a=meta[r['qid']];need(a['split']==sp and a['dataset']==ds,'metadata identity mismatch')
                    x=inspect(r);route=r.get('routing') or {};old=r['payload']['old_graph']['nodes'];selected.append(dict(**a,status=r['status'],source=r.get('schema_source','unknown'),original_graph_present=old is not None,original_nodes=len(old or []),K=route.get('K'),N=route.get('N'),fallback_reason=route.get('fallback_reason'),**x))
        need(len({r['qid'] for r in selected})==900,'train/val overlap')
        need(all(h.sha(p)==s for p,s in checks.items()),'source changed during audit')
    report=dict(status='FORMAL_STRUCTURE_AUDIT_COMPLETE',api_calls=0,total=stat(selected),by_split_dataset=groups(selected,['dataset','split']),by_hop=groups([r for r in selected if r['dataset']=='musique'],['split','hop_count']),by_gap=groups(selected,['dataset','split','missing_support_docs']),by_hop_gap=groups([r for r in selected if r['dataset']=='musique'],['split','hop_count','missing_support_docs']),hotpot_by_type=groups([r for r in selected if r['dataset']=='hotpotqa'],['split','question_type']),by_schema_source=groups(selected,['dataset','split','source']),by_original_graph=groups(selected,['dataset','split','original_graph_present']),invalid_reasons=dict(collections.Counter(str(r['remaining_reason']) for r in selected if r['status']=='fallback_invalid')),invalid_categories=dict(collections.Counter(r['category'] for r in selected if r['status']=='fallback_invalid')),invalid_by_split_dataset={k:dict(collections.Counter(r['category'] for r in selected if r['status']=='fallback_invalid' and r['dataset']+'/'+r['split']==k)) for k in ('hotpotqa/train','hotpotqa/val','musique/train','musique/val')},existing_recovery=dict(recovered_candidates=sum(r['status']==OK and r['raw_generation_status']=='invalid_output' and r['recovery_edits']>0 for r in selected),remaining_invalid_replays_to_candidate=sum(r['status']=='fallback_invalid' and r['replay_status']==OK for r in selected),remaining_invalid_raw_compiles_to_candidate=sum(r['status']=='fallback_invalid' and r['raw_compile_status']==OK for r in selected),replay_mismatches=[{k:r[k] for k in ('qid','dataset','split','status','replay_status','remaining_reason')} for r in selected if r['replay_matches'] is False]),source_sha256={str(p.relative_to(root)):s for p,s in checks.items()},notes=['Read-only diagnostic. No source files changed; no API, test, labels or private evidence accessed.','Coverage is automatic structural eligibility, not semantic validity. Gap counts are offline preassigned environment metadata only.','Failure category is heuristic classification of the first reported/replayed error, not proof of root cause.','Exact frozen compiler and previous deterministic provenance rule replayed. No new repair rule, no relaxed checks, no schema changes. A reproducible rejection does not prove the compiler is correct.'])
    if report['existing_recovery']['replay_mismatches']:report['status']='FORMAL_STRUCTURE_AUDIT_REPLAY_MISMATCH'
    config=dict(version='formal-structure-audit-1205-v1',script_sha256=h.sha(Path(__file__)),sources=report['source_sha256']);out=root/'advanced_v1/A0-D/formal_structure_audit_1205_v1'/h.digest(config)[:16];out.mkdir(parents=True,exist_ok=True)
    h.atomic(out/'per_qid.json',selected);report['per_qid_sha256']=h.sha(out/'per_qid.json');h.atomic(out/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','by_hop_gap','by_schema_source','by_original_graph')},ensure_ascii=False,indent=2));print('REPORT:',out/'report.json')

def selftest():
    rec.self_test()
    p={'question':'Who directs X?','old_graph':{'nodes':[{'id':'s01','question':'Who directs X?','depends_on':[]}]},'initial_visible_evidence':[]}
    plan={'status':'ok','reason':'one fact','steps':[{'key':'s01','source_nodes':['s01'],'query':None,'output_role':'director','kind':'entity'}],'excluded_nodes':[],'goal':'return [[s01]]'}
    def row(plan,valid):
        g=dict(input=p,prompt_sha256=h.digest([{'role':'system','content':batch.PROMPT},{'role':'user','content':h.canonical(p)}]),served_model=batch.MODEL,finish_reason='stop',status='ok' if valid else 'invalid_output',raw_reply=json.dumps(plan));r=dict(qid='toy',payload=p,generation=g,status='fallback_invalid')
        if valid:
            g['parsed']=plan;s,m,route=batch.compile_checked(plan,p);r.update(status=OK,schema=s,structure=m,routing=route)
        else:r=rec.replay(r)
        return r
    assert inspect(row(plan,True))['replay_matches']
    bad=copy.deepcopy(plan);bad['steps'][0]['source_nodes']=[];x=inspect(row(bad,False));assert x['replay_matches'] and x['replay_status']==OK and x['recovery_edits']==1
    bad['goal']='return [[missing]]';x=inspect(row(bad,False));assert x['replay_matches'] and x['category']=='goal_or_unused_fact'
    assert stat([dict(status=OK),dict(status='fallback_invalid',category='x')])['coverage_pct']==50
    print('FORMAL_STRUCTURE_AUDIT_SELF_TEST_PASS')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--train-report',type=Path);p.add_argument('--val-report',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest();return
    root=a.root.resolve();train=root/(a.train_report or TRAIN);vals=[root/a.val_report] if a.val_report else [x for x in sorted((root/VAL).glob('*/report.json')) if h.read(x).get('status')=='FORMAL_VAL_SILVER_LABELS_COMPLETE'];need(len(vals)==1,'expected one completed val report; use --val-report');run(root,train,vals[0])
if __name__=='__main__':main()
