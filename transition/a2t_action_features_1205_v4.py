#!/usr/bin/env python3
"""A2-T protocol audit amendment: no change to v3 prompts, values, masks or retry policy.
Read-only audit by default. Explicit --live --full continues in a separate output
namespace after checking the original train-only pilot and reusing its raw records.
"""
import argparse, collections, copy, fcntl, json, os
from pathlib import Path
import torch
import a2t_action_features_1205_v3 as v3
v2=v3.v2; core=v3.core; h=v3.h; need=v3.need
VERSION='advanced-a2t-action-features-1205-v4-audit-amendment'


def audit_call(c,p):
    raw=v3.checks(c,p)
    cleaned=raw; removed=[]
    if c['status']=='ok':
        try:x=v3.strict_json(c['raw_reply'])
        except (ValueError,TypeError):x=None
        if isinstance(x,dict):
            y=copy.deepcopy(x)
            for g,ids,names in v3.groups(p):
                rows=y.get(g)
                if not isinstance(rows,list):continue
                for i in ids:
                    hits=[r for r in rows if isinstance(r,dict) and r.get('id')==i]
                    if len(hits)!=1:continue
                    r=hits[0]
                    if set(r)!={'id','doc_ids',*names}:continue
                    # Only an already-valid, nonpositive semantic row. No repair of IDs,
                    # values, missing fields, or positive citations is permitted.
                    if not all(r[n] is None or (type(r[n])==int and r[n]==0) for n in names):continue
                    if r['doc_ids']!=[]:
                        removed.append({'group':g,'id':i,'discarded_doc_ids':r['doc_ids']})
                        r['doc_ids']=[]
            cleaned=v3.parse(y,p)
    for g,ids,names in v3.groups(p):
        need(raw[g]==cleaned[g], 'canonicalization changed model values')
    need(raw['field_status']==cleaned['field_status'],'canonicalization changed field status')
    allowed={tuple([r['group'],r['id'],'doc_ids','invalid_doc_ids']) for r in removed}
    old=collections.Counter(map(tuple,raw['errors']));new=collections.Counter(map(tuple,cleaned['errors']))
    need(not (new-old),'canonicalization introduced errors')
    need(set(old-new)<=allowed,'canonicalization removed nonmetadata error')
    return dict(raw_errors=raw['errors'],effective_errors=cleaned['errors'],discarded_nonpositive_metadata=removed,values_and_masks_unchanged=True)


def audit_records(plans,records,keys):
    ids=set(keys);raw=v3.summarize(plans,records,ids);details=[];effective=0;metadata_only=0;removed=0;first_effective=0
    for p in plans:
        i=v2.key(p)
        if i not in ids or i not in records:continue
        r=records[i];first=audit_call(r['attempts'][0],p['payload']);first_effective+=bool(first['effective_errors'])
        if not v3.terminal(r):continue
        a=audit_call(r['call'],p['payload']);effective+=bool(a['effective_errors']);metadata_only+=bool(a['raw_errors']) and not a['effective_errors'];removed+=len(a['discarded_nonpositive_metadata'])
        if a['raw_errors']:details.append(dict(action_id=i,qid=p['qid'],split=p['split'],**a))
    return dict(raw=raw,first_effective_error_actions=first_effective,final_effective_error_actions=effective,final_metadata_only_error_actions=metadata_only,discarded_nonpositive_rows=removed,all_checked_values_and_masks_unchanged=True,error_details=details)


def amended_gate(a):
    s=a['raw'];return (s['completed_actions']==v3.PILOT_N and s['missing_usage_calls']==0 and s['invalid_required_field_rate'] is not None and s['invalid_required_field_rate']<v3.FIELD_LIMIT and a['final_effective_error_actions']/v3.PILOT_N<=.01 and a['all_checked_values_and_masks_unchanged'])


def self_test():
    p=dict(candidate={'documents':[{'doc_id':'d1'}]},facts=[{'fact_id':'f01'}],bridge_slot_ids=[])
    def call(a,b,docs):return dict(status='ok',raw_reply=json.dumps({'facts':[dict(id='f01',entity_match=a,relation_match=b,doc_ids=docs)],'slots':[]}))
    for ds in (['d1'],['invented'],['d1','d1'],'d1',None,{'x':'d1'}):
        a=audit_call(call(None,0,ds),p);assert a['raw_errors'] and not a['effective_errors'] and a['values_and_masks_unchanged']
        a=audit_call(call(1,None,ds),p);assert not a['discarded_nonpositive_metadata'];assert a['effective_errors']==a['raw_errors']
    a=audit_call(call(None,None,[]),p);assert not a['raw_errors'] and not a['effective_errors']
    c=call(None,0,['d1']);x=json.loads(c['raw_reply']);x['facts'][0].pop('relation_match');c['raw_reply']=json.dumps(x);a=audit_call(c,p);assert a['effective_errors'] and not a['discarded_nonpositive_metadata']
    c=call(None,0,['d1']);x=json.loads(c['raw_reply']);x['slots']=[{'id':'e99','possible_slot_value':None,'doc_ids':[]}];c['raw_reply']=json.dumps(x);a=audit_call(c,p);assert len(a['effective_errors'])==1 and a['effective_errors'][0][-1]=='unexpected_id'
    c=call(None,0,['d1']);x=json.loads(c['raw_reply']);x['facts'].append(copy.deepcopy(x['facts'][0]));c['raw_reply']=json.dumps(x);assert audit_call(c,p)['effective_errors']
    a={'raw':dict(completed_actions=100,missing_usage_calls=0,invalid_required_field_rate=0,final_error_actions=7),'final_effective_error_actions':0,'all_checked_values_and_masks_unchanged':True};assert not v3.pilot_gate(a['raw']) and amended_gate(a);a['final_effective_error_actions']=2;assert not amended_gate(a)
    print('V4 SELF-TEST PASS: nonpositive metadata normalization, positive citations preserved/masked, missing/duplicate/extra IDs preserved as errors, unchanged values/masks, raw gate distinct from amended gate; synthetic, 0 API')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');ap.add_argument('--live',action='store_true');mode=ap.add_mutually_exclusive_group();mode.add_argument('--full',action='store_true');mode.add_argument('--confirm',action='store_true');ap.add_argument('--split',choices=['train','val'],default='train');ap.add_argument('--max-new-calls',type=int,default=0);a=ap.parse_args();torch.set_num_threads(1)
    if a.self_test:self_test();return
    root=a.root.resolve();oldcfg,plans,features,post,bg,step=v3.config_for(root);ix={v2.key(p):p for p in plans};pilot=oldcfg['pilot_ids'];old=root/'advanced_v1/A2-T/action_features_1205_v3'/core.digest(oldcfg)[:16];oldreport=old/'report.json';need(oldreport.is_file(),'original v3 report not found: '+str(oldreport));need(core.read(old/'config.json')==oldcfg,'original v3 config mismatch');rd=core.read(oldreport);need(rd['config']==oldcfg and rd['complete'] is False,'original v3 report mismatch');need(rd['pilot_gate_pass'] is False,'expected original pilot gate failed')
    source={};sourcehash={}
    for path in sorted((old/'actions').glob('*.json')):
        i=path.stem;need(i in pilot,'unexpected nonpilot v3 action');r=core.read(path);v3.verify_record(r,ix[i]);need(v3.terminal(r),'unfinished v3 pilot');source[i]=r;sourcehash[i]=core.sha(path)
    need(set(source)==set(pilot),'missing original pilot records');audit=audit_records(plans,source,pilot);need(audit['raw']==rd['pilot'],'original pilot report cannot be reproduced');need(not v3.pilot_gate(audit['raw']),'raw pilot gate unexpectedly passed');gate=amended_gate(audit)
    # A distinct run and a transparent post-pilot amendment. The v3 report is immutable.
    confirmation=v3.select_pilot([p for p in plans if v2.key(p) not in set(pilot)])
    need(not (set(pilot)&set(confirmation)), 'confirmation overlaps pilot actions')
    cfg=dict(oldcfg,confirmation_ids=confirmation,version=VERSION,script_sha256=core.sha(Path(__file__)),v3_sha256=core.sha(Path(v3.__file__)),original_v3_report=str(oldreport.relative_to(root)),original_v3_report_sha256=core.sha(oldreport),original_v3_pilot_record_hashes=sourcehash,original_v3_gate_pass=False,amended_gate=dict(required_field_error_rate_lt=v3.FIELD_LIMIT,effective_error_action_rate_le=.01,missing_usage_calls=0),amendment='Post-pilot, train only: ignore doc_ids only in fully valid nonpositive rows for effective protocol audit; require exact equality of values and field status; no change to prompt, retries, exports, or raw protocol statistics. Original raw gate remains failed.')
    out=root/'advanced_v1/A2-T/action_features_1205_v4'/core.digest(cfg)[:16]
    print(json.dumps(dict(status='V4_OFFLINE_AUDIT_PASS' if gate else 'V4_OFFLINE_AUDIT_FAIL',original_v3_gate_pass=False,amended_gate_pass=gate,pilot=audit,confirmation_actions=len(confirmation),confirmation_unique_qids=len({ix[i]['qid'] for i in confirmation}),confirmation_qid_overlap=len({ix[i]['qid'] for i in confirmation}&{ix[i]['qid'] for i in pilot}),api_calls=0,output=str(out)),indent=2,ensure_ascii=False),flush=True)
    if not a.live:return
    need((a.full or a.confirm) and a.max_new_calls>0,'use --live --confirm or --live --full and explicit call cap');need(not a.confirm or a.split=='train','confirmation is train only');need(gate,'amended pilot gate failed; no API calls');need(os.environ.get('MARL_BASE_URL','').rstrip('/')==v2.ENDPOINT and os.environ.get('MARL_API_KEY'),'configure MARL API environment')
    out.mkdir(parents=True,exist_ok=True);sh=out/'actions';sh.mkdir(exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';core.atomic(cp,cfg) if not cp.exists() else need(core.read(cp)==cfg,'config mismatch');records={};n=0
        for i,r in source.items():
            path=sh/(i+'.json')
            if not path.exists():core.atomic(path,r)
            else:need(core.read(path)==r,'copied pilot changed')
        for path in sh.glob('*.json'):
            i=path.stem;need(i in ix,'unexpected stored action');r=core.read(path);v3.verify_record(r,ix[i]);records[i]=r
        if a.full:need(amended_gate(audit_records(plans,records,confirmation)), 'disjoint-action confirmation gate not passed; run --confirm first')
        if a.split=='val':need(all(i in records and v3.terminal(records[i]) for i,p in ix.items() if p['split']=='train'),'finish train first')
        def report():
            v2.validate_hashes(root,cfg['source_sha256']);need(core.sha(oldreport)==cfg['original_v3_report_sha256'],'original pilot report changed')
            for i,sha in sourcehash.items():need(core.sha(old/'actions'/(i+'.json'))==sha,'original pilot record changed')
            ca=audit_records(plans,records,confirmation);cg=amended_gate(ca);ss=audit_records(plans,records,ix);splits={s:audit_records(plans,records,[i for i,p in ix.items() if p['split']==s]) for s in ('train','val')};complete=ss['raw']['completed_actions']==len(plans);outputs=v3.export(out,plans,records,features,post,bg) if complete else {};ss['raw'].update(new_calls_this_run=n,seed_exports=len(outputs),by_split={k:v['raw']['completed_actions'] for k,v in splits.items()});d=dict(config=cfg,summary=ss['raw'],effective_protocol_audit={k:v for k,v in ss.items() if k!='raw'},pilot=audit['raw'],pilot_gate_pass=False,amended_pilot_gate_pass=gate,pilot_audit=audit,confirmation_audit=ca,confirmation_gate_pass=cg,split_diagnostics=splits,complete=complete,output_sha256=outputs,reused_v3_pilot_actions=len(source),notes=['Original v3 raw gate remains failed. Amended effective gate established after train-only pilot, not independent confirmation.','All original v3 pilot calls included once in totals; v2 cost is separate. No prompt or feature change.']);core.atomic(out/'report.json',d);print(json.dumps(dict(summary=ss['raw'],effective_error_actions=ss['final_effective_error_actions'],metadata_only_error_actions=ss['final_metadata_only_error_actions'],reused_v3_pilot_actions=len(source),original_v3_gate_pass=False,amended_pilot_gate_pass=gate,confirmation=ca['raw'],confirmation_effective_error_actions=ca['final_effective_error_actions'],confirmation_gate_pass=cg),indent=2),flush=True);print('COMPLETE:',complete,'REPORT:',out/'report.json',flush=True)
        try:
            for i in (confirmation if a.confirm else list(ix)):
                p=ix[i]
                if p['split']!=a.split:continue
                while i not in records or not v3.terminal(records[i]):
                    if n>=a.max_new_calls:break
                    oldr=records.get(i);aa=[] if oldr is None else oldr['attempts'];j=len(aa)+1;need(j<=2,'retry limit');client=step.SamplingClient(out/'matching.sqlite',v2.ENDPOINT,v2.MODEL,v2.MODEL,os.environ['MARL_API_KEY'],max_tokens=4096,temperature=0)
                    try:c=h.call(client,v2.MODEL,v3.prompt(p['payload'],j),p['payload'],lambda x:v3.parse(x,p['payload']))
                    finally:client.close()
                    z=v3.checks(c,p['payload']);r=dict(plan_sha256=core.digest(p),action_id=i,attempts=[*aa,c],call=c,checks=z);core.atomic(sh/(i+'.json'),r);records[i]=r;n+=1
                    print(p['split'],p['dataset'],p['qid'],p['stage'],'attempt',j,c['status'],'raw errors',len(z['errors']),flush=True);need(c['status'] not in ('transport_error','model_mismatch'),'transport/model failure saved; stop')
                if n>=a.max_new_calls:break
        finally:report()
if __name__=='__main__':main()
