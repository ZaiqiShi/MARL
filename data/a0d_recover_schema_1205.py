#!/usr/bin/env python3
"""Offline provenance-only recovery for 1205 batch schema reports.
Never changes queries, roles, kinds, goal, exclusions or raw responses.
No API calls. Source report remains immutable. Partial cohorts remain partial.
"""
import argparse
import collections
import copy
import fcntl
import json
from pathlib import Path
import a0d_batch_schema_1205 as batch
import a0d_build_schema_v2 as h
import a0d_build_schema_v3 as v3

VERSION = 'advanced-a0d-provenance-recovery-1205-v1'
TERMINAL = {'auto_released_candidate','fallback_invalid','fallback_unresolved','fallback_unsupported'}

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def normalize(plan, payload):
    """Only exact same-key old queries justify reconstructing provenance.
    A wrong source may be corrected only within an unambiguous exact-match group.
    No inference from similar queries or evidence values.
    """
    p = copy.deepcopy(plan)
    need(isinstance(p, dict) and p.get('status') == 'ok', 'not an ok plan')
    old = {n['id']: n for n in payload['old_graph']['nodes'] or []}
    steps = p.get('steps'); ex = p.get('excluded_nodes')
    need(isinstance(steps,list) and isinstance(ex,list), 'invalid steps/exclusions')
    need(all(isinstance(x,dict) and isinstance(x.get('key'),str) and isinstance(x.get('source_nodes'),list) and all(isinstance(y,str) for y in x['source_nodes']) for x in steps), 'invalid step provenance')
    need(len({x['key'] for x in steps}) == len(steps), 'duplicate step key')
    need(all(isinstance(x,dict) and isinstance(x.get('node_id'),str) for x in ex), 'invalid exclusion')
    excluded = {x['node_id'] for x in ex}
    exact = {x['key'] for x in steps if x['key'] in old and 'query' in x and (x['query'] is None or x['query'] == old[x['key']]['question'])}
    # Do not override explicit exclusion, mapping from edited/new steps, or multi-source provenance.
    external = {y for x in steps if x['key'] not in exact for y in x['source_nodes']}
    safe = exact - excluded - external
    edits = []
    for x in steps:
        k=x['key']; src=x['source_nodes']
        if k not in safe or src == [k]:
            continue
        if len(src)>1 or not set(src)<=safe:
            continue
        # A source assigned to another exact step is unambiguous only if that
        # step has its own exact same-key query. No stealing from other steps.
        edits.append({'step_key':k,'field':'source_nodes','before':src.copy(),'after':[k], 'rule':'exact_same_key_old_query_provenance'})
        x['source_nodes']=[k]
    return p, edits

def replay(r):
    out=copy.deepcopy(r)
    if r['status'] != 'fallback_invalid':
        return out
    g=r.get('generation') or {}; p=r['payload']
    info={'original_status':r['status'],'original_reason':g.get('reason'),'edits':[], 'outcome':'not_recovered'}
    out['offline_recovery']=info
    if g.get('status')!='invalid_output' or g.get('served_model')!=batch.MODEL or g.get('finish_reason')!='stop':
        info['remaining_reason']='not a complete parse/validation failure';return out
    need(g.get('input')==p,'generation payload mismatch '+r['qid'])
    need(g.get('prompt_sha256')==h.digest([{'role':'system','content':batch.PROMPT},{'role':'user','content':h.canonical(p)}]),'generation prompt mismatch '+r['qid'])
    try:
        raw=json.loads(g['raw_reply']); fixed,edits=normalize(raw,p);info['edits']=edits
        if not edits:
            info['remaining_reason']=g.get('reason','no eligible provenance correction');return out
        # All original checks are rerun, including liveness and I/O/J.
        s,m,route=batch.compile_checked(fixed,p)
        need(s['status']=='ok','unexpected non-ok compiled plan')
    except (ValueError,TypeError,KeyError,AttributeError) as e:
        info['remaining_reason']=str(e);return out
    info.update(outcome='compiled_after_provenance_recovery',normalized_plan=fixed)
    out.update(schema=s,structure=m,routing=route,status='fallback_unsupported' if route['fallback_reason'] else 'auto_released_candidate')
    return out

def tally(before, after):
    result={'original_status_counts':dict(collections.Counter(r['status'] for r in before)), 'recovered_status_counts':dict(collections.Counter(r['status'] for r in after)), 'status_transitions':dict(collections.Counter(a['status']+' -> '+b['status'] for a,b in zip(before,after))), 'by_split_dataset':{},'failure_reasons_before':{},'failure_reasons_after':{},'api_calls':0,'new_tokens':0}
    for name,rr in [('before',before),('after',after)]:
        result['failure_reasons_'+name]=dict(collections.Counter((r.get('offline_recovery') or {}).get('remaining_reason') or (r.get('generation') or {}).get('reason') or 'unspecified' for r in rr if r['status']=='fallback_invalid'))
    for sp in batch.EXPECTED:
        for ds in ('hotpotqa','musique'):
            a=[r for r in before if (r['split'],r['dataset'])==(sp,ds)];b=[r for r in after if (r['split'],r['dataset'])==(sp,ds)]
            result['by_split_dataset'][sp+'/'+ds]={'questions':len(a),'before':dict(collections.Counter(r['status'] for r in a)),'after':dict(collections.Counter(r['status'] for r in b)), 'candidate_snapshots_before':sum(r['snapshot_count'] for r in a if r['status']=='auto_released_candidate'),'candidate_snapshots_after':sum(r['snapshot_count'] for r in b if r['status']=='auto_released_candidate')}
    result['recovered_candidates']=sum(a['status']=='fallback_invalid' and b['status']=='auto_released_candidate' for a,b in zip(before,after))
    result['recovered_unsupported']=sum(a['status']=='fallback_invalid' and b['status']=='fallback_unsupported' for a,b in zip(before,after))
    result['pending_or_interrupted']=sum(r['status'] not in TERMINAL for r in after)
    return result

def self_test():
    p={'question':'Which river passes both towns?','old_graph':{'nodes':[{'id':'s01','question':'Which river passes town A?','depends_on':[]},{'id':'s02','question':'Does [[s01]] pass town B?','depends_on':['s01']}]},'initial_visible_evidence':[]}
    raw={'status':'ok','reason':'two checks','steps':[{'key':'s01','source_nodes':[],'query':None,'output_role':'river','kind':'entity'},{'key':'s02','source_nodes':['s01'],'query':p['old_graph']['nodes'][1]['question'],'output_role':'boolean','kind':'value'}],'excluded_nodes':[],'goal':'return [[s01]] if [[s02]] is true else null'}
    fixed,edits=normalize(raw,p);need(len(edits)==2,'mapping edits');need(raw['steps'][0]['source_nodes']==[],'mutated source');batch.compile_checked(fixed,p)
    need(all({k:v for k,v in a.items() if k!='source_nodes'}=={k:v for k,v in b.items() if k!='source_nodes'} for a,b in zip(raw['steps'],fixed['steps'])),'changed semantics')
    bad=copy.deepcopy(raw);bad['goal']='return [[s01]]';fix,_=normalize(bad,p)
    try:batch.compile_checked(fix,p)
    except ValueError as e:need('dead fact' in str(e),'unexpected failure')
    else:raise AssertionError('dead fact accepted')
    bad=copy.deepcopy(raw);bad['steps'][0]['query']='What river is near A?';fix,ed=normalize(bad,p);need(fix['steps'][0]['source_nodes']==[],'edited node auto mapped')
    bad=copy.deepcopy(raw);bad['excluded_nodes']=[{'node_id':'s01','reason':'redundant: test'}];fix,_=normalize(bad,p);need(fix['steps'][0]['source_nodes']==[],'excluded node auto mapped')
    bad=copy.deepcopy(raw);bad['steps'][1]['source_nodes']=['new1'];fix,_=normalize(bad,p);need(fix['steps'][1]['source_nodes']==['new1'],'unknown provenance auto erased')
    print('SELF-TEST PASS (synthetic; zero API)')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--report',type=Path);ap.add_argument('--self-test',action='store_true');ap.add_argument('--write',action='store_true');args=ap.parse_args()
    if args.self_test:self_test();return
    root=args.root.resolve();base=root/'advanced_v1/A0-D/batch_schema_1205_v1'
    paths=sorted(base.glob('*/report.json')) if args.report is None else [(root/args.report).resolve()]
    need(len(paths)==1,'expected one source report; use --report PATH')
    path=paths[0];need(path.is_file(),'source report not found');need(path.resolve().is_relative_to(base.resolve()),'report must be under original batch directory')
    # Refuse while original writer holds lock; never create/modify source lock.
    with (path.parent/'run.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        source_sha=h.sha(path);d=h.read(path);cfg=d['config'];need(cfg['version']==batch.VERSION,'wrong source version')
        for key,mod in [('script_sha256',batch),('compiler_sha256',v3),('helper_sha256',h)]:need(cfg[key]==h.sha(Path(mod.__file__)),'source code hash mismatch '+key)
        need(cfg['prompt']==batch.PROMPT and cfg['model']==batch.MODEL,'source protocol mismatch')
        expected,stats,hashes=batch.preflight(root);need(cfg['source_sha256']==hashes and d['cohort']==stats,'source data mismatch')
        before=d['records'];need(len(before)==len(expected) and cfg['selection']==[r['qid'] for r in expected],'source selection mismatch')
        for a,b in zip(expected,before):need(all(a[k]==b[k] for k in a if k!='status'),'source row mismatch '+a['qid'])
        need(d['complete']==all(r['status'] in TERMINAL for r in before),'source complete flag mismatch')
        after=[replay(r) for r in before];summary=tally(before,after);summary['source_complete']=d['complete'];summary['complete']=all(r['status'] in TERMINAL for r in after)
        summary['source_report']=str(path.relative_to(root));summary['source_report_sha256']=source_sha
        config={'version':VERSION,'source_report_sha256':source_sha,'source_config':cfg,'script_sha256':h.sha(Path(__file__))}
        target=root/'advanced_v1/A0-D/batch_schema_1205_recovery_v1'/h.digest(config)[:16]/'report.json'
        summary['output']=str(target)
        need(h.sha(path)==source_sha,'source report changed');need(all(h.sha(root/k)==v for k,v in hashes.items()),'input changed')
        if args.write:
            target.parent.mkdir(parents=True,exist_ok=True)
            with (target.parent/'run.lock').open('a') as dst:
                fcntl.flock(dst,fcntl.LOCK_EX|fcntl.LOCK_NB)
                need(not target.exists(),'output exists; immutable recovery report')
                h.atomic(target,{'config':config,'cohort':stats,'records':after,'summary':summary,'complete':summary['complete'],'original_summary':d['summary'],'notes':['Development candidates only; no semantic acceptance or human review.','Raw responses and original statuses preserved. Only exact same-key query provenance corrected.','Partial report is not a completed cohort. Original runner resumes original report, not this derived report.','No API calls; online fallback not executed.']})
        print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
