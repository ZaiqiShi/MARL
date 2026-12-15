#!/usr/bin/env python3
"""1205 A0-D2 batch schema preparation on the existing fixed train/val cohort.
Dry-run by default; --live --max-new-calls N enables a resumable bounded run.
No gold, future evidence, offline labels, test inputs, or training.
Uses the existing immutable V2/V3 compiler and frozen StructuredClient.
"""
import argparse, collections, fcntl, importlib.util, json, os, re, sys
from pathlib import Path
import a0d_build_schema_v2 as h
import a0d_build_schema_v3 as v3
VERSION='advanced-a0d-batch-schema-1205-v1'
MODEL='qwen3.8-flash'; ENDPOINT='https://dashscope.aliyuncs.com/compatible-mode/v1'
EXPECTED={'train':(200,187,505),'val':(60,56,142)}
PROMPT=v3.GEN.replace('Input is only question and optional old DAG.', 'Input is question, initial visible evidence, and optional old DAG. Initial evidence may clarify the decomposition but NEVER insert retrieved or guessed answer values into the schema. Represent each unknown by its semantic role, even if already bound in this initial observation.')+'''\n1205 constraints: only entity-valued outputs consumed by another necessary fact are stochastic shared slots; terminal answers and question constants are not shared variables. Do not create artificial bridge variables for pure calculations. Do not copy any answer or evidence-derived entity name into query, output_role, reason or goal unless it is already a literal in the question or old subquestion. Output_role describes the role, not the value. Any references in output_role must refer to earlier step keys. Excluded nodes remain recorded; their reason MUST begin with one of aggregation:, redundant:, defective: followed by a specific structural explanation. Aggregation means deterministic synthesis, not a missing evidence fact. Return unresolved when ambiguity cannot be safely represented. Do not use any other evidence version.''' 

def need(c,m):
    if not c: raise ValueError(m)
def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def index(rr,k):
    d={r[k]:r for r in rr};need(len(d)==len(rr),'duplicate '+k);return d

def preflight(root):
    inp=root/'advanced_v1/A0-D/inputs_v1'; rp=inp/'report.json'; ir=h.read(rp)
    need(ir['version']=='advanced-a0d-input-v1' and ir['status']=='PASS' and ir['mode']=='write','input audit invalid')
    hashes={str(rp.relative_to(root)):h.sha(rp)}; records=[]; stats={}; allq=set(); alls=set()
    for sp,(n,ncomplete,ns) in EXPECTED.items():
        data={}
        for k in ('questions','snapshots'):
            rel=f'{sp}/{k}.jsonl';p=inp/rel;hh=h.sha(p);need(hh==ir['output_sha256'][rel],'SHA256 mismatch '+rel);hashes[str(p.relative_to(root))]=hh;data[k]=rows(p)
        qi=index(data['questions'],'qid');si=index(data['snapshots'],'snapshot_id');need(len(qi)==n and len(si)==ns,'frozen counts '+sp)
        need(not allq&set(qi) and not alls&set(si),'cross-split overlap');allq.update(qi);alls.update(si)
        need(collections.Counter(r['dataset'] for r in qi.values())=={'hotpotqa':n//2,'musique':n//2},'dataset counts')
        coverage=collections.Counter(s['qid'] for s in si.values());need(len(coverage)==ncomplete,'trajectory qid count')
        for s in si.values():
            q=qi[s['qid']];need(s['split']==q['split']==sp and s['dataset']==q['dataset'] and s['graph_id']==q['graph_id'],'snapshot identity mismatch')
            need(s['payload']['question']==q['payload']['question'] and s['payload']['graph']==q['payload']['graph'],'snapshot graph mismatch')
            need(s['snapshot_id']==h.digest(dict(qid=s['qid'],graph_id=s['graph_id'],evidence_version_id=s['evidence_version_id'])),'snapshot ID mismatch')
        for q in sorted(qi.values(),key=lambda z:(z['dataset'],z['qid'])):
            p=h.payload(q);p['initial_visible_evidence']=q['payload']['visible_evidence'];qid=q['qid'];sid=q['initial_snapshot_id']
            need(q['split']==sp and bool(coverage[qid])==(sid is not None),'initial snapshot coverage mismatch')
            if sid is not None:
                need(si[sid]['qid']==qid and si[sid]['payload']==q['payload'],'initial evidence mismatch')
            records.append(dict(qid=qid,split=sp,dataset=q['dataset'],graph_id=q['graph_id'],initial_snapshot_id=sid,snapshot_count=coverage[qid],payload=p,status='pending'))
        stats[sp]=dict(questions=n,trajectory_questions=ncomplete,snapshots=ns,missing_trajectory=n-ncomplete,missing_old_dag=sum(q['payload']['graph']['nodes'] is None for q in qi.values()))
    for name in ('03_llm_client.py','04_live_pilot_v2.py'):
        hashes[name]=h.sha(root/name)
    return records,stats,hashes

def compile_checked(plan,p):
    s=v3.compile_plan(plan,p)
    if s['status']!='ok':return s,None,None
    excluded_types={}
    for x in plan['excluded_nodes']:
        typ,sep,reason=x['reason'].partition(':');need(typ in ('aggregation','redundant','defective') and sep and reason.strip(),'excluded node must have explicit type and reason');excluded_types[x['node_id']]=typ
    # V3 already topologically assigned IDs; translate any symbolic references in descriptions too.
    step={x['key']:x for x in plan['steps']}; dep={}
    old={n['id']:n for n in p['old_graph']['nodes'] or []}
    for k,x in step.items():dep[k]=v3.references(old[k]['question'] if x['query'] is None else x['query'])
    order=[];remain=list(step)
    while remain:
        k=next(k for k in remain if set(dep[k])<=set(order));order.append(k);remain.remove(k)
    sid={k:f'e{i:02d}' for i,k in enumerate(order,1)}
    for z,k in zip(s['slots'],order):
        rr=v3.references(z['description']);need(set(rr)<=set(order[:order.index(k)]),'slot role contains self/forward/unknown reference')
        z['description']=re.sub(r'\[\[([a-z][a-z0-9_]{0,31})\]\]',lambda m:'[['+sid[m[1]]+']]',z['description'])
    # Free-form generation explanations are audit-only, not online schema inputs.
    s['reason']='Automatically compiled necessary evidence plan; development candidate.'
    for f in s['facts']:f['rationale']='Necessary evidence lookup proposed by frozen planner.'
    for m in s['old_node_map']:m['reason']='Mapped original node.' if m['fact_ids'] else 'Excluded from atomic facts; raw reason retained in generation record.'
    h.validate_schema(s,p)
    facts=s['facts']; bridge={e for f in facts for e in f['required_slots']}; kinds={z['slot_id']:z['kind'] for z in s['slots']}
    I=[set(f['required_slots'])&bridge for f in facts]; O=[set(f['output_slots'])&bridge for f in facts]
    oldmap={m['node_id']:m['fact_ids'] for m in s['old_node_map']}; reverse={f['fact_id']:[k for k,vs in oldmap.items() if f['fact_id'] in vs] for f in facts}
    prod={e:f['fact_id'] for f in facts for e in f['output_slots']}; factidx={f['fact_id']:i for i,f in enumerate(facts)}
    # Old node IDs remain stable where there is a one-to-one relation; generated IDs cannot collide.
    nodeids={}; used=set(old)
    for f in facts:
        fid=f['fact_id']; rr=reverse[fid]
        if len(rr)==1 and len(oldmap[rr[0]])==1:nodeids[fid]=rr[0]
        else:
            k='adv_'+fid;need(k not in used,'generated node ID collision');nodeids[fid]=k;used.add(k)
    meta=dict(facts=[],slots=[],original_nodes=[])
    for f,i,o in zip(facts,I,O):
        fid=f['fact_id'];rr=reverse[fid];unchanged=False
        if len(rr)==1 and len(oldmap[rr[0]])==1:
            text=old[rr[0]]['question']; old_to_slot={}
            for e in f['required_slots']:
                pp=reverse[prod[e]]
                if len(pp)==1 and len(oldmap[pp[0]])==1:old_to_slot[pp[0]]=e
            if set(v3.references(text))==set(old_to_slot):
                text=re.sub(r'\[\[([a-z][a-z0-9_]{0,31})\]\]',lambda m:'[['+old_to_slot[m[1]]+']]',text)
                unchanged=text==f['relation']
        meta['facts'].append(dict(fact_id=fid,node_id=nodeids[fid],source_node_ids=rr,node_type='necessary_atomic_fact',I=sorted(i),O=sorted(o),J=sorted(i|o),legacy_relation_identical=unchanged))
    for e in sorted(bridge):
        f=prod[e];j=factidx[f];cons=[g['fact_id'] for g,i in zip(facts,I) if e in i]
        meta['slots'].append(dict(slot_id=e,parent_slot_ids=sorted(I[j]),producer_fact_ids=[f],consumer_fact_ids=cons,producer_node_ids=[nodeids[f]],consumer_node_ids=[nodeids[c] for c in cons]))
    for k in old:
        meta['original_nodes'].append(dict(node_id=k,fact_ids=oldmap[k],node_type='mapped_original' if oldmap[k] else excluded_types[k]))
    # Whole graph reuse is safe only if every original node is mapped one-to-one,
    # every relation is identical, and no extra/deleted node changes structural features.
    reuse=all(x['legacy_relation_identical'] for x in meta['facts']) and len(facts)==len(old) and all(len(v)==1 for v in oldmap.values())
    reason=None
    if len(bridge)>6:reason='K>6'
    elif any(kinds[e]!='entity' for e in bridge):reason='nonentity bridge unsupported by current mentor kernel'
    return s,meta,dict(K=len(bridge),N=len(facts),fallback_reason=reason,feature_route='legacy13_candidate_verify_dependencies' if reuse else 'fresh13_required')

def summary(rr):
    out={}
    for sp in EXPECTED:
        for ds in ('hotpotqa','musique'):
            r=[x for x in rr if x['split']==sp and x['dataset']==ds]; cs=collections.Counter(x['status'] for x in r)
            out[sp+'/'+ds]=dict(questions=len(r),status_counts=dict(cs),snapshot_counts_by_status=dict(collections.Counter({k:sum(x['snapshot_count'] for x in r if x['status']==k) for k in cs})),feature_routes=dict(collections.Counter(x['routing']['feature_route'] for x in r if x.get('routing') and x['status']=='auto_released_candidate')))
    calls=[x['generation'] for x in rr if 'generation' in x]+[c for x in rr for c in x.get('transport_failures',[])]
    return dict(by_split_dataset=out,logical_attempts=len(calls),reported_tokens=sum((c.get('usage') or {}).get('total_tokens') or 0 for c in calls),missing_usage_attempts=sum(not isinstance((c.get('usage') or {}).get('total_tokens'),int) for c in calls),cache_hits=sum(bool(c.get('cache_hit')) for c in calls),human_approved=0)

def self_test():
    p=dict(question='Which river flows by the city where the performer died?',old_graph={'nodes':[dict(id='s01',question='Who is the performer?',depends_on=[]),dict(id='s02',question='Where did [[s01]] die?',depends_on=['s01']),dict(id='s03',question='Which river flows by [[s02]]?',depends_on=['s02'])]},initial_visible_evidence=[])
    plan=dict(status='ok',reason='structural',steps=[dict(key=f's{i:02d}',source_nodes=[f's{i:02d}'],query=None,output_role=role,kind='entity') for i,role in enumerate(['performer','city of death of [[s01]]','river by [[s02]]'],1)],excluded_nodes=[],goal='return [[s03]]')
    s,m,r=compile_checked(plan,p);need(r['K']==2 and r['feature_route'].startswith('legacy') and m['facts'][1]['J']==['e01','e02'] and s['slots'][1]['description']=='city of death of [[e01]]','fixture mismatch');need(m['slots'][1]['parent_slot_ids']==['e01'],'parent mismatch')
    plan['steps'][1]['query']='Which city did [[s01]] die in?';need(compile_checked(plan,p)[2]['feature_route']=='fresh13_required','changed graph reused')
    plan['steps'][1]['kind']='value';need(compile_checked(plan,p)[2]['fallback_reason'] is not None,'nonentity fallback')
    plan['steps'][1]['output_role']='invalid [[s03]]'
    try:compile_checked(plan,p)
    except ValueError:pass
    else:raise AssertionError('forward role reference accepted')
    print('SELF-TEST PASS (synthetic, no API)')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,default=Path.cwd());a.add_argument('--self-test',action='store_true');a.add_argument('--live',action='store_true');a.add_argument('--max-new-calls',type=int,default=0);args=a.parse_args()
    if args.self_test:self_test();return
    root=args.root.resolve();rr,stats,hashes=preflight(root)
    cfg=dict(version=VERSION,script_sha256=h.sha(Path(__file__)),compiler_sha256=h.sha(Path(v3.__file__)),helper_sha256=h.sha(Path(h.__file__)),source_sha256=hashes,model=MODEL,revision=MODEL,endpoint=ENDPOINT,prompt=PROMPT,temperature=0,max_tokens=4096,selection=[x['qid'] for x in rr],scope='fixed_original_train_val',semantic_policy='auto_release_structural_candidates_for_development_only')
    out=root/'advanced_v1/A0-D/batch_schema_1205_v1'/h.digest(cfg)[:16];path=out/'report.json';print(json.dumps(dict(status='PREFLIGHT_PASS',cohort=stats,planned_questions=len(rr),max_initial_logical_calls=len(rr),output=str(out),api_calls=0),indent=2),flush=True)
    if not args.live:return
    need(1<=args.max_new_calls<=260,'explicit --max-new-calls 1..260 required');need(os.environ.get('MARL_BASE_URL','').strip().rstrip('/')==ENDPOINT and bool(os.environ.get('MARL_API_KEY')),'configure existing MARL API environment')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if path.exists():
            d=h.read(path);need(d['config']==cfg,'resume config mismatch');need(len(d['records'])==len(rr),'resume record count')
            for a,b in zip(rr,d['records']):need(all(a[k]==b[k] for k in a if k!='status'),'resume input mismatch')
            rr=d['records']
        terminal={'auto_released_candidate','fallback_invalid','fallback_unresolved','fallback_unsupported'}
        def save():h.atomic(path,dict(config=cfg,cohort=stats,records=rr,summary=summary(rr),complete=all(x['status'] in terminal for x in rr),notes=['All fixed qids retained, including missing trajectories. No semantic correctness claim.','Online fallback not yet executed; fallback statuses are routing requirements.','No future evidence or offline truth used. Changed graph requires fresh 13-dimensional features.','This stage does not generate snapshot labels or train models.']))
        save();spec=importlib.util.spec_from_file_location('batch_schema_existing_client',root/'04_live_pilot_v2.py');mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);client=mod.StructuredClient(out/'generation.sqlite',ENDPOINT,MODEL,MODEL,os.environ['MARL_API_KEY'],max_tokens=4096)
        try:
            count=0
            for x in rr:
                if x['status'] in terminal:continue
                if count>=args.max_new_calls:break
                if x.get('generation'):
                    need(x['generation']['status']=='transport_error','non-retryable prior generation; inspect report');x.setdefault('transport_failures',[]).append(x.pop('generation'))
                p=x['payload'];g=h.call(client,MODEL,PROMPT,p,lambda z:(compile_checked(z,p),z)[1]);count+=1;x['generation']=g
                if g['status'] in ('transport_error','model_mismatch'):
                    x['status']=g['status'];save();raise SystemExit('Stopped: '+g['status']+'; inspect report. No automatic retry.')
                if g['status']!='ok':x['status']='fallback_invalid'
                else:
                    s,m,route=compile_checked(g['parsed'],p);x.update(schema=s,structure=m,routing=route)
                    x['status']='fallback_unresolved' if s['status']!='ok' else 'fallback_unsupported' if route['fallback_reason'] else 'auto_released_candidate'
                save();print(x['split'],x['dataset'],x['qid'],x['status'],flush=True)
        finally:client.close()
        need(all(h.sha(root/k)==v for k,v in hashes.items()),'input changed during run')
        print(json.dumps(summary(rr),indent=2));print('COMPLETE:',all(x['status'] in terminal for x in rr));print('REPORT:',path)
if __name__=='__main__':main()
