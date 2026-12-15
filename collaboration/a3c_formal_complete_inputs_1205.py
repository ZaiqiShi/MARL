#!/usr/bin/env python3
'''Complete the fixed validation decision-input cache (no gold, test or new communication).
Default plans only. Optional bounded live acquisition of missing original-node
first draws and public action matches. Existing invalid records are retained.
Does not implement strict V1 or adaptive budget execution.
'''
import argparse, collections, fcntl, json, os, uuid, re
from pathlib import Path
import a3c_formal_cached_rollout_1205 as roll
import a2t_formal_action_features_1205 as fa
import a3c_state_refresh_1205 as sr
import a0d_prepare as prep
import a0d_batch_labels_1205 as lab
import a0d_formal_labels_resume_1205 as resume
h=fa.h; core=fa.core; ef=fa.ef; v2=fa.v2; v3=fa.v3; need=fa.need
DS=roll.DS
VS='advanced_v1/A0-D/formal_val_supervision_1205_v1/ea36bdafd106ea08/report.json'
AF='advanced_v1/A2-T/formal_action_features_1205_v1/7b004fbb825feed0/report.json'
VERSION='formal-a3c-complete-public-inputs-1205-v1'

def make_group(r,stage,schema,features,plans):
    owner,branches=roll.get_group(r,stage)
    if owner is None:return None
    obs=r['initial_observation'] if stage=='t0' else owner['feedback']['observation_after']
    units=r['initial_units'] if stage=='t0' else owner['evidence_after']
    need(prep.units_from_observation(obs)==units,'current evidence mismatch')
    ev=prep.digest(units);sid=prep.digest(dict(qid=r['qid'],graph_id=r['graph_id'],evidence_version_id=ev))
    qr=owner['query_common'];legal=list(roll.expected(stage));hist=[{k:x[k] for k in ('agent_id','query','status')} for x in obs['history']]
    need(obs['legal_agents']==legal and obs['remaining_budget']==2-len(hist),'legal group mismatch')
    cat={c['agent_id']:c for c in obs['candidates']};base=dict(qid=r['qid'],dataset=r['dataset'],split='val',snapshot_id=sid)
    p=dict(question=obs['question'],graph={'nodes':prep.graph_nodes(r['nodes'])},visible_evidence=prep.visible(units));orig=dict(**base,payload=p)
    acts=[];status=schema['status'];f=features.get(sid)
    if status=='auto_released_candidate':
        pk=lab.make_packet(schema,dict(**base,graph_id=r['graph_id'],evidence_version_id=ev,payload=p))
        need(sid in plans and f is not None and plans[sid]['public_payload']==pk['payload'],'missing or drifted frozen A1 state')
        if f['status']!='feature_ready':status='fallback_current_feature_unavailable'
        else:
            for a in legal:
                aa=dict(qid=r['qid'],dataset=r['dataset'],split='val',stage=roll.child(stage,a),before_stage=stage,before_snapshot_id=sid,round=3-obs['remaining_budget'],agent=a,query=qr['query'],candidate=cat[a],remaining_budget=obs['remaining_budget'],previous_communication=hist,legal_agents=legal)
                acts.append(fa.public_plan(aa,pk['payload'],f))
    group=dict(**base,stage=stage,legal_agents=legal,query=qr['query'],schema_status=schema['status'],route=status,original_graph_available=bool(p['graph']['nodes']),action_stages=[roll.child(stage,a) for a in legal])
    return group,orig,acts

def load(root):
    hashes={}
    def checked(p,expected=None):
        x=core.sha(p);need(expected is None or expected==x,'source hash '+str(p));hashes[str(p.relative_to(root))]=x;return p
    def export(p,r,n):return core.rows(checked(p.parent/n,r['output_sha256'][n]))
    vp=checked(root/roll.VAL);vr=core.read(vp);need(vr['complete'] and vr['status']=='FORMAL_VAL_COLLECT_COMPLETE','validation incomplete')
    sp=checked(root/VS);ss=core.read(sp);need(ss['status']=='FORMAL_VAL_SILVER_LABELS_COMPLETE' and ss['config']['raw_report_sha256']==core.sha(vp),'validation schema lineage')
    schemas=fa.index(export(sp,ss,'schemas.jsonl'),lambda r:r['qid'])
    fp=checked(root/fa.FR);fr=core.read(fp);need(fr['complete'] and fr['status']=='FORMAL_A1_FEATURES_COMPLETE','A1 incomplete')
    plans=fa.index(export(fp,fr,'feature_plans.jsonl'),lambda r:r['snapshot_id']);features=fa.index(export(fp,fr,'online_features.jsonl'),lambda r:r['snapshot_id']);need(set(plans)==set(features),'A1 coverage')
    ap=checked(root/AF);ar=core.read(ap);need(ar['complete'] and ar['status']=='FORMAL_A2_ACTION_FEATURES_COMPLETE','A2 features incomplete')
    oldp=export(ap,ar,'public_action_plans.jsonl');oldix=fa.index(oldp,v2.key)
    step=ef.load_step09(root);legacy,hh=ef.legacy_jobs(root,step);hashes.update(hh)
    groups=[];original={};actions={};unavailable=[];raw={}
    for x in vr['checkpoint_index']:
        z=core.read(checked(vp.parent/x['checkpoint'],x['sha256']));r=z['row'];q=r['qid'];need(q==x['qid']==z['qid'] and r['dataset']==x['dataset'] and r['split']=='val' and q not in raw,'checkpoint identity');raw[q]=r
        for stage in ('t0','R1_B','R1_C','R1_D'):
            t=make_group(r,stage,schemas[q],features,plans)
            if t is None:unavailable.append(dict(qid=q,dataset=r['dataset'],stage=stage,reason='no_current_public_query_or_state'));continue
            g,o,aa=t;groups.append(g);sid=o['snapshot_id'];need(sid not in original or original[sid]==o,'original snapshot collision');original[sid]=o
            for a in aa:
                i=v2.key(a);need(i not in actions,'duplicate action');actions[i]=a
    need(set(raw)==set(schemas) and collections.Counter(r['dataset'] for r in raw.values())=={d:200 for d in DS},'fixed cohort')
    # Original node first draws, even for structurally valid qids (V0 input).
    # Reuse only exact request input and frozen first-draw protocol, never a
    # second sample or a different semantic graph merely because text is close.
    locals_={};reuse_local={}
    for sid,o in original.items():
        nodes=o['payload']['graph']['nodes'] or [];p=plans.get(sid);old=legacy.get(sid);saved=[]
        if old and old['qid']==o['qid'] and old['dataset']==o['dataset']:
            saved.extend((c,True,'legacy_first_draw') for n in old['payload']['graph']['nodes'] for c in [old['calls'].get('local_'+n['id']+'_0')] if c)
        if p is not None:
            shard=core.read(checked(fp.parent/'snapshots'/(sid+'.json')));need(shard['plan_sha256']==h.digest(p),'A1 shard plan mismatch')
            saved.extend((c,False,'formal_A1_first_draw') for k,c in shard['calls'].items() if k.startswith('local_'))
        for n in nodes:
            i=n['id'];k=core.digest([sid,i]);pl=step.payload(o,i);task=dict(qid=o['qid'],dataset=o['dataset'],snapshot_id=sid,node_id=i,payload=pl);locals_[k]=task
            for c,leg,source in saved:
                if c.get('input')!=pl:continue
                sr.parse_call('local_'+i,c,step.LOCAL,pl,step,legacy=leg)
                reuse_local[k]=dict(task_sha256=core.digest(task),call=c,legacy=leg,source=source);break
    reuse_match={}
    for i,p in actions.items():
        if i in oldix:
            need(oldix[i]==p,'formal action changed');r=core.read(checked(ap.parent/'actions'/(i+'.json')));fa.verify_record(r,p);need(fa.terminal(r),'unfinished prior match');reuse_match[i]=r
    # A valid old match can exist for an action missing from the supervised
    # formal paths. Reuse same qid/stage AND exact public input only.
    for rel in (fa.OLD,fa.REF):
        rp=checked(root/rel,ar['config']['source_sha256'][rel]);r=core.read(rp);c=r['config'];need(r['complete'] and c['model']==v2.MODEL and c['endpoint']==v2.ENDPOINT and c['temperature']==0 and c['max_tokens']==4096 and c['prompt']==v3.BASE_PROMPT and c.get('prompt_rules',c.get('rules'))==v3.RULES and c.get('retry_prompt',c.get('retry'))==v3.RETRY,'old protocol mismatch')
        if rel==fa.OLD:
            pp=(root/v2.PREFLIGHT).parent/'public_action_plans.jsonl';oo=core.rows(checked(pp,c['source_sha256'][str(pp.relative_to(root))]))
        else:oo=export(rp,r,'public_action_plans.jsonl')
        for p in oo:
            i=v2.key(p)
            if i not in actions or i in reuse_match or p['payload']!=actions[i]['payload']:continue
            z=core.read(checked(rp.parent/'actions'/(i+'.json')));fa.verify_record(z,p);need(fa.terminal(z),'old incomplete match');z=dict(z,plan_sha256=core.digest(actions[i]));fa.verify_record(z,actions[i]);reuse_match[i]=z
    cfg=dict(version=VERSION,source_sha256=hashes,script_sha256=core.sha(Path(__file__)),groups_sha256=core.digest(groups),original_sha256=core.digest(original),locals_sha256=core.digest(locals_),actions_sha256=core.digest(actions),local_reuse_sha256=core.digest(reuse_local),match_reuse_sha256=core.digest(reuse_match),model=ef.MODEL,endpoint=ef.ENDPOINT,local_prompt=step.LOCAL,matching_prompt=v3.BASE_PROMPT,local_temperature=.7,local_max_tokens=2048,matching_temperature=0,matching_max_tokens=4096)
    return cfg,step,groups,unavailable,original,locals_,actions,reuse_local,reuse_match

def request(step,out,key,prompt,payload,temp,mt,validator):
    client=step.SamplingClient(out/'cache'/(key+'.sqlite'),ef.ENDPOINT,ef.MODEL,ef.MODEL,os.environ['MARL_API_KEY'],max_tokens=mt,temperature=temp);cap=resume.Capture(client)
    try:c=h.call(cap,ef.MODEL,prompt,payload,validator)
    finally:client.close()
    if c['status']=='transport_error':c['transport_detail']=cap.error or {'kind':'unknown'}
    return c

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--live',action='store_true');ap.add_argument('--max-new-calls',type=int,default=0);ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:
        assert roll.expected('t0')==('B','C','D') and roll.child('R1_B','C')=='R2_B_C';assert make_group({'status':'provider_rejected'},'t0',{}, {}, {}) is None
        print('FORMAL_A3_INPUT_BASIC_TEST_PASS');return
    root=a.root.resolve();cfg,step,groups,unavail,original,lt,at,lr,mr=load(root);out=root/'advanced_v1/A3-C/formal_complete_inputs_1205_v1'/core.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    for n in ('local','matches','failures','cache'):(out/n).mkdir(exist_ok=True)
    new=0;stop=None
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';need(not cp.exists() or core.read(cp)==cfg,'resume identity');core.atomic(cp,cfg)
        lrec=dict(lr);mrec=dict(mr)
        for p in (out/'local').glob('*.json'):
            k=p.stem;z=core.read(p);t=lt[k];need(k not in lr and z['task_sha256']==core.digest(t),'local resume mismatch');c=z['call']
            if not fa.filter_tag(c):sr.parse_call('local_'+t['node_id'],c,step.LOCAL,t['payload'],step)
            lrec[k]=z
        for p in (out/'matches').glob('*.json'):
            k=p.stem;z=core.read(p);need(k not in mr,'match resume collision');fa.verify_record(z,at[k]);mrec[k]=z
        def pending():return [k for k in lt if k not in lrec],[k for k in at if k not in mrec or not fa.terminal(mrec[k])]
        def counts():
            lp,mp=pending();return dict(by_dataset={d:dict(fixed_qids=200,decision_groups=sum(g['dataset']==d for g in groups),group_routes=dict(collections.Counter(g['route'] for g in groups if g['dataset']==d)),unavailable_groups=sum(g['dataset']==d for g in unavail),original_snapshots=sum(o['dataset']==d for o in original.values()),original_graph_unavailable=sum(o['dataset']==d and not o['payload']['graph']['nodes'] for o in original.values()),original_draw_reuse=sum(lt[k]['dataset']==d for k in lr),original_draw_pending=sum(lt[k]['dataset']==d for k in lp),joint_candidate_actions=sum(p['dataset']==d for p in at.values()),match_reuse=sum(at[k]['dataset']==d for k in mr),match_pending=sum(at[k]['dataset']==d for k in mp)) for d in DS},pending_local_calls=len(lp),pending_match_actions=len(mp),max_remaining_protocol_calls=len(lp)+sum(2-len(mrec.get(k,{}).get('attempts',[])) for k in mp))
        core.atomic(out/'decision_groups.json',groups);core.atomic(out/'unavailable_groups.json',unavail);core.atomic(out/'original_plans.json',original);core.atomic(out/'local_tasks.json',lt);ef.atomic_lines(out/'public_action_plans.jsonl',list(at.values()))
        print(json.dumps(dict(status='FORMAL_A3_PUBLIC_INPUT_PREFLIGHT_PASS',api_calls=0,**counts(),output=str(out)),indent=2),flush=True)
        try:
            if a.live:
                need(a.max_new_calls>0 and os.environ.get('MARL_BASE_URL','').rstrip('/')==ef.ENDPOINT and os.environ.get('MARL_API_KEY') and os.environ.get('MARL_MODEL')==os.environ.get('MARL_MODEL_REVISION')==ef.MODEL,'frozen API environment and explicit cap required')
                lp,mp=pending()
                for k in lp:
                    if new>=a.max_new_calls:stop='call_cap';break
                    t=lt[k];pl=t['payload'];c=request(step,out,k,step.LOCAL,pl,.7,2048,lambda x:step.valid(x,'local',pl));new+=1
                    if c['status'] in ('transport_error','model_mismatch') and not fa.filter_tag(c):core.atomic(out/'failures'/(uuid.uuid4().hex+'.json'),dict(task=k,call=c));stop='request_failure';break
                    if not fa.filter_tag(c):sr.parse_call('local_'+t['node_id'],c,step.LOCAL,pl,step)
                    z=dict(task_sha256=core.digest(t),call=c,legacy=False,source='new');core.atomic(out/'local'/(k+'.json'),z);lrec[k]=z
                    print('original',t['dataset'],t['qid'],t['node_id'],c['status'],flush=True)
                if not stop:
                    for k in mp:
                        p=at[k];aa=list(mrec.get(k,{}).get('attempts',[]))
                        while k not in mrec or not fa.terminal(mrec[k]):
                            if new>=a.max_new_calls:stop='call_cap';break
                            j=len(aa)+1;need(j<=2,'retry cap');pl=p['payload'];c=request(step,out,k+'_'+str(j),v3.prompt(pl,j),pl,0,4096,lambda x:v3.parse(x,pl));new+=1
                            if c['status'] in ('transport_error','model_mismatch') and not fa.filter_tag(c):core.atomic(out/'failures'/(uuid.uuid4().hex+'.json'),dict(action=k,call=c));stop='request_failure';break
                            aa.append(c);z=fa.make_record(p,aa);fa.verify_record(z,p);core.atomic(out/'matches'/(k+'.json'),z);mrec[k]=z
                            print('match',p['dataset'],p['qid'],p['stage'],j,c['status'],flush=True)
                        if stop:break
        finally:
            lp,mp=pending();complete=not lp and not mp
            files=['decision_groups.json','unavailable_groups.json','original_plans.json','local_tasks.json','public_action_plans.jsonl'];ready=collections.Counter();invalid=collections.Counter()
            if complete:
                outrows=[]
                for sid,p in original.items():
                    nodes=p['payload']['graph']['nodes'] or [];ids=[n['id'] for n in nodes];draws={};cost=[]
                    for i in ids:
                        z=lrec[core.digest([sid,i])];c=z['call'];cost.append((c.get('usage') or {}).get('total_tokens'));v=None if fa.filter_tag(c) else sr.parse_call('local_'+i,c,step.LOCAL,step.payload(p,i),step,legacy=z['legacy'])
                        if v is not None:draws[i]=v
                    r={k:p[k] for k in ('qid','dataset','split','snapshot_id')};r['status']='ready' if ids and len(ids)==len(draws) else 'unavailable';r['logical_tokens']=sum(x for x in cost if type(x)==int);r['missing_usage']=sum(type(x)!=int for x in cost)
                    if r['status']=='ready':
                        base=step.feature_rows(p['payload'],draws);r.update(graph=p['payload']['graph'],base=[base[i] for i in ids],texts=[re.sub(r'\[\[(s\d+)\]\]',lambda m:draws[m[1]]['answer'] if m[1] in n['depends_on'] and draws[m[1]]['state']=='S' else ' ',n['question']) for n in nodes]);ready[p['dataset']]+=1
                    else:invalid[p['dataset']]+=1
                    outrows.append(r)
                ef.atomic_lines(out/'original_features.jsonl',outrows);core.atomic(out/'match_records.json',mrec);files+=['original_features.jsonl','match_records.json']
            fresh=[z['call'] for k,z in lrec.items() if k not in lr]+[c for k,z in mrec.items() if k not in mr for c in z['attempts']];fail=[core.read(p)['call'] for p in (out/'failures').glob('*.json')]
            rep=dict(status='FORMAL_A3_PUBLIC_INPUTS_COMPLETE' if complete else 'FORMAL_A3_PUBLIC_INPUTS_PARTIAL' if a.live else 'FORMAL_A3_PUBLIC_INPUT_PLAN_COMPLETE',complete=complete,api_calls_this_run=new,stop_reason=stop,**counts(),original_ready=dict(ready),original_unavailable=dict(invalid),new_recorded_calls=len(fresh),new_reported_tokens=sum((c.get('usage') or {}).get('total_tokens') or 0 for c in fresh),missing_usage=sum(type((c.get('usage') or {}).get('total_tokens'))!=int for c in fresh),failed_requests=len(fail),config=cfg,output_sha256={n:core.sha(out/n) for n in files},notes=['All public candidate groups independent of future reply success. Current invalid A1 records retained, routed to original features; absent graph remains unavailable.','Original graph features prepared for V0 and C-Flat fallback, not a retrained strict V1. No prediction, answer, feedback, gold, test or model training.','No repeated successful exact original or matching request; missing fields retained. Full budget and external baselines not completed.'])
            core.atomic(out/'report.json',rep);print(json.dumps({k:v for k,v in rep.items() if k!='config'},indent=2),flush=True);print('REPORT:',out/'report.json',flush=True)
if __name__=='__main__':main()
