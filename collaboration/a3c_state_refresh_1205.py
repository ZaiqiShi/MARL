#!/usr/bin/env python3
"""A3-C unified-query development state refresh. Read-only preflight by default.
Reuses exactly matching frozen A1 feature inputs; fresh public-only feature calls
for new evidence. Frozen A1 weights, no labels, no fit, no test. Produces public
state/action plans separately from realized feedback edges. Not policy rollout.
"""
import argparse, collections, copy, fcntl, json, os, re, sys
from pathlib import Path
import torch
import a0d_prepare as prep
import a0d_batch_labels_1205 as lab
import a0d_events_features_1205 as ef
import a1u_1205 as core
import a3c_unified_collect_1205 as collector

VERSION='advanced-a3c-state-refresh-1205-v1'
SOURCE='advanced_v1/A3-C/unified_collect_1205_v1/b6c59445dd6ac93c/report.json'
OLD_FEATURES='advanced_v1/A1-U/batch_features_1205_v1/a35777a99e5a0f43/report.json'
A2_PREFLIGHT='advanced_v1/A2-T/input_preflight_1205_v1/1df910d0df8b3017/report.json'
DS=collector.DS; AGENTS=collector.AGENTS; GOOD=collector.GOOD; SEEDS=(42,43,44)
need=core.need; h=ef.h

def build(records,schemas,raw):
    """Use only observations available at that state. Keep unsuccessful actions.
    State hash: qid, frozen graph, evidence. Decision key also includes history.
    """
    snaps={}; states=[]; actions=[]; edges=[]; cohort=[]
    for r in records:
        q,ds=r['qid'],r['dataset'];s=schemas[q];obs0=r['initial_observation'];g=r['graph_id']
        need(r['split']==s['split']=='val' and ds==s['dataset'] and q==obs0['qid'],'identity')
        need(obs0['question']==s['payload']['question'] and prep.visible(r['initial_units'])==s['payload']['initial_visible_evidence'],'initial evidence changed')
        if r['status']=='attempted':need(s['graph_id']==g and s['payload']['old_graph']=={'nodes':r['nodes']},'original graph changed')
        schema_ok=s['status']=='auto_released_candidate'
        cohort.append(dict(qid=q,dataset=ds,split='val',source_status=r['status'],schema_status=s['status'],schema_K=s.get('routing',{}).get('K'),fallback_required=not schema_ok))
        def snapshot(obs,us):
            need(prep.units_from_observation(obs)==us,'evidence reconstruction failed '+q)
            ev=prep.digest(us);sid=prep.digest(dict(qid=q,graph_id=g,evidence_version_id=ev))
            if schema_ok:
                z=dict(qid=q,dataset=ds,split='val',graph_id=g,snapshot_id=sid,evidence_version_id=ev,payload=dict(question=obs['question'],visible_evidence=prep.visible(us)))
                packet=lab.make_packet(s,z)
                need(sid not in snaps or snaps[sid]==packet,'snapshot collision');snaps[sid]=packet
            return sid
        def visit(stage,obs,us,qr,branches):
            sid=snapshot(obs,us);legal=obs['legal_agents'];remaining=obs['remaining_budget'];history=[{k:x[k] for k in ('agent_id','query','status')} for x in obs['history']]
            need(remaining==2-len(history) and legal==([a for a in AGENTS if a not in {x['agent_id'] for x in history}] if remaining else []),'legal agents/history')
            state=dict(qid=q,dataset=ds,split='val',stage=stage,snapshot_id=sid,remaining_budget=remaining,legal_agents=legal,previous_communication=history,schema_status=s['status'],fallback_required=not schema_ok)
            # Raw graph/evidence for explicit fallback adapter; public titles only.
            state['public_payload']=dict(question=obs['question'],graph={'nodes':r['nodes']},visible_evidence=prep.visible(us),candidates=obs['candidates'])
            states.append(state)
            if not remaining:return sid
            if not qr or qr['status']!='ok':return sid
            need(qr['input']==collector.payload(raw,r,obs),'query input mismatch')
            query=qr['query'];need(isinstance(query,str) and query.strip(),'empty query')
            need([b['agent_id'] for b in branches]==legal,'branch order')
            for b in branches:
                a=b['agent_id'];st='R1_'+a if stage=='t0' else 'R2_'+stage[3:]+'_'+a
                candidate=next(c for c in obs['candidates'] if c['agent_id']==a)
                need(set(candidate)=={'agent_id','documents'} and all(set(d)=={'doc_id','title'} for d in candidate['documents']),'private candidate fields')
                key=dict(qid=q,dataset=ds,split='val',stage=st,before_stage=stage,before_snapshot_id=sid,round=3-remaining,agent=a)
                p=copy.deepcopy(snaps[sid]['payload']) if schema_ok else dict(question=obs['question'],graph={'nodes':r['nodes']},visible_evidence=prep.visible(us))
                p.update(query=query,candidate=copy.deepcopy(candidate),remaining_budget=remaining,previous_communication=history)
                actions.append(dict(**key,fallback_required=not schema_ok,payload=p))
                f=b['feedback'];link=b['query'];after_sid=None
                if f is not None:
                    need(link and link['query']==query and link['common_prompt_sha256']==qr['prompt_sha256'],'query not shared')
                    need(f['query']==query and f['agent_id']==a and f['observation_before']==obs,'feedback identity')
                    if f['status'] in GOOD:
                        quotes=f['verified_evidence'];allowed={d['doc_id'] for d in candidate['documents']};need(all(set(x)=={'doc_id','quote'} and x['doc_id'] in allowed and x['quote'].strip() for x in quotes),'invalid feedback')
                        need(bool(quotes)==(f['status']=='ok') and json.loads(f['raw_reply'])=={'evidence':quotes},'reply verification mismatch')
                        expected=dict(obs,remaining_budget=remaining-1,legal_agents=[x for x in legal if x!=a] if remaining>1 else [],history=obs['history']+[dict(agent_id=a,query=query,status=f['status'],evidence=quotes)])
                        need(f['observation_after']==expected,'feedback state mismatch')
                        after_sid=visit(st,expected,b['evidence_after'],b.get('query_common'),b.get('paths',[]))
                        need(b['evidence_version_id']==prep.digest(b['evidence_after']),'evidence version mismatch')
                edges.append(dict(**key,after_snapshot_id=after_sid,feedback_status=f['status'] if f else 'missing',same_evidence=(sid==after_sid) if after_sid else None,query_prompt_sha256=qr['prompt_sha256']))
            return sid
        if r['status']=='attempted':visit('t0',obs0,r['initial_units'],r['query_common'],r['branches'])
    for rows in (states,actions,edges):need(len({(x['qid'],x['stage']) for x in rows})==len(rows),'duplicate stage')
    need({(x['qid'],x['stage']) for x in actions}=={(x['qid'],x['stage']) for x in edges},'edge coverage')
    return snaps,states,actions,edges,cohort

def feature_tasks(p,step):
    j=dict(payload=dict(question=p['public_payload']['question'],graph=p['feature_graph'],visible_evidence=p['public_payload']['visible_evidence']))
    out=[]
    if p['base13'] is None:
        out.extend(('local_'+n['id'],step.LOCAL,step.payload(j,n['id']),.7,2048) for n in p['feature_graph']['nodes'])
    out.append(('checks',core.PROMPT,p['public_payload'],0,4096));return out

def parse_call(k,c,prompt,payload,step,legacy=False):
    need(c['input']==payload and c['prompt_sha256']==h.digest([{'role':'system','content':prompt},{'role':'user','content':h.canonical(payload)}]),'stored feature input mismatch')
    need(c['status'] in ('ok','invalid_response','invalid_output') and c['served_model']==ef.MODEL,'feature transport/model failure')
    if c['status']!='ok':return None
    need(c['finish_reason']=='stop','incomplete feature response')
    x=json.loads(c['raw_reply']);v=ef.check_parse(x,payload) if k=='checks' else step.valid(x,'local',payload)
    need(v==c['output' if legacy else 'parsed'],'feature parse mismatch');return v

def finalize(p,calls,step,legacy_calls=None):
    tasks=feature_tasks(p,step);need(set(calls)=={x[0] for x in tasks},'feature calls incomplete');draws={};checks=None
    for k,prompt,payload,_,_ in tasks:
        v=parse_call(k,calls[k],prompt,payload,step)
        if k=='checks':checks=v
        elif v is not None:draws[k[6:]]=v
    if legacy_calls is not None:
        j=dict(payload=dict(question=p['public_payload']['question'],graph=p['feature_graph'],visible_evidence=p['public_payload']['visible_evidence']))
        for n in p['feature_graph']['nodes']:
            i=n['id'];c=legacy_calls[i];expected=step.payload(j,i);actual=c['input']
            need({k:v for k,v in actual.items() if k!='graph'}=={k:v for k,v in expected.items() if k!='graph'} and ef.canonical_graph(actual['graph'])==ef.canonical_graph(expected['graph']),'legacy closure mismatch')
            # ef.route already checks exact original request; allow only the graph order difference.
            draws[i]=parse_call('local_'+i,c,step.LOCAL,actual,step,legacy=True)
    if checks is None:checks=ef.check_parse({},p['public_payload'])
    feature=ef.feature_record(p,draws,checks,step)
    if feature['status']=='feature_ready':
        g={n['id']:n for n in p['feature_graph']['nodes']};texts=[]
        for i in feature['fact_order']:
            n=g[p['fact_to_feature_node'][i]];texts.append(re.sub(r'\[\[(s\d+)\]\]',lambda m:draws[m[1]]['answer'] if m[1] in n['depends_on'] and draws[m[1]]['state']=='S' else ' ',n['question']))
        feature['lexical_node_texts']=texts
    return feature

def predict(p,f,net):
    ids=f['fact_order'];bs=f['bridge_order'];n,k=len(ids),len(bs);meta=p['structure'];fm={z['fact_id']:z for z in meta['facts']};sm={z['slot_id']:z for z in meta['slots']};need(n>0 and k<=6,'unsupported graph')
    mask=lambda rows,cols,key:torch.tensor([[b in rows[i][key] for b in bs] for i in cols],dtype=torch.bool).reshape(len(cols),k)
    I=mask(fm,ids,'I');J=mask(fm,ids,'J');Pa=mask(sm,bs,'parent_slot_ids')
    u=torch.tensor(f['feature_u'],dtype=torch.float32).reshape(n,19);v=torch.tensor(f['feature_v'],dtype=torch.float32).reshape(k,19)
    with torch.no_grad():o=net(u,v,I,J,Pa)
    need(abs(float(o['q'].sum())-1)<2e-6 and bool(torch.allclose(o['p'].sum(-1),torch.ones(n),atol=2e-6,rtol=0)),'posterior normalization')
    return dict(feature_u=u.tolist(),feature_v=v.tolist(),**{('p_BMS' if key=='p' else key):o[key].tolist() for key in ('b','q','r','p','theta','s','binding_prob','C','C_ind','F')})

def source(root):
    rp=root/SOURCE;rep=core.read(rp);cfg=rep['config'];raw=collector.setup(root)
    need(rep['complete'] and rep['status']=='UNIFIED_COLLECT_COMPLETE' and rp.parent.name==raw.pilot.digest(cfg)[:16],'unified source incomplete')
    need(cfg['version']==collector.VERSION and cfg['script_sha256']==core.sha(Path(collector.__file__)) and cfg['query_prompt']==collector.QUERY,'collector changed')
    need(cfg['source_sha256']==core.sha(root/collector.RAW) and cfg['environment_manifest_sha256']==core.sha(root/'environments_v2_1/manifest.json'),'source changed')
    for k,v in cfg['dependencies'].items():need(core.sha(root/k)==v,'collector dependency changed '+k)
    rr=rep['records'];need(len(rr)==60 and collections.Counter(r['dataset'] for r in rr)=={ds:30 for ds in DS} and collector.summary(rr)==rep['summary'],'unified summary mismatch')
    # Replay original frozen schema recovery, without reading silver labels.
    sp=root/lab.DEFAULT;old_packets,_,coh,hashes=lab.preflight(root,sp);schemas={r['qid']:r for r in core.read(sp)['records'] if r['split']=='val'};need(set(schemas)=={r['qid'] for r in rr},'qid coverage')
    snaps,states,actions,edges,cohort=build(rr,schemas,raw)
    step=ef.load_step09(root);old,hh=ef.legacy_jobs(root,step);hashes.update(hh)
    op=root/OLD_FEATURES;orep=core.read(op);need(orep['complete'] and orep['config']['local_prompt']==step.LOCAL and orep['config']['checks_prompt']==core.PROMPT,'old feature protocol')
    fp=op.parent/'online_features.jsonl';need(core.sha(fp)==orep['output_sha256'][fp.name],'old feature file hash');of={x['snapshot_id']:x for x in core.rows(fp)};oldp={x['snapshot_id']:x for x in old_packets}
    plans=[];reused={};legacy={};shard_hashes={}
    for sid,p in sorted(snaps.items()):
        s=schemas[p['qid']];plan=None
        if sid in oldp:
            need(p==oldp[sid],'same snapshot changed packet');plan=ef.route(p,s,old[sid],step)
            sf=op.parent/'snapshots'/(sid+'.json');z=core.read(sf);shard_hashes[sid]=core.sha(sf);need(z['plan_sha256']==h.digest(plan),'old feature plan hash')
            if plan['base13'] is not None:legacy[sid]={n['id']:old[sid]['calls']['local_'+n['id']+'_0'] for n in plan['feature_graph']['nodes']}
            f=finalize(plan,z['calls'],step,legacy.get(sid));orig={k:v for k,v in f.items() if k!='lexical_node_texts'}
            need(orig==z['feature'] and of[sid]==dict(qid=p['qid'],split='val',dataset=p['dataset'],snapshot_id=sid,structure=plan['structure'],route=plan['route'],**orig),'old feature replay mismatch')
            # Reuse even invalid cached features: preserve unknown/fallback, no outcome-driven retry.
            reused[sid]=dict(plan_sha256=h.digest(plan),calls=z['calls'],feature=f,source='exact_historical_snapshot')
        else:
            graph,ids=ef.graph_for(p,s['structure'],False);plan=dict(qid=p['qid'],split='val',dataset=p['dataset'],snapshot_id=sid,structure=s['structure'],public_payload=p['payload'],feature_graph=graph,fact_to_feature_node=ids,route='fresh_unified_state',base13=None)
        plans.append(plan)
    # Use the A1 checkpoint already frozen and replayed by A2 input preflight.
    ap=root/A2_PREFLIGHT;ar=core.read(ap);need(ar['summary']['status']=='A2T_INPUT_PREFLIGHT_PASS' and ap.parent.name==core.digest(ar['config'])[:16],'A2 preflight invalid');vp=root/ar['config']['a1_fit'];vr=core.read(vp);need(core.sha(vp)==ar['config']['source_sha256'][str(vp.relative_to(root))] and vr['summary']['status']=='BATCH_DEVELOPMENT_TRAIN_PASS','A1 fit mismatch')
    nets={};weights={}
    for seed in SEEDS:
        rel=f'joint19/seed_{seed}/model.pt';w=vp.parent/rel;hh2=core.sha(w);need(hh2==vr['output_sha256'][rel],'A1 weights mismatch');weights[str(w.relative_to(root))]=hh2;net=core.A1U();net.load_state_dict(torch.load(w,map_location='cpu',weights_only=True));nets[seed]=net.eval()
    hashes.update({SOURCE:core.sha(rp),OLD_FEATURES:core.sha(op),str(fp.relative_to(root)):core.sha(fp),A2_PREFLIGHT:core.sha(ap),str(vp.relative_to(root)):core.sha(vp),**weights,'09_collect_uncertainty_features.py':core.sha(root/'09_collect_uncertainty_features.py')})
    c=dict(version=VERSION,script_sha256=core.sha(Path(__file__)),helpers={Path(m.__file__).name:core.sha(Path(m.__file__)) for m in (prep,lab,ef,core,collector)},source_sha256=hashes,old_feature_shards=shard_hashes,plans_sha256=h.digest(plans),states_sha256=h.digest(states),actions_sha256=h.digest(actions),edges_sha256=h.digest(edges),cohort_sha256=h.digest(cohort),model=ef.MODEL,endpoint=ef.ENDPOINT,local_temperature=.7,checks_temperature=0,local_max_tokens=2048,checks_max_tokens=4096,seeds=list(SEEDS),local_prompt=step.LOCAL,checks_prompt=core.PROMPT)
    return c,plans,states,actions,edges,cohort,reused,legacy,nets,step

def self_test():
    # K=0 and shared K=1, no labels; real posterior code, deterministic.
    for k in (0,1):
        ids=['f01','f02'];bs=['e01'] if k else [];meta=dict(facts=[dict(fact_id=ids[0],I=[],J=bs),dict(fact_id=ids[1],I=bs,J=bs)],slots=[dict(slot_id='e01',parent_slot_ids=[])] if k else [])
        p=dict(structure=meta);f=dict(fact_order=ids,bridge_order=bs,feature_u=[[0.]*19]*2,feature_v=[[0.]*19]*k)
        net=core.A1U();z=predict(p,f,net);assert len(z['q'])==2**k and len(z['p_BMS'])==2 and 0<=z['C']<=1
        if not k:assert abs(z['C']-z['C_ind'])<1e-6
    # Public adapter: one no-evidence branch, two missing replies, both R2
    # candidates retained before feedback. Same evidence shares one snapshot.
    from types import SimpleNamespace
    raw=SimpleNamespace(visible=lambda o:prep.visible(prep.units_from_observation(o)))
    obs=dict(qid='toy',question='What is X?',initial_evidence=[dict(doc_id='a',title='X',text='X exists.')],candidates=[dict(agent_id=a,documents=[dict(doc_id=a,title=a)]) for a in AGENTS],remaining_budget=2,legal_agents=list(AGENTS),history=[])
    us=prep.units_from_observation(obs);nodes=[dict(id='s01',question='What is X?',depends_on=[])];r=dict(qid='toy',dataset='hotpotqa',split='val',graph_id='g',nodes=nodes,initial_observation=obs,initial_units=us,status='attempted')
    def qrec(o):return dict(status='ok',query='What is X?',prompt_sha256=prep.digest(o),input=collector.payload(raw,r,o))
    def branch(a):return dict(agent_id=a,feedback=None,query=None,paths=[])
    r['query_common']=qrec(obs);r['branches']=[branch(a) for a in AGENTS];b=r['branches'][0];after=dict(obs,remaining_budget=1,legal_agents=['C','D'],history=[dict(agent_id='B',query='What is X?',status='no_evidence',evidence=[])])
    b.update(query=dict(query='What is X?',common_prompt_sha256=r['query_common']['prompt_sha256']),feedback=dict(query='What is X?',agent_id='B',observation_before=obs,observation_after=after,verified_evidence=[],status='no_evidence',raw_reply='{"evidence":[]}'),evidence_after=us,evidence_version_id=prep.digest(us),query_common=qrec(after),paths=[branch(a) for a in ('C','D')])
    schema=dict(qid='toy',dataset='hotpotqa',split='val',graph_id='g',status='auto_released_candidate',payload=dict(question=obs['question'],initial_visible_evidence=prep.visible(us),old_graph={'nodes':nodes}),routing={'K':0},structure=dict(facts=[dict(fact_id='f01',node_id='s01',I=[],O=[],J=[])],slots=[]),schema=dict(facts=[dict(fact_id='f01',relation='What is X?',required_slots=[],output_slots=['e01'])],slots=[dict(slot_id='e01',description='answer',kind='string')]))
    snaps,states,acts,edges,cohort=build([r],{'toy':schema},raw);assert len(snaps)==1 and len(states)==2 and len(acts)==len(edges)==5 and sum(e['after_snapshot_id'] is not None for e in edges)==1
    assert all(a['payload']['query']=='What is X?' for a in acts) and len({a['stage'] for a in acts})==5
    # Future reply status does not affect current public action payloads.
    r2=copy.deepcopy(r);r2['branches'][1]['query']=dict(query='What is X?',common_prompt_sha256=r['query_common']['prompt_sha256']);r2['branches'][1]['feedback']=dict(query='What is X?',agent_id='C',observation_before=obs,status='invalid_reply')
    assert build([r2],{'toy':schema},raw)[2]==acts
    print('STATE_REFRESH_SELF_TEST_PASS: K=0/K=1 posterior; same-evidence dedup; missing/invalid candidate retained; no future feedback in action features; zero API calls')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');ap.add_argument('--live',action='store_true');ap.add_argument('--max-new-calls',type=int,default=0);a=ap.parse_args();torch.set_num_threads(1)
    if a.self_test:self_test();return
    root=a.root.resolve();c,plans,states,actions,edges,cohort,reused,legacy,nets,step=source(root);out=root/'advanced_v1/A3-C/state_refresh_1205_v1'/h.digest(c)[:16];records=dict(reused)
    def restore():
        for p in plans:
            sid=p['snapshot_id'];path=out/'snapshots'/(sid+'.json')
            if path.exists():
                z=core.read(path);need(z['plan_sha256']==h.digest(p),'checkpoint plan mismatch')
                if sid in reused:need(z==reused[sid],'historical reuse changed')
                else:
                    tasks={x[0]:x for x in feature_tasks(p,step)}
                    for key,v in z['calls'].items():_,pr,pl,_,_=tasks[key];parse_call(key,v,pr,pl,step)
                    if 'feature' in z:need(z['feature']==finalize(p,z['calls'],step),'resume feature mismatch')
                records[sid]=z
    def stats():
        ss={}
        for ds in DS:
            pp=[p for p in plans if p['dataset']==ds];dd=[p['snapshot_id'] for p in pp];done=[records[x] for x in dd if 'feature' in records.get(x,{})];calls=[v for x in dd if x not in reused for v in records.get(x,{}).get('calls',{}).values()];ss[ds]=dict(fixed_qids=sum(x['dataset']==ds for x in cohort),source_status=dict(collections.Counter(x['source_status'] for x in cohort if x['dataset']==ds)),schema_fallback_qids=sum(x['dataset']==ds and x['fallback_required'] for x in cohort),public_states=sum(x['dataset']==ds for x in states),public_actions=sum(x['dataset']==ds for x in actions),joint_candidate_actions=sum(x['dataset']==ds and not x['fallback_required'] for x in actions),planned_snapshots=len(dd),exact_historical_reuse=sum(x in reused for x in dd),completed_snapshots=len(done),feature_status=dict(collections.Counter(x['feature']['status'] for x in done)),new_logical_calls=len(calls),new_reported_tokens=sum((x.get('usage') or {}).get('total_tokens') or 0 for x in calls),new_uncached_tokens=sum((x.get('usage') or {}).get('total_tokens') or 0 for x in calls if x.get('cache_hit') is False),missing_usage=sum(type((x.get('usage') or {}).get('total_tokens'))!=int for x in calls),pending_calls=sum(len(feature_tasks(p,step))-len(records.get(p['snapshot_id'],{}).get('calls',{})) for p in pp if p['snapshot_id'] not in reused))
        return ss
    restore();print(json.dumps(dict(status='STATE_REFRESH_PREFLIGHT_PASS',summary=stats(),output=str(out),api_calls_this_preflight=0),indent=2),flush=True)
    if not a.live:return
    need(a.max_new_calls>0,'explicit positive call cap required');need(os.environ.get('MARL_BASE_URL','').rstrip('/')==ef.ENDPOINT and os.environ.get('MARL_API_KEY') and os.environ.get('MARL_MODEL')==ef.MODEL and os.environ.get('MARL_MODEL_REVISION')==ef.MODEL,'frozen API environment required')
    out.mkdir(parents=True,exist_ok=True);(out/'snapshots').mkdir(exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);restore();cp=out/'config.json';h.atomic(cp,c) if not cp.exists() else need(core.read(cp)==c,'resume config mismatch');n=0
        def save(p,z):h.atomic(out/'snapshots'/(p['snapshot_id']+'.json'),z);records[p['snapshot_id']]=z
        try:
            for p in plans:
                sid=p['snapshot_id'];z=records.get(sid,dict(plan_sha256=h.digest(p),calls={},source='new_unified_snapshot'))
                if 'feature' in z:continue
                for key,pr,pl,temp,mt in feature_tasks(p,step):
                    if key in z['calls']:continue
                    if n>=a.max_new_calls:break
                    cache=out/'cache'/sid;cache.mkdir(parents=True,exist_ok=True);client=step.SamplingClient(cache/(key+'.sqlite'),ef.ENDPOINT,ef.MODEL,ef.MODEL,os.environ['MARL_API_KEY'],max_tokens=mt,temperature=temp)
                    try:v=h.call(client,ef.MODEL,pr,pl,lambda x:ef.check_parse(x,pl) if key=='checks' else step.valid(x,'local',pl))
                    finally:client.close()
                    z['calls'][key]=v;n+=1;save(p,z);need(v['status'] not in ('transport_error','model_mismatch'),'transport/model failure saved; inspect')
                if len(z['calls'])==len(feature_tasks(p,step)):
                    z['feature']=finalize(p,z['calls'],step);save(p,z);print(p['dataset'],sid[:12],z['feature']['status'],flush=True)
                if n>=a.max_new_calls:break
        finally:
            complete=all('feature' in records.get(p['snapshot_id'],{}) for p in plans);outputs={}
            if complete:
                exports={'public_states':states,'public_actions':actions,'offline_edges':edges,'cohort':cohort,'feature_plans':plans};features=[];post={s:[] for s in SEEDS}
                for p in plans:
                    sid=p['snapshot_id'];z=records[sid];f=z['feature'];calls=list(z['calls'].values())+list(legacy.get(sid,{}).values());cost=sum((x.get('usage') or {}).get('total_tokens') or 0 for x in calls);missing=sum(type((x.get('usage') or {}).get('total_tokens'))!=int for x in calls)
                    ident={k:p[k] for k in ('qid','split','dataset','snapshot_id','structure','route')};features.append(dict(**ident,**f,source=z['source'],logical_feature_tokens=cost,missing_usage_calls=missing))
                    if f['status']=='feature_ready':
                        for seed in SEEDS:post[seed].append(dict(**ident,seed=seed,fact_order=f['fact_order'],bridge_order=f['bridge_order'],**predict(p,f,nets[seed])))
                exports['online_features']=features
                for seed,rr in post.items():exports[f'posterior_seed_{seed}']=rr
                for name,rr in exports.items():path=out/(name+'.jsonl');ef.atomic_lines(path,rr);outputs[path.name]=core.sha(path)
            rep=dict(status='STATE_REFRESH_COMPLETE' if complete else 'STATE_REFRESH_PARTIAL',complete=complete,config=c,summary=stats(),new_calls_this_run=n,output_sha256=outputs,notes=['Offline acquisition of current-state features across branches, not online policy cost.','Historical reuse only for identical evidence, graph and original feature inputs; logical costs retained.','No model refit; no gold, silver targets or test inputs.','Fallback states/actions retained; actual C-Flat/M2 fallback and A2 action matching/rollout not implemented here.'])
            h.atomic(out/'report.json',rep);print(json.dumps({k:v for k,v in rep.items() if k!='config'},indent=2));print('REPORT:',out/'report.json')
if __name__=='__main__':main()
