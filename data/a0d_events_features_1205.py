#!/usr/bin/env python3
"""1205 batch event supervision and online-feature collection. No test/gold.
Default: read-only provenance/routing preflight. --write-events: offline targets.
--live: current-evidence-only feature requests, separately stored from labels.
Requires existing A0-D scripts, a1u_1205.py and original step09 code/caches.
"""
import argparse, collections, copy, fcntl, importlib.util, json, math, os, re, sys, tempfile
from pathlib import Path
import a0d_batch_labels_1205 as lab
import a0d_build_schema_v2 as h
import a1u_1205 as core
VERSION='advanced-a0d-events-features-1205-v1'
LABEL='advanced_v1/A0-D/batch_labels_1205_v1/bca1c8634d227ae7/report.json'
OLD=('pilot_step09_uq/e02235e0fdb3097c/report.json','train_supervision_batch/2d22c2ed294742da/uq/report.json','validation_supervision_batch/b5ba970ccabb2046/uq/report.json')
MODEL='qwen3.8-flash'; ENDPOINT='https://dashscope.aliyuncs.com/compatible-mode/v1'
need=lab.need

def index(xs,key):
    d={key(x):x for x in xs};need(len(d)==len(xs),'duplicate key');return d

def load_step09(root):
    spec=importlib.util.spec_from_file_location('adv_original_step09',root/'09_collect_uncertainty_features.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def source(root):
    lp=root/LABEL;d=h.read(lp);cfg=d['config'];need(d['complete'] is True and d['summary']['completed_snapshots']==532 and cfg['version']==lab.VERSION,'incomplete/unexpected label report')
    need(cfg['script_sha256']==h.sha(Path(lab.__file__)),'label script changed')
    for k,v in cfg['source_sha256'].items():need(h.sha(root/k)==v,'label source hash mismatch '+k)
    for k,v in cfg['helpers'].items():need(h.sha(Path(lab.__file__).parent/k)==v,'label helper mismatch '+k)
    pp,_,cohort,hh=lab.preflight(root,root/cfg['schema_report']);need(cfg['source_sha256']==hh and cfg['selection']==[p['snapshot_id'] for p in pp],'label selection mismatch')
    need(h.read(lp.parent/'cohort.json')==cohort,'cohort mismatch')
    lfile=lp.parent/'snapshot_labels.jsonl';need(h.sha(lfile)==d['output_sha256'][lfile.name],'label export hash mismatch')
    rr=lab.batch.rows(lfile);idx=index(rr,lambda r:r['snapshot_id']);need(list(idx)==cfg['selection'],'label order mismatch')
    for p in pp:
        r=idx[p['snapshot_id']];need(all(r[k]==v for k,v in p.items()),'label packet mismatch')
        shard=h.read(lp.parent/'snapshots'/(p['snapshot_id']+'.json'));need({k:v for k,v in shard.items() if k not in ('calls','failed_calls')}==r,'label shard mismatch')
        need(set(shard['calls'])==set(lab.MODELS),'missing annotator')
        for m,c in shard['calls'].items():
            need(c['input']==p['payload'] and c['prompt_sha256']==h.digest([{'role':'system','content':lab.PROMPT},{'role':'user','content':h.canonical(p['payload'])}]),'annotator input mismatch')
            need(c['status'] not in ('transport_error','model_mismatch'),'unfinished annotation')
            if c['status']=='ok':need(c['parsed']==lab.parse(json.loads(c['raw_reply']),p['payload']),'annotation parse mismatch')
        need(r['policies']=={k:lab.merge(p['payload'],shard['calls'],k) for k in lab.POLICIES},'label merge mismatch')
    inp=root/'advanced_v1/A0-D/inputs_v1';ir=h.read(inp/'report.json'); hashes={str(lp.relative_to(root)):h.sha(lp),str(lfile.relative_to(root)):h.sha(lfile),**hh};data={}
    for sp in ('train','val'):
        data[sp]={}
        for k in ('snapshots','actions','offline_feedback'):
            rel=f'{sp}/{k}.jsonl';p=inp/rel;need(h.sha(p)==ir['output_sha256'][rel],'input hash '+rel);hashes[str(p.relative_to(root))]=h.sha(p);data[sp][k]=lab.batch.rows(p)
    return pp,rr,cohort,data,hashes,h.read(root/cfg['schema_report'])['records']

def pair_policy(x,y,p):
    b1=index(x['bindings'],lambda z:z['id']);b2=index(y['bindings'],lambda z:z['id']);f1=index(x['facts'],lambda z:z['id']);f2=index(y['facts'],lambda z:z['id']);s1=index(x['states'],lambda z:z['fact_id']);s2=index(y['states'],lambda z:z['fact_id']);bs=[];fs=[];changed=set();norm=lab.seed.norm
    for slot in p['slots']:
        k=slot['slot_id'];a,b=b1[k],b2[k];u,v=a['label'],b['label'];ev=None
        if u is not None and v is not None:
            ev={(0,0):'still_unbound',(0,1):'acquired',(1,0):'lost',(1,1):'retained'}[u,v]
            if u==v==1 and norm(a['value'])!=norm(b['value']):ev='binding_value_changed_candidate';changed.add(k)
        parents=[b2[e]['label'] for e in slot['parent_slot_ids']];valid=u is not None and v is not None and all(z is not None for z in parents)
        bs.append(dict(id=k,before=u,after=v,before_value=a['value'],after_value=b['value'],event=ev,event_mask=int(ev is not None),parent_after_ready=lab.gate(parents),binding_event_bce_mask=int(valid)))
    for fact in p['facts']:
        k=fact['fact_id'];a,b=f1[k],f2[k];u,v=a['label'],b['label'];z,w=s1[k]['state'],s2[k]['state'];m=lab.gate([b2[e]['label'] for e in fact['J']]);rebind=bool(changed&set(fact['J']));ev=None
        if u is not None and v is not None:
            ev={(0,0):'still_missing',(0,1):'acquired',(1,0):'invalidated',(1,1):'retained'}[u,v]
            if u==v==1 and (rebind or norm(a['value'])!=norm(b['value'])):ev='supported_value_changed_candidate'
        # Mentor A2-T: select g/k by independently known f_before; post J must be bound.
        # A 0->1 from blocked is valid if f_before was independently known, never imputed.
        fs.append(dict(id=k,before_support=u,after_support=v,before_value=a['value'],after_value=b['value'],before_state=z,after_state=w,state_event=z+'->'+w if z is not None and w is not None else None,after_J_bound=m,support_event=ev,support_event_bce_mask=int(u is not None and v is not None and m==1),after_state_ce_mask=int(w is not None),rebind_candidate=rebind,recheck_required=rebind))
    return dict(bindings=bs,facts=fs,after_chain_label=y['chain_label'])

def build_events(rr,cohort,data):
    idx=index(rr,lambda r:r['snapshot_id']);qs={r['qid'] for r in rr};co=index(cohort,lambda r:r['qid']);events=[];coverage=collections.Counter()
    for sp,d in data.items():
        aa=index(d['actions'],lambda r:(r['qid'],r['stage']));ff=index(d['offline_feedback'],lambda r:(r['qid'],r['stage']));need(aa.keys()==ff.keys(),'action/feedback coverage')
        for key,a in aa.items():
            f=ff[key];q=a['qid'];need(a['split']==f['split']==sp and a['dataset']==f['dataset']==co[q]['dataset'] and a['before_snapshot_id']==f['before_snapshot_id'],'action identity mismatch')
            if q not in qs:coverage[sp+'/excluded_actions']+=1;continue
            x,y=idx[a['before_snapshot_id']],idx[f['after_snapshot_id']];need(x['qid']==y['qid']==q and x['split']==y['split']==sp,'event snapshot identity')
            need(a['agent'] in a['legal_agents'] and a['remaining_budget']>0 and f['same_evidence']==(x['snapshot_id']==y['snapshot_id']),'invalid action')
            p=x['payload'];p2=y['payload'];need(all(p[k]==p2[k] for k in ('question','facts','slots','bridge_slot_ids')),'schema changed');be={e['unit_id']:e for e in p['visible_evidence']};ae={e['unit_id']:e for e in p2['visible_evidence']};need(all(ae.get(k)==v for k,v in be.items()),'noncumulative evidence')
            events.append(dict(qid=q,split=sp,dataset=a['dataset'],stage=a['stage'],round=a['round'],agent=a['agent'],before_snapshot_id=x['snapshot_id'],after_snapshot_id=y['snapshot_id'],same_evidence=f['same_evidence'],feedback_status=f['feedback_status'],new_unit_ids=sorted(ae.keys()-be.keys()),policies={k:pair_policy(x['policies'][k],y['policies'][k],p) for k in lab.POLICIES}));coverage[sp+'/included_actions']+=1
    need(len(events)==9*len(qs),'missing candidate action paths');return events,dict(coverage)

def event_summary(ee):
    out={}
    for sp in ('train','val'):
        for ds in ('hotpotqa','musique'):
            es=[e for e in ee if e['split']==sp and e['dataset']==ds];group=dict(actions=len(es),questions=len({e['qid'] for e in es}),changed_evidence_actions=sum(not e['same_evidence'] for e in es),policies={})
            for pol in lab.POLICIES:
                counts=collections.Counter();unique=collections.Counter();seen=set();b2m=set();m2s=set()
                for e in es:
                    key=(e['qid'],e['before_snapshot_id'],e['after_snapshot_id']);new=key not in seen;seen.add(key);t=e['policies'][pol];c=collections.Counter()
                    for z in t['bindings']:
                        c['binding_'+str(z['event'])]+=1;c['binding_event_bce_valid']+=z['binding_event_bce_mask']
                    for z in t['facts']:
                        c['state_'+str(z['state_event'])]+=1;c['support_'+str(z['support_event'])]+=1;c['support_event_bce_valid']+=z['support_event_bce_mask'];c['after_state_ce_valid']+=z['after_state_ce_mask'];c['rebind_candidate']+=int(z['rebind_candidate'])
                        if z['state_event']=='B->M':b2m.add(e['qid'])
                        if z['state_event']=='M->S':m2s.add(e['qid'])
                    c['after_chain_bce_valid']+=int(t['after_chain_label'] is not None);counts.update(c)
                    if new:unique.update(c)
                group['policies'][pol]=dict(action_counts=dict(counts),distinct_snapshot_pair_counts=dict(unique),distinct_pairs=len(seen),B_to_M_questions=len(b2m),M_to_S_questions=len(m2s))
            out[sp+'/'+ds]=group
    return out

def graph_for(packet,meta,legacy=False):
    # Old feature extractor recognizes [[sNN]], so fresh graph gets a reversible internal ID map.
    p=packet['payload'];facts=p['facts'];ms={f['fact_id']:f for f in meta['facts']};prod={e:s['producer_fact_ids'][0] for s in p['slots'] for e in [s['slot_id']]};ids={f['fact_id']:(ms[f['fact_id']]['node_id'] if legacy else f's{i:02d}') for i,f in enumerate(facts,1)};need(len(set(ids.values()))==len(ids),'duplicate graph ids')
    nodes=[]
    for f in facts:
        text=f['relation'];deps=[ids[prod[e]] for e in f['I']];refs=set(re.findall(r'\[\[([^\]]+)\]\]',text));need(refs==set(f['I']),'fact relation refs differ from I')
        text=re.sub(r'\[\[([^\]]+)\]\]',lambda m:'[['+ids[prod[m[1]]]+']]',text)
        nodes.append(dict(id=ids[f['fact_id']],question=text,depends_on=sorted(set(deps))))
    order=[];remaining=nodes[:]
    while remaining:
        ready=next((n for n in remaining if set(n['depends_on'])<={z['id'] for z in order}),None);need(ready is not None,'cyclic graph');order.append(ready);remaining.remove(ready)
    return {'nodes':order},ids

def canonical_graph(g):return {n['id']:(n['question'],sorted(n['depends_on'])) for n in g['nodes']}

def legacy_jobs(root,step):
    cfgpath=root/'train_models_full/8c321e9f828c1c8c/config.json';cfg=h.read(cfgpath);valpath=root/'validation_supervision_batch/b5ba970ccabb2046/config.json';vc=h.read(valpath);out={};hashes={str(cfgpath.relative_to(root)):h.sha(cfgpath),str(valpath.relative_to(root)):h.sha(valpath)}
    for i,rel in enumerate(OLD):
        path=root/rel;d=h.read(path);c=d['config'];hh=h.sha(path);hashes[rel]=hh
        if i<2:need(cfg['source_sha256']['/mnt/sda1/data/home/shizaiqi/MARL/marl/zuixin/'+rel]==hh,'train UQ hash mismatch')
        else:need(vc['uq']=={k:v for k,v in c.items() if k!='batch_wrapper_sha256'} and c['batch_wrapper_sha256']==vc['wrapper_sha256'],'validation UQ config mismatch')
        need(c['model']==c['revision']==MODEL and c['base_url']==ENDPOINT and c['temperature']==.7 and c['max_tokens']==2048 and c['features']==list(core.FEATURES) and c['prompts']['local']==step.LOCAL,'original UQ protocol mismatch')
        for j in d['jobs']:
            sid=j['snapshot_id'];need(sid not in out,'duplicate UQ snapshot');out[sid]=j
    need(len(out)==647,'UQ cohort coverage');return out,hashes

def route(packet,r,old,step):
    p=packet['payload'];meta=r['structure'];g,ids=graph_for(packet,meta,True);base=None;reason='graph_changed';oldg=old['payload']['graph']
    need(all(old[k]==packet[k] for k in ('qid','snapshot_id','dataset','evidence_version_id')) and old['payload']['question']==p['question'] and old['payload']['visible_evidence']==p['visible_evidence'],'legacy snapshot identity mismatch')
    need(old['graph_id']==r['graph_id'],'old graph identity')
    if r['routing']['feature_route']=='legacy13_candidate_verify_dependencies' and canonical_graph(g)==canonical_graph(oldg):
        draws={};reason='legacy_draw_invalid'
        for n in oldg['nodes']:
            c=old['calls'].get('local_'+n['id']+'_0',{});payload=step.payload(old,n['id'])
            if c.get('status')!='ok':break
            need(c['input']==payload and c['served_model']==MODEL and c['finish_reason']=='stop','legacy draw provenance')
            need(c['prompt_sha256']==h.digest(step.ref.messages(step.LOCAL,payload)),'legacy prompt mismatch');need(step.valid(json.loads(c['raw_reply']),'local',payload)==c['output'],'legacy draw parse mismatch');draws[n['id']]=c['output']
        if len(draws)==len(oldg['nodes']):
            f=step.feature_rows(old['payload'],draws);base=[f[ids[x['fact_id']]] for x in p['facts']];reason='verified_legacy13'
    if base is None:g,ids=graph_for(packet,meta,False)
    # Only public material enters these plans; label report is not an LLM input.
    return dict(qid=packet['qid'],split=packet['split'],dataset=packet['dataset'],snapshot_id=packet['snapshot_id'],structure=meta,public_payload=p,feature_graph=g,fact_to_feature_node=ids,route=reason,base13=base)

def check_parse(x,p):
    ev={e['unit_id']:e['text'] for e in p['visible_evidence']};out={};errors=[]
    for g,ids,names,loc in [('facts',[f['fact_id'] for f in p['facts']],core.FACT_CHECKS,'locatable_support'),('slots',p['bridge_slot_ids'],core.SLOT_CHECKS,'locatable_binding')]:
        rr=x.get(g,[]) if isinstance(x,dict) else [];rr=rr if isinstance(rr,list) else [];out[g]={}
        for k in ids:
            hit=[z for z in rr if isinstance(z,dict) and z.get('id')==k];z=hit[0] if len(hit)==1 else {};v={}
            for n in names:
                t=z.get(n);v[n]=t if type(t)==int and t in (0,1) else None
                if n not in z or (t is not None and v[n] is None):errors.append([g,k,n,'missing/invalid'])
            evidence=z.get('evidence');valid=isinstance(evidence,list) and bool(evidence) and all(isinstance(e,dict) and isinstance(e.get('unit_id'),str) and isinstance(e.get('quote'),str) and e['quote'].strip() and e['quote'] in ev.get(e['unit_id'],'') for e in evidence)
            if v[loc]==1 and not valid:v[loc]=None;errors.append([g,k,loc,'unverifiable citation'])
            out[g][k]=v
    out['errors']=errors;return out

def feature_record(plan,draws,checks,step):
    p=plan['public_payload'];ids=[f['fact_id'] for f in p['facts']];bs=p['bridge_slot_ids'];base=plan['base13'];g=plan['feature_graph'];mp=plan['fact_to_feature_node']
    if base is None:
        if len(draws)!=len(g['nodes']):return dict(status='fallback_invalid_base13')
        f=step.feature_rows(dict(question=p['question'],graph=g,visible_evidence=p['visible_evidence']),draws);base=[f[mp[i]] for i in ids]
    need(len(base)==len(ids) and all(len(x)==13 and all(math.isfinite(y) for y in x) for x in base),'invalid base13')
    def enc(group,k,names):return [v for name in names for v in (float(checks[group][k][name] or 0),float(checks[group][k][name] is not None))]
    u=[list(b)+enc('facts',i,core.FACT_CHECKS) for i,b in zip(ids,base)];v=[]
    for e in bs:
        xs=[b for b,f in zip(base,p['facts']) if e in f['J']];need(bool(xs),'unused shared slot');v.append([sum(col)/len(xs) for col in zip(*xs)]+enc('slots',e,core.SLOT_CHECKS))
    return dict(status='feature_ready',fact_order=ids,bridge_order=bs,feature_u=u,feature_v=v)

def atomic_lines(path,rows):
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=path.parent,delete=False) as f:
        for row in rows:f.write(h.canonical(row)+'\n')
        f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,path)

def self_test():
    p=dict(question='synthetic',slots=[dict(slot_id='e1',parent_slot_ids=[],producer_fact_ids=['f1'])],bridge_slot_ids=['e1'],facts=[dict(fact_id='f1',relation='Who directs A?',I=[],O=['e1'],J=['e1']),dict(fact_id='f2',relation='Where was [[e1]] born?',I=['e1'],O=[],J=['e1'])],visible_evidence=[dict(unit_id='u',title='T',text='A is directed by X.')]);meta=dict(facts=[dict(fact_id='f1',node_id='s01'),dict(fact_id='f2',node_id='s02')]);pk=dict(payload=p)
    g,ids=graph_for(pk,meta);need(g['nodes'][1]['depends_on']==['s01'] and g['nodes'][1]['question']=='Where was [[s01]] born?','graph mapping')
    def lbl(b,fs,ss):return dict(bindings=[dict(id='e1',label=b,value='X' if b else None)],facts=[dict(id=f['fact_id'],label=y,value='X' if y else None) for f,y in zip(p['facts'],fs)],states=[dict(fact_id=f['fact_id'],state=y) for f,y in zip(p['facts'],ss)],chain_label=int(all(fs)) if None not in fs else None)
    t=pair_policy(lbl(0,[0,0],['M','B']),lbl(1,[1,0],['S','M']),p);need(t['facts'][1]['state_event']=='B->M' and t['facts'][1]['support_event_bce_mask']==1,'unlock');t=pair_policy(lbl(0,[0,None],['M','B']),lbl(1,[1,0],['S','M']),p);need(t['facts'][1]['support_event_bce_mask']==0,'unknown not imputed')
    c=check_parse({'facts':[dict(id='f1',entity_match=1,relation_match=1,locatable_support=1,evidence=[dict(unit_id='u',quote='not present')])]},p);need(c['facts']['f1']['locatable_support'] is None,'bad quote');pl=dict(public_payload=p,base13=[[0.]*13,[2.]*13],feature_graph=g,fact_to_feature_node=ids);r=feature_record(pl,{},c,None);need(len(r['feature_u'][0])==19 and r['feature_v'][0][:13]==[1.]*13,'feature encoding')
    print('SELF-TEST PASS (synthetic, zero API)')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');ap.add_argument('--write-events',action='store_true');ap.add_argument('--live',action='store_true');ap.add_argument('--split',choices=['train','val'],default='train');ap.add_argument('--max-new-calls',type=int,default=0);a=ap.parse_args()
    if a.self_test:self_test();return
    root=a.root.resolve();pp,rr,cohort,data,hashes,recs=source(root);step=load_step09(root);old,hh=legacy_jobs(root,step);hashes.update(hh);hashes['09_collect_uncertainty_features.py']=h.sha(root/'09_collect_uncertainty_features.py');ri=index(recs,lambda r:r['qid']);plans=[route(p,ri[p['qid']],old[p['snapshot_id']],step) for p in pp];ee,cov=build_events(rr,cohort,data)
    # Features config excludes label values; label provenance stored only in offline event report.
    cfg=dict(version=VERSION,script_sha256=h.sha(Path(__file__)),core_sha256=h.sha(Path(core.__file__)),source_sha256={k:v for k,v in hashes.items() if 'batch_labels_' not in k and 'offline_feedback' not in k and 'actions.jsonl' not in k},model=MODEL,endpoint=ENDPOINT,local_temperature=.7,local_max_tokens=2048,checks_temperature=0,checks_max_tokens=4096,local_prompt=step.LOCAL,checks_prompt=core.PROMPT,selection=[p['snapshot_id'] for p in plans],plans_sha256=h.digest(plans));out=root/'advanced_v1/A1-U/batch_features_1205_v1'/h.digest(cfg)[:16]
    summary=dict(status='PREFLIGHT_PASS',planned_snapshots=len(plans),planned_actions=len(ee),action_coverage=cov,feature_routes={sp:dict(collections.Counter(p['route'] for p in plans if p['split']==sp)) for sp in ('train','val')},planned_calls={sp:sum(1+(len(p['feature_graph']['nodes']) if p['base13'] is None else 0) for p in plans if p['split']==sp) for sp in ('train','val')},event_summary=event_summary(ee),api_calls=0,feature_output=str(out));print(json.dumps(summary,indent=2),flush=True)
    if a.write_events:
        ec=dict(version=VERSION,source_sha256=hashes,script_sha256=h.sha(Path(__file__)));eo=root/'advanced_v1/A0-D/batch_events_1205_v1'/h.digest(ec)[:16];eo.mkdir(parents=True,exist_ok=True);ep=eo/'offline_events.jsonl';rp=eo/'report.json'
        if rp.exists():need(h.read(rp)['config']==ec and h.read(rp)['output_sha256']==h.sha(ep),'existing event export mismatch')
        else:atomic_lines(ep,ee);h.atomic(rp,dict(config=ec,summary=summary['event_summary'],coverage=cov,output_sha256=h.sha(ep),human_approved=0,notes=['Silver labels only; value changes are normalized-string candidates, not confirmed entity corrections.','Offline supervision, never online model input. No actual baseline fallback executed.']))
        print('EVENTS:',rp,flush=True)
    if not a.live:return
    need(a.max_new_calls>0,'explicit positive call cap required');need(os.environ.get('MARL_BASE_URL','').rstrip('/')==ENDPOINT and os.environ.get('MARL_API_KEY'),'configure MARL API environment');out.mkdir(parents=True,exist_ok=True);sh=out/'snapshots';sh.mkdir(exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cp=out/'config.json';h.atomic(cp,cfg) if not cp.exists() else need(h.read(cp)==cfg,'resume config mismatch');records={}
        for p in plans:
            f=sh/(p['snapshot_id']+'.json')
            if f.exists():
                r=h.read(f);need(r['plan_sha256']==h.digest(p),'resume plan mismatch');records[p['snapshot_id']]=r
        if a.split=='val':need(all('feature' in records.get(p['snapshot_id'],{}) for p in plans if p['split']=='train'),'finish train first')
        n=0
        def save(p,r):h.atomic(sh/(p['snapshot_id']+'.json'),r);records[p['snapshot_id']]=r
        def report():
            calls=[c for r in records.values() for c in r['calls'].values()];done=[r for r in records.values() if 'feature' in r];s=dict(planned_snapshots=len(plans),completed_snapshots=len(done),ready_snapshots=sum(r['feature']['status']=='feature_ready' for r in done),feature_status_counts=dict(collections.Counter(r['feature']['status'] for r in done)),logical_attempts=len(calls),new_calls_this_run=n,reported_tokens=sum((c.get('usage') or {}).get('total_tokens') or 0 for c in calls),uncached_reported_tokens=sum((c.get('usage') or {}).get('total_tokens') or 0 for c in calls if not c.get('cache_hit')),missing_usage_calls=sum(type((c.get('usage') or {}).get('total_tokens'))!=int for c in calls),call_status_counts=dict(collections.Counter(c['status'] for c in calls)),known_fact_checks=sum(sum(v is not None for v in z.values()) for c in calls if c.get('status')=='ok' and 'facts' in c.get('parsed',{}) for z in c['parsed']['facts'].values()),known_slot_checks=sum(sum(v is not None for v in z.values()) for c in calls if c.get('status')=='ok' and 'slots' in c.get('parsed',{}) for z in c['parsed']['slots'].values()),by_split={sp:sum('feature' in records.get(p['snapshot_id'],{}) for p in plans if p['split']==sp) for sp in ('train','val')});complete=len(done)==len(plans);outputs={}
            if complete:
                fp=out/'online_features.jsonl';atomic_lines(fp,[dict(qid=p['qid'],split=p['split'],dataset=p['dataset'],snapshot_id=p['snapshot_id'],structure=p['structure'],route=p['route'],**records[p['snapshot_id']]['feature']) for p in plans]);outputs[fp.name]=h.sha(fp)
            h.atomic(out/'report.json',dict(config=cfg,summary=s,complete=complete,output_sha256=outputs,notes=['Separate extra check call for compatibility with immutable old feature caches; not yet integrated same-call protocol.','Fresh base13 uses original local draw protocol; no gold/labels. Invalid base13 explicit fallback.','No trained predictions; no actual baseline fallback.']));print(json.dumps(s,indent=2));print('COMPLETE:',complete);print('REPORT:',out/'report.json')
        try:
            for p in plans:
                if p['split']!=a.split:continue
                sid=p['snapshot_id'];r=records.get(sid,dict(plan_sha256=h.digest(p),calls={}));
                if 'feature' in r:continue
                j=dict(payload=dict(question=p['public_payload']['question'],graph=p['feature_graph'],visible_evidence=p['public_payload']['visible_evidence']));tasks=[]
                if p['base13'] is None:
                    for node in p['feature_graph']['nodes']:tasks.append(('local_'+node['id'],step.LOCAL,step.payload(j,node['id']),.7,2048))
                tasks.append(('checks',core.PROMPT,p['public_payload'],0,4096))
                for k,prompt,payload,temp,mt in tasks:
                    if k in r['calls']:
                        c=r['calls'][k];need(c['input']==payload and c['prompt_sha256']==h.digest([{'role':'system','content':prompt},{'role':'user','content':h.canonical(payload)}]),'stored request mismatch');need(c['status'] not in ('transport_error','model_mismatch'),'stored transport/model error; inspect before retry');continue
                    if n>=a.max_new_calls:break
                    cache=out/'cache'/sid;cache.mkdir(parents=True,exist_ok=True)
                    client=step.SamplingClient(cache/(k+'.sqlite'),ENDPOINT,MODEL,MODEL,os.environ['MARL_API_KEY'],max_tokens=mt,temperature=temp)
                    try:c=h.call(client,MODEL,prompt,payload,lambda x:check_parse(x,payload) if k=='checks' else step.valid(x,'local',payload))
                    finally:client.close()
                    r['calls'][k]=c;n+=1;save(p,r);need(c['status'] not in ('transport_error','model_mismatch'),'transport/model error saved; stopped')
                if len(r['calls'])==len(tasks):
                    draws={k[6:]:c['parsed'] for k,c in r['calls'].items() if k.startswith('local_') and c['status']=='ok'};c=r['calls']['checks'];checks=c['parsed'] if c['status']=='ok' else check_parse({},p['public_payload']);r['feature']=feature_record(p,draws,checks,step);save(p,r);print(p['split'],p['dataset'],sid[:12],r['feature']['status'],flush=True)
                if n>=a.max_new_calls:break
        finally:
            need(all(h.sha(root/k)==v for k,v in hashes.items()),'source changed during run');report()
if __name__=='__main__':main()
