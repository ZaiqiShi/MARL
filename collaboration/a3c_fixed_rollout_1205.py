#!/usr/bin/env python3
"""Unified-query development fixed-round replay. No training/test. Default zero API.
Uses frozen current-state predictions, then selected feedback only; gold is opened
only after all policy choices. Original 24d baseline and C-Flat fallback use real
old weights. Optional bounded --live fills ONLY missing fallback local draws.
Not a final protocol-matched/equal-token experiment. Matrix17 is an adaptation,
not the original 24d retrained V1. No C assigned to fallback.
"""
import argparse, collections, copy, fcntl, importlib, json, math, os, random, sys
from pathlib import Path
import numpy as np
import torch
import joblib
import a3c_action_refresh_1205 as ar
import a3c_state_refresh_1205 as sr
import a3c_gold_replay_1205 as gr
tr,core,ef,a2=ar.tr,ar.core,ar.ef,ar.a2
need=core.need; SEEDS=tr.SEEDS; DS=tr.DS; AGENTS=gr.AGENTS
ACTION='advanced_v1/A3-C/action_refresh_1205_v1/202bc8927aaaffd4/report.json'
OLD='train_models_full/8c321e9f828c1c8c/results.json'
VERSION='advanced-a3c-fixed-rollout-1205-v1'
POLICIES={
 'V0-original-frozen':('original_dual','delta_F'),
 'Matrix17-F-adapted':('matrix17','delta_F'),
 'MatrixAug-F':('matrix_aug','delta_F'),
 'DirectAug-F':('direct_aug','delta_F'),
 'Persistence-F':('persistence','delta_F'),
 'A2T-NoMatch-F':('joint_no_match','delta_F'),
 'A2T-NoEvent-F':('joint_no_event','delta_F'),
 'V2-A2T-F':('joint_full','delta_F'),
 'V3-Ind':('joint_full','delta_V_ind'),
 'V3-Joint':('joint_full','delta_V_joint'),
 'V3-Static':('joint_static','delta_V_joint'),
 'Random':('random','score'),
}
PAIRS=(('V3-Joint','V3-Ind'),('V3-Joint','V2-A2T-F'),('V2-A2T-F','Matrix17-F-adapted'),('V2-A2T-F','MatrixAug-F'),('V3-Joint','V3-Static'),('V3-Joint','V0-original-frozen'))

def index(rr,key):return gr.index(rr,key)
def select(scores):return gr.pick(scores)
def tcost(c):
    x=(c or {}).get('usage') or {};v=x.get('total_tokens')
    return v if type(v)==int and v>=0 else None

def load(root):
    hashes={}
    def tracked(p,expected=None):
        h=core.sha(p);need(expected is None or h==expected,'source hash mismatch '+str(p));hashes[str(p.relative_to(root))]=h;return p
    arp=tracked(root/ACTION);r=core.read(arp);c=r['config'];need(r['status']=='ACTION_REFRESH_COMPLETE' and r['complete'] and arp.parent.name==core.digest(c)[:16] and c['script_sha256']==core.sha(Path(ar.__file__)),'action report identity')
    sp=tracked(root/ar.SOURCE,c['source_sha256'][ar.SOURCE]);s=core.read(sp);need(s['status']=='STATE_REFRESH_COMPLETE' and s['complete'] and s['config']['script_sha256']==core.sha(Path(sr.__file__)),'state report identity')
    up=tracked(root/sr.SOURCE,s['config']['source_sha256'][sr.SOURCE]);u=core.read(up);need(u['complete'] and u['status']=='UNIFIED_COLLECT_COMPLETE' and sr.collector.summary(u['records'])==u['summary'],'unified source incomplete')
    def export(p,rep,n):return core.rows(tracked(p.parent/n,rep['output_sha256'][n]))
    states=index(export(sp,s,'public_states.jsonl'),lambda z:(z['qid'],z['stage']));actions=index(export(sp,s,'public_actions.jsonl'),lambda z:(z['qid'],z['stage']));cohort=index(export(sp,s,'cohort.jsonl'),lambda z:z['qid']);plans=index(export(sp,s,'feature_plans.jsonl'),lambda z:z['snapshot_id']);features=index(export(sp,s,'online_features.jsonl'),lambda z:z['snapshot_id'])
    posts={seed:index(export(sp,s,f'posterior_seed_{seed}.jsonl'),lambda z:z['snapshot_id']) for seed in SEEDS}
    ap=index(export(arp,r,'public_action_plans.jsonl'),lambda z:(z['qid'],z['stage']));excluded=index(export(arp,r,'excluded_actions.jsonl'),lambda z:(z['qid'],z['stage']))
    need(len(cohort)==60 and len(states)==587 and len(actions)==529 and len(ap)==412 and len(excluded)==117 and not set(ap)&set(excluded) and set(actions)==set(ap)|set(excluded),'unexpected action coverage')
    need(all(actions[k]==p for k,p in ap.items()) and all(actions[k]['fallback_required'] and p['reason']=='schema_fallback' for k,p in excluded.items()),'action source mismatch')
    predictions={seed:index(export(arp,r,f'action_predictions_seed_{seed}.jsonl'),lambda z:(z['qid'],z['stage'])) for seed in SEEDS};af={seed:index(export(arp,r,f'action_features_seed_{seed}.jsonl'),lambda z:(z['qid'],z['stage'])) for seed in SEEDS}
    groups=collections.defaultdict(list)
    for k,p in actions.items():
        st=states[p['qid'],p['before_stage']];need(st['snapshot_id']==p['before_snapshot_id'] and p['agent'] in st['legal_agents'],'action state mismatch');groups[p['qid'],p['before_stage']].append(p)
    for k,gg in groups.items():need({p['agent'] for p in gg}==set(states[k]['legal_agents']) and len({p['payload']['query'] for p in gg})==1,'incomplete/unshared candidate group')
    fp=tracked(root/ar.FIT,c['source_sha256'][ar.FIT]);fit=core.read(fp);need(fit['summary']['status']=='A2T_DEVELOPMENT_TRAIN_PASS','fit source')
    nets={}
    for seed in SEEDS:
        need(set(predictions[seed])==set(af[seed])==set(ap) and set(posts[seed])==set(features)==set(plans),'seed coverage')
        rel=f'joint_full/seed_{seed}/model.pt';w=tracked(fp.parent/rel,fit['output_sha256'][rel]);need(c['source_sha256'][str(w.relative_to(root))]==core.sha(w),'frozen joint weight mismatch');net=tr.make('joint_full');net.load_state_dict(torch.load(w,map_location='cpu',weights_only=True));nets[seed]=net.eval()
        for k,p in ap.items():
            z=predictions[seed][k];f=af[seed][k];need(all(z[t]==f[t]==p[t] for t in tr.IDENTITY) and z['seed']==f['seed']==seed and z['action_id']==f['action_id']==ar.v2.key(p),'prediction identity')
            prior=posts[seed][p['before_snapshot_id']];need(np.array_equal(np.asarray(f['x17'])[:,12:15],np.asarray(prior['p_BMS'])),'prediction prior mismatch')
            for name,zz in z['models'].items():
                pp=np.asarray(zz['p_BMS']);need(pp.shape==np.asarray(prior['p_BMS']).shape and np.all(np.isfinite(pp)) and np.all(pp>=0) and np.allclose(pp.sum(1),1,atol=3e-6,rtol=0),'invalid probability')
                need(abs(zz['F']-pp[:,2].mean())<3e-6 and abs(zz['prior_F']-prior['F'])<3e-6 and abs(zz['delta_F']-(zz['F']-prior['F']))<3e-6,'invalid F')
                if name.startswith('joint'):
                    need(abs(zz['delta_V_joint']-.5*(zz['F']-prior['F']+zz['C']-prior['C']))<3e-6 and abs(zz['delta_V_ind']-.5*(zz['F']-prior['F']+zz['C_ind']-prior['C_ind']))<3e-6,'invalid joint value')
    # Original models and train-fitted preprocessors. No old reference labels used.
    sys.path.insert(0,str(root));m=importlib.import_module('11_train_transition_models');step=ef.load_step09(root)
    op=tracked(root/OLD);old=core.read(op);oc=old['config'];need(op.parent.name==m.pilot.digest(oc)[:16] and oc['seeds']==list(SEEDS) and oc['local_class_order']==list(m.t.C) and oc['transition_class_order']==list(m.C) and oc['local_features']==list(step.FEATURES) and oc['base_features']==list(m.BASE) and oc['extra_features']==list(m.EXTRA),'old model identity')
    bc=core.read(tracked(root/gr.BATCH/'config.json'));need(bc['train_results_sha256']==core.sha(op),'old fit lineage');train={q for f in oc['folds'] for q in f['held_qids']};need(not train&set(cohort),'old train leakage')
    for name,h in oc['code_sha256'].items():tracked(root/name,h)
    oldnets={}
    for run in old['runs']:
        seed=run['seed'];need(run['config_sha256']==m.pilot.digest(oc),'old seed config');p=op.parent/f'seed{seed}'
        w=core.read(tracked(p/'weights.json',run['artifacts_sha256']['weights.json']));pr=joblib.load(tracked(p/'preprocessors.joblib',run['artifacts_sha256']['preprocessors.joblib']))
        need(w['seed']==seed and w['local_class_order']==list(m.t.C) and w['transition_class_order']==list(m.C),'old class order')
        need(all(set(x['train_qids'])<=train for x in w['local'].values()) and set(w['transition']['M2-Matrix']['training_qids'])<=train,'old training provenance')
        net=m.Net('M2-Matrix');net.load_state_dict({n:torch.tensor(v,dtype=torch.float32) for n,v in w['transition']['M2-Matrix']['state_dict'].items()});net.eval();lex=m.Lexical.__new__(m.Lexical);lex.w=pr['word_tfidf'];lex.c=pr['char_tfidf'];oldnets[seed]=(w['local'],net,lex,pr['node_scaler'])
    legacy,lh=ef.legacy_jobs(root,step)
    for rel,h in lh.items():tracked(root/rel,h)
    rr=index(u['records'],lambda z:z['qid']);need(set(rr)==set(cohort),'raw cohort')
    return dict(hashes=hashes,states=states,actions=actions,cohort=cohort,plans=plans,features=features,posts=posts,ap=ap,predictions=predictions,af=af,groups=groups,nets=nets,oldnets=oldnets,m=m,step=step,legacy=legacy,raw=rr,unified=u)

def static_prediction(p,row,initial,current,net):
    ids=row['fact_order'];bs=row['bridge_order'];n,k=len(ids),len(bs);x=p['payload'];need(ids==initial['fact_order']==current['fact_order'] and bs==initial['bridge_order']==current['bridge_order'],'static graph drift')
    I,J=[tr.tensor([[b in z[t] for b in bs] for z in x['facts']],(n,k),torch.bool) for t in ('I','J')];sm={s['slot_id']:s for s in x['slots']};Pa=tr.tensor([[b in sm[s]['parent_slot_ids'] for b in bs] for s in bs],(k,k),torch.bool)
    o={t:tr.tensor(initial[t],shape) for t,shape in [('b',(2**k,k)),('q',(2**k,)),('r',(2**k,n)),('p_BMS',(n,3))]};o['p']=o.pop('p_BMS')
    ws=tr.tensor(row['w_slot'],(k,38));wf=tr.tensor(row['w_fact'],(n,40));xx=tr.tensor(row['x17'],(n,17));xx[:,12:15]=o['p'];ws,wf=a2.action_vectors(wf[:,17:36],ws[:,:19],xx,wf[:,36:],ws[:,36:],J)
    d=dict(o=o,I=I,J=J,Pa=Pa,ws=ws,wf=wf,x=xx,prior_C=float(initial['C']))
    return ar.predictions({'joint_full':net},d)['joint_full']

def local_probs(local,base,kind,order):
    d=local[kind];x=torch.tensor((np.asarray(base,np.float32)-np.asarray(d['mean'],np.float32))/np.asarray(d['scale'],np.float32));s={n:torch.tensor(v,dtype=torch.float32) for n,v in d['state_dict'].items()}
    with torch.no_grad():
        z=torch.nn.functional.linear(torch.relu(torch.nn.functional.linear(x,s['trunk.0.weight'],s['trunk.0.bias'])),s['head.weight'],s['head.bias'])
        if kind=='flat':p=z.softmax(-1)
        else:
            r,e=z.unbind(1);p=torch.stack([torch.sigmoid(r)*torch.sigmoid(e),torch.sigmoid(r)*torch.sigmoid(-e),torch.sigmoid(-r)],1)
    p=p[:,[order.index(c) for c in ('B','M','S')]];need(torch.allclose(p.sum(1),torch.ones(len(p)),atol=2e-6,rtol=0),'original local probability');return p

def old_prediction(old,m,graph,base,texts,p,kind):
    # resolved lexical texts were produced by exactly the same first-draw closure
    # substitution; use raw dependencies for all original 24d parent features.
    nodes=copy.deepcopy(graph['nodes']);ids=[n['id'] for n in nodes];need(len(ids)==len(base)==len(texts)>0,'original graph order')
    local,net,lex,sc=old;prior=local_probs(local,base,kind,list(m.t.C));probs=dict(zip(ids,prior.tolist()))
    for node,text in zip(nodes,texts):node['question']=text
    x=p['payload'];titles=[d['title'] for d in x['candidate']['documents']]
    if not titles:return None # historical lexical extractor has no defined max on empty catalog
    aa=dict(question=x['question'],query=x['query'],titles=titles,nodes=nodes);ff=lex.node(aa,probs,{})
    need(ff.shape==(len(ids),24),'original 24d input');t=torch.tensor(sc.transform(ff).astype(np.float32))[None];mask=torch.ones((1,len(ids)),dtype=torch.bool)
    with torch.no_grad():g,post,T,_=net(t,prior[None],mask)
    need(torch.allclose(post.sum(-1),torch.ones_like(post[...,0]),atol=2e-6,rtol=0),'old transition probability');return dict(prior_F=float(prior[:,2].mean()),F=float(post[0,:,2].mean()),delta_F=float(g[0])/len(ids),p_BMS=post[0].tolist(),C=None,C_ind=None)

def fallback_plan(d):
    out={};step=d['step'];reused={};unavailable={}
    for key,gg in d['groups'].items():
        st=d['states'][key]
        if not st['fallback_required']:continue
        sid=st['snapshot_id'];p=st['public_payload'];nodes=p['graph']['nodes']
        if not nodes:unavailable[sid]='original_graph_unavailable';continue
        packet=dict(question=p['question'],graph={'nodes':nodes},visible_evidence=p['visible_evidence']);z=dict(qid=st['qid'],dataset=st['dataset'],snapshot_id=sid,payload=packet)
        need(sid not in out or out[sid]==z,'fallback snapshot collision');out[sid]=z
    for sid,p in out.items():
        old=d['legacy'].get(sid);calls={}
        if old is not None and old['qid']==p['qid'] and old['dataset']==p['dataset'] and old['payload']==p['payload']:
            for node in p['payload']['graph']['nodes']:
                i=node['id'];c=old['calls'].get('local_'+i+'_0')
                if c is None:continue
                payload=step.payload(p,i);need(c['input']==payload,'legacy fallback input mismatch')
                val=sr.parse_call('local_'+i,c,step.LOCAL,payload,step,legacy=True);calls[i]=dict(record=c,value=val,legacy=True)
        reused[sid]=calls
    return out,reused,unavailable

def fallback_features(p,records,step):
    nodes=p['payload']['graph']['nodes'];ids=[n['id'] for n in nodes]
    if set(records)!=set(ids):return None,'pending_local_draws'
    draws={i:records[i]['value'] for i in ids}
    if any(v is None for v in draws.values()):return None,'invalid_local_draw'
    base=step.feature_rows(p['payload'],draws)
    import re
    texts=[re.sub(r'\[\[(s\d+)\]\]',lambda z:draws[z[1]]['answer'] if z[1] in node['depends_on'] and draws[z[1]]['state']=='S' else ' ',node['question']) for node in nodes]
    cost=[tcost(x['record']) for x in records.values()];return dict(graph=p['payload']['graph'],base=[base[i] for i in ids],texts=texts,logical_feature_tokens=sum(x for x in cost if x is not None),missing_usage=sum(x is None for x in cost)),None

def joint_original_inputs(d,sid):
    f=d['features'][sid];p=d['plans'][sid];mp=p['fact_to_feature_node'];base={mp[i]:x[:13] for i,x in zip(f['fact_order'],f['feature_u'])};texts={mp[i]:x for i,x in zip(f['fact_order'],f['lexical_node_texts'])};g=p['feature_graph'];ids=[n['id'] for n in g['nodes']];need(set(ids)==set(base)==set(texts),'necessary fact mapping');return g,[base[i] for i in ids],[texts[i] for i in ids]

def build_scores(d,fb,unavailable):
    result={seed:{} for seed in SEEDS}
    for seed in SEEDS:
        for key,gg in sorted(d['groups'].items()):
            st=d['states'][key];sid=st['snapshot_id'];gg=sorted(gg,key=lambda x:AGENTS.index(x['agent']));z={};reason=None
            if st['fallback_required']:
                f=fb.get(sid);reason=unavailable.get(sid)
                if f is not None:
                    for p in gg:
                        v=old_prediction(d['oldnets'][seed],d['m'],f['graph'],f['base'],f['texts'],p,'flat')
                        if v is None:reason='empty_candidate_catalog';z={};break
                        z[p['agent']]={'fallback':v}
            else:
                for p in gg:
                    k=(p['qid'],p['stage']);r=d['predictions'][seed][k];v=copy.deepcopy(r['models']);initial=d['posts'][seed][d['states'][p['qid'],'t0']['snapshot_id']];current=d['posts'][seed][sid]
                    v['joint_static']=static_prediction(p,d['af'][seed][k],initial,current,d['nets'][seed]) if p['round']==2 else v['joint_full']
                    g,base,texts=joint_original_inputs(d,sid);v['original_dual']=old_prediction(d['oldnets'][seed],d['m'],g,base,texts,p,'dual');z[p['agent']]=v
            scores={}
            for policy,(model,field) in POLICIES.items():
                if model=='random':
                    # Same random action for the same qid/stage/seed across all runs.
                    rng=random.Random(f'fixed-1205:{seed}:{key[0]}:{key[1]}');scores[policy]={a:rng.random() for a in st['legal_agents']};continue
                if st['fallback_required']:
                    scores[policy]={a:v['fallback']['delta_F'] for a,v in z.items()} if len(z)==len(gg) else None
                else:
                    scores[policy]={a:v[model][field] for a,v in z.items()} if all(v.get(model) is not None for v in z.values()) else None
            result[seed][key]=dict(scores=scores,fallback=st['fallback_required'],reason=reason,public_agents=st['legal_agents'])
    return result

def rollout(raw,groups,policy,rounds):
    q=raw['qid'];stage='t0';owner=raw;units=raw['initial_units'];trace=[];status='complete';answer=None
    if raw['status']!='attempted':status=raw['status']
    else:
        for rd in range(1,rounds+1):
            g=groups.get((q,stage));score=(g or {}).get('scores',{}).get(policy)
            if not score:status=(g or {}).get('reason') or 'missing_decision';break
            need(set(score)==set(g['public_agents']),'incomplete score group');a=select(score)
            # No counterfactual reply is accessed by policy selection.
            cand=owner['branches'] if rd==1 else owner['paths'];br=next(b for b in cand if b['agent_id']==a);qr=owner['query_common'];f=br['feedback'];st='R1_'+a if rd==1 else 'R2_'+stage[3:]+'_'+a
            need(qr['status']=='ok' and (br.get('query') or {}).get('query',qr['query'])==qr['query'] and (f is None or br.get('query') is not None),'selected query mismatch')
            trace.append(dict(before_stage=stage,after_stage=st,agent=a,scores=score,fallback=g['fallback'],query_tokens=tcost(qr),feedback_tokens=tcost(f),feedback_status=(f or {}).get('status','missing')))
            if not f or f['status'] not in sr.GOOD:status='feedback_'+(f or {}).get('status','missing');break
            units=br['evidence_after'];owner=br;stage=st;answer=br.get('answer')
        # In incomplete fixed-round paths, do not substitute the shorter answer.
    terminal_answer=answer if status=='complete' and len(trace)==rounds else None
    if status=='complete' and (terminal_answer or {}).get('status')!='ok':status='answer_'+(terminal_answer or {}).get('status','missing')
    if (terminal_answer or {}).get('status')=='ok':
        need(terminal_answer['input']['question']==raw['initial_observation']['question'] and terminal_answer['input']['visible_evidence']==[{k:u[k] for k in ('unit_id','title','text')} for u in units],'answer evidence mismatch')
    return dict(qid=q,dataset=raw['dataset'],rounds=rounds,policy=policy,status=status,trace=trace,terminal_stage=stage,terminal_units=units,answer=terminal_answer)

def score_gold(row,raw,g,au,c):
    gu,ids,docs=gr.gold_units(g,au,c);s0,d0=gr.covered(raw['initial_units'],gu,ids,docs);ss,dd=gr.covered(row['terminal_units'],gu,ids,docs);need(s0<=ss and d0<=dd,'nonmonotone evidence')
    ans=row['answer'];pred=ans['result']['answer'] if (ans or {}).get('status')=='ok' else None;refs=[g['answer']]+g.get('answer_aliases',[]);em,f1=zip(*(gr.match(pred,x) for x in refs));return dict(qid=row['qid'],R0=len(s0)/len(gu),Recall=len(ss)/len(gu),DocumentRecall=len(dd)/len(ids),EM=max(em),F1=max(f1),full_support=float(ss==set(gu)),completed=float(row['status']=='complete'),nonabstain=float(pred is not None),fallback_used=float(any(x['fallback'] for x in row['trace'])),actual_queries=len(row['trace']))

def path_cost(row,d,seed,fb):
    # Partial cost with known components. Terminal refresh, decomposition, other
    # non-path/offline audit costs not silently claimed to be fully accounted.
    vals=collections.Counter();missing=0;policy=row['policy'];seen=set()
    def add(k,v):
        nonlocal missing
        if type(v)!=int or v<0:missing+=1
        else:vals[k]+=v
    for x in row['trace']:
        k=row['qid'],x['before_stage'];sid=d['states'][k]['snapshot_id'];add('query',x['query_tokens']);add('feedback',x['feedback_tokens'])
        if policy=='Random':continue
        if x['fallback']:
            f=fb.get(sid)
            if sid not in seen and f is not None:add('state_features',f['logical_feature_tokens']);missing+=f['missing_usage'];seen.add(sid)
            continue
        f=d['features'][sid]
        # V0 uses only 13d draw portion; current export combines checks and draws.
        # Record as unallocated instead of charging a fictitious exact V0 cost.
        if sid not in seen and policy!='V0-original-frozen':add('state_features',f['logical_feature_tokens']);missing+=f['missing_usage_calls'];seen.add(sid)
        if policy not in ('V0-original-frozen','Persistence-F','Matrix17-F-adapted','A2T-NoMatch-F'):
            for p in d['groups'][k]:
                z=d['predictions'][seed][p['qid'],p['stage']];add('candidate_matching',z['match_logical_tokens']);missing+=z['match_missing_usage']
    if row['answer'] is not None:add('answer',tcost(row['answer']))
    return dict(component_tokens=dict(vals),known_partial_tokens=sum(vals.values()),missing_usage=missing,cost_complete=False)

def summarize(d,roll,fb,root,hashes):
    dm=core.read(root/'data_processed_v2/manifest.json');em=core.read(root/'environments_v2_1/manifest.json');need(core.sha(root/'data_processed_v2/manifest.json')==em['config']['stage01_manifest_sha256'] and core.sha(root/'environments_v2_1/manifest.json')==d['unified']['config']['environment_manifest_sha256'],'gold lineage')
    for rel in ('data_processed_v2/manifest.json','environments_v2_1/manifest.json'):hashes[rel]=core.sha(root/rel)
    out={};rows={}
    for ds in DS:
        e=dm['datasets'][ds]['splits']['val'];base=root/'data_processed_v2'/ds/'val';ar=f'{ds}/val/audit_offline_only.jsonl'
        def open_rows(p,h):need(core.sha(p)==h,'gold file changed');hashes[str(p.relative_to(root))]=h;return index(core.rows(p),lambda z:z['qid'])
        gold=open_rows(base/'gold_offline_only.jsonl',e['files_sha256']['gold_offline_only.jsonl']);corp=open_rows(base/'corpus_env_only.jsonl',e['files_sha256']['corpus_env_only.jsonl']);audit=open_rows(root/'environments_v2_1'/ar,em['files_sha256'][ar]);ids=sorted(q for q,r in d['cohort'].items() if r['dataset']==ds);need(set(ids)==set(gold)==set(corp)==set(audit)==set(e['qids']) and len(ids)==30,'gold fixed cohort')
        out[ds]={};rows[ds]={}
        for rd in (1,2):
            rr={s:{m:[] for m in POLICIES} for s in SEEDS}
            for seed in SEEDS:
                for m in POLICIES:
                    for q in ids:
                        z=roll[seed][m][rd][q];v=score_gold(z,d['raw'][q],gold[q],audit[q],corp[q]);cost=path_cost(z,d,seed,fb);rr[seed][m].append(dict(**v,status=z['status'],trace=z['trace'],**cost))
            common=[q for i,q in enumerate(ids) if all(rr[s][m][i]['completed'] for s in SEEDS for m in POLICIES)]
            def agg(ii):
                x={s:{m:[r for r in rr[s][m] if r['qid'] in ii] for m in POLICIES} for s in SEEDS};keys=('Recall','DocumentRecall','EM','F1','full_support','completed','nonabstain','fallback_used','actual_queries','known_partial_tokens','missing_usage')
                models={m:gr.stat([{k:gr.mean([r[k] for r in x[s][m]]) for k in keys} for s in SEEDS]) for m in POLICIES}
                ci={a+' minus '+b:{k:gr.bootstrap(x,a,b,k) for k in ('Recall','EM','F1')} for a,b in PAIRS}
                return dict(n_qids=len(ii),coverage=len(ii)/30,models=models,paired_bootstrap=ci)
            out[ds][str(rd)]=dict(fixed_30_operational=agg(ids),common_completed=agg(common),status_by_seed={s:{m:dict(collections.Counter(r['status'] for r in rr[s][m])) for m in POLICIES} for s in SEEDS},common_completed_qids=common);rows[ds][str(rd)]=rr
    return out,rows

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');ap.add_argument('--live',action='store_true');ap.add_argument('--max-new-calls',type=int,default=0);a=ap.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.self_test:self_test();return
    root=a.root.resolve();d=load(root);plans,reuse,unavailable=fallback_plan(d);hashes=d['hashes'];cfg=dict(version=VERSION,script_sha256=core.sha(Path(__file__)),helpers={Path(x.__file__).name:core.sha(Path(x.__file__)) for x in (ar,sr,gr,tr,core,ef,a2)},source_sha256=dict(hashes),fallback_plan_sha256=core.digest(plans),policies=POLICIES,seeds=list(SEEDS),eta=0,tie_order=list(AGENTS),tie_tolerance=gr.TOL);out=root/'advanced_v1/A3-C/fixed_rollout_1205_v1'/core.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True);sh=out/'fallback_draws';sh.mkdir(exist_ok=True);records=copy.deepcopy(reuse);new=0;step=d['step']
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for p in plans.values():
            sid=p['snapshot_id'];path=sh/(sid+'.json')
            if path.exists():
                z=core.read(path);need(z['plan_sha256']==core.digest(p),'fallback shard mismatch')
                for i,c in z['calls'].items():
                    need(i in {n['id'] for n in p['payload']['graph']['nodes']} and i not in records[sid],'duplicate fallback draw');val=sr.parse_call('local_'+i,c,step.LOCAL,step.payload(p,i),step);records[sid][i]=dict(record=c,value=val,legacy=False)
        def pending():return {ds:sum(len(p['payload']['graph']['nodes'])-len(records[sid]) for sid,p in plans.items() if p['dataset']==ds) for ds in DS}
        print(json.dumps(dict(status='FIXED_ROLLOUT_INPUT_PASS',pending_fallback_local_calls=pending(),original_graph_unavailable=len(unavailable),fallback_decision_snapshots={ds:sum(p['dataset']==ds for p in plans.values()) for ds in DS},api_calls=0,output=str(out)),indent=2),flush=True)
        if a.live:
            need(a.max_new_calls>0,'explicit positive call cap required');need(os.environ.get('MARL_BASE_URL','').rstrip('/')==ef.ENDPOINT and os.environ.get('MARL_MODEL')==ef.MODEL and os.environ.get('MARL_MODEL_REVISION')==ef.MODEL and os.environ.get('MARL_API_KEY'),'frozen API environment required')
            for sid,p in plans.items():
                for node in p['payload']['graph']['nodes']:
                    i=node['id']
                    if i in records[sid] or new>=a.max_new_calls:continue
                    payload=step.payload(p,i);cache=out/'cache'/sid;cache.mkdir(parents=True,exist_ok=True);client=step.SamplingClient(cache/(i+'.sqlite'),ef.ENDPOINT,ef.MODEL,ef.MODEL,os.environ['MARL_API_KEY'],max_tokens=2048,temperature=.7)
                    try:c=ef.h.call(client,ef.MODEL,step.LOCAL,payload,lambda x:step.valid(x,'local',payload))
                    finally:client.close()
                    new+=1;records[sid][i]=dict(record=c,value=c.get('parsed'),legacy=False);core.atomic(sh/(sid+'.json'),dict(plan_sha256=core.digest(p),calls={j:x['record'] for j,x in records[sid].items() if not x['legacy']}));need(c['status'] not in ('transport_error','model_mismatch'),'fallback transport/model failure saved; inspect');sr.parse_call('local_'+i,c,step.LOCAL,payload,step)
        fb={};reason=dict(unavailable)
        for sid,p in plans.items():
            f,err=fallback_features(p,records[sid],step)
            if f is not None:fb[sid]=f
            else:reason[sid]=err
        scores=build_scores(d,fb,reason);roll={seed:{m:{rd:{q:rollout(r,scores[seed],m,rd) for q,r in d['raw'].items()} for rd in (1,2)} for m in POLICIES} for seed in SEEDS}
        # Commit pre-gold selections; gold file content is not used to define choices.
        choices={str(seed):{m:{str(rd):{q:{k:z[k] for k in ('qid','status','trace','terminal_stage')} for q,z in roll[seed][m][rd].items()} for rd in (1,2)} for m in POLICIES} for seed in SEEDS};choicehash=core.digest(dict(choices=choices,fallback_records=records));dest=out/'evaluations'/choicehash[:16];dest.mkdir(parents=True,exist_ok=True);core.atomic(dest/'choices.json',choices)
        result,rows=summarize(d,roll,fb,root,hashes);need(all(core.sha(root/k)==h for k,h in hashes.items()),'source changed')
        core.atomic(dest/'per_qid.json',rows);fresh=[z['record'] for rr in records.values() for z in rr.values() if not z['legacy']];rep=dict(status='FIXED_ROLLOUT_DEVELOPMENT_PASS' if not any(pending().values()) else 'FIXED_ROLLOUT_FALLBACK_PENDING',config=cfg,scoring_source_sha256=hashes,api_calls_this_run=new,fit_calls=0,fallback=dict(planned_snapshots=len(plans),ready_snapshots=len(fb),by_dataset={ds:dict(planned_snapshots=sum(p['dataset']==ds for p in plans.values()),ready_snapshots=sum(p['dataset']==ds and sid in fb for sid,p in plans.items()),reused_local_draws=sum(len(reuse[sid]) for sid,p in plans.items() if p['dataset']==ds),unavailable_qids=sorted({st['qid'] for st in d['states'].values() if st['dataset']==ds and st['snapshot_id'] in reason}),new_logical_calls=sum(not z['legacy'] for sid,p in plans.items() if p['dataset']==ds for z in records[sid].values()),new_reported_tokens=sum(tcost(z['record']) or 0 for sid,p in plans.items() if p['dataset']==ds for z in records[sid].values() if not z['legacy'])) for ds in DS},unavailable=reason,pending_calls=pending(),new_logical_calls_total=len(fresh),new_reported_tokens_total=sum(tcost(c) or 0 for c in fresh)),datasets=result,output_sha256={n:core.sha(dest/n) for n in ('choices.json','per_qid.json')},notes=['Development validation only; fixed historical weights, new unified query replay. Not formal protocol-matched training or independent test.','V0-original-frozen uses original dual and 24d matrix on the same necessary facts for valid graphs; historical supervision differs. Matrix17-F-adapted is NOT the mentor exact original 24d retrained V1.','Fallback uses original C-Flat and original 24d matrix, which was originally trained with dual priors; no C assigned. If original graph unavailable or local features invalid/pending, retained as unavailable, not fabricated.','Fixed 30 operational outcomes use last verified evidence and zero answer score for unavailable/incomplete paths; report common completed cohort separately. No forced answering added. Random sampled reproducibly across three seeds.','Static keeps first A1 posterior q,r,p,C and uses current evidence feature vectors, current query and public matches. No extra LLM calls.','Costs are known partial components, NOT equal-budget or full online costs; missing decomposition, terminal update, V0 feature cost allocation and stop-specific answers. No budget or stopping claim.','Gold only after choices; original support text/paragraph recall scoring. No new collection of communication/answers.']);core.atomic(dest/'report.json',rep);print(json.dumps({k:v for k,v in rep.items() if k not in ('config','scoring_source_sha256')},indent=2),flush=True);print('REPORT:',dest/'report.json',flush=True)

def self_test():
    assert select({'B':.1,'C':.1,'D':.0})=='B'
    g={'q':None};row=dict(qid='q',dataset='hotpotqa',status='attempted',initial_units=[],initial_observation={'question':'Q'},query_common=dict(status='ok',query='Q',usage={'total_tokens':1}),branches=[])
    for a in AGENTS:
        row['branches'].append(dict(agent_id=a,query={'query':'Q'},feedback=dict(status='no_evidence',usage={'total_tokens':2}),evidence_after=[],answer=dict(status='ok',input=dict(question='Q',visible_evidence=[]),result={'answer':'x'},usage={'total_tokens':3}),paths=[]))
    gg={('q','t0'):dict(scores={'p':{'B':.3,'C':.1,'D':.1}},public_agents=list(AGENTS),fallback=False,reason=None)};r=rollout(row,gg,'p',1);assert r['status']=='complete' and r['trace'][0]['agent']=='B';r=rollout(row,gg,'p',2);assert r['status']=='missing_decision' and r['answer'] is None
    row['branches'][0]['feedback']['status']='invalid_reply';assert rollout(row,gg,'p',1)['status']=='feedback_invalid_reply'
    # Original class order S,M,B -> B,M,S, exact flat and dual.
    local={k:dict(mean=[0.]*13,scale=[1.]*13,state_dict={'trunk.0.weight':[[0.]*13],'trunk.0.bias':[0.],'head.weight':[[0.]]*(3 if k=='flat' else 2),'head.bias':[2.,1.,0.] if k=='flat' else [0.,0.]}) for k in ('flat','dual')};p=local_probs(local,[[0.]*13],'flat',['S','M','B']);assert p[0,2]>p[0,1]>p[0,0];assert torch.allclose(local_probs(local,[[0.]*13],'dual',['S','M','B']),torch.tensor([[.5,.25,.25]]))
    # Static posterior reuses exact initial q/r, current feature vectors only.
    for k in (0,1,6):
        n=1;bs=[f'e{i}' for i in range(k)];b=core.configurations(k,torch.zeros(1));q=torch.ones(2**k)/(2**k);r=torch.where(b.bool().all(1,keepdim=True),torch.tensor(.3),torch.tensor(0.));prior=torch.stack((torch.zeros(1),1-(q[:,None]*r).sum(0),(q[:,None]*r).sum(0)),-1);c=float((q[:,None]*r).sum());o=dict(fact_order=['f'],bridge_order=bs,b=b.tolist(),q=q.tolist(),r=r.tolist(),p_BMS=prior.tolist(),C=c)
        # I empty, J all slots, therefore no B, and S gated by all slots.
        p=dict(payload=dict(facts=[dict(I=[],J=bs)],slots=[dict(slot_id=e,parent_slot_ids=[]) for e in bs]));xx=torch.zeros(n,17);xx[:,12:15]=prior;J=torch.ones(n,k,dtype=torch.bool);ws,wf=a2.action_vectors(torch.zeros(n,19),torch.zeros(k,19),xx,torch.zeros(n,4),torch.zeros(k,2),J);row=dict(fact_order=['f'],bridge_order=bs,x17=xx.tolist(),w_slot=ws.tolist(),w_fact=wf.tolist());z=static_prediction(p,row,o,o,tr.make('joint_full'));assert math.isfinite(z['delta_V_joint']) and abs(z['prior_F']-c)<2e-6
    print('FIXED_ROLLOUT_SELF_TEST_PASS')
if __name__=='__main__':main()
