#!/usr/bin/env python3
"""A3-C unified-query action feature refresh and frozen A2 inference (dev val only).
Read-only preflight by default; bounded --live. No labels, future edges, fitting
of neural weights, or test data. Original train-only lexical vocabulary replay.
"""
import argparse, collections, fcntl, json, os
from pathlib import Path
import numpy as np
import torch
import a2t_batch_train_1205 as tr
import a3c_state_refresh_1205 as sr
v4,v3,v2,core,ef,a2=tr.v4,tr.v3,tr.v2,tr.core,tr.ef,tr.a2
h=v3.h;need=core.need;DS=tr.DS;SEEDS=tr.SEEDS
VERSION='advanced-a3c-action-refresh-1205-v1'
SOURCE='advanced_v1/A3-C/state_refresh_1205_v1/be412e0c378f6caa/report.json'
FIT='advanced_v1/A2-T/batch_fit_1205_v1/6db02608796ba508/report.json'


def index(rows,key):
    d={key(r):r for r in rows};need(len(d)==len(rows),'duplicate identity');return d


def validate_public(p,f):
    x=p['payload'];need(set(x)=={'question','facts','slots','bridge_slot_ids','visible_evidence','query','candidate','remaining_budget','previous_communication'},'nonpublic payload')
    need(set(x['candidate'])=={'agent_id','documents'} and x['candidate']['agent_id']==p['agent'] and all(set(d)=={'doc_id','title'} for d in x['candidate']['documents']),'private candidate')
    need(all(set(u)=={'unit_id','title','text'} for u in x['visible_evidence']) and all(set(z)=={'agent_id','query','status'} for z in x['previous_communication']),'nonpublic evidence/history')
    need(p['split']=='val' and f['status']=='feature_ready' and all(p[k]==f[k] for k in ('qid','dataset','split')) and p['before_snapshot_id']==f['snapshot_id'],'current state mismatch')
    need(f['fact_order']==[z['fact_id'] for z in x['facts']] and f['bridge_order']==x['bridge_slot_ids'],'graph order mismatch')
    need(x['remaining_budget']==3-p['round'] and len(x['previous_communication'])==p['round']-1 and p['agent'] not in [z['agent_id'] for z in x['previous_communication']],'action legality')


def model_input(p,f,post,bg,checks):
    validate_public(p,f);v2.posterior_identity(post,f,post['seed']);row=v2.vectors(p,f,post,bg,checks)
    x=p['payload'];ids=f['fact_order'];bs=f['bridge_order'];n,k=len(ids),len(bs);need(0<=k<=6 and n>0,'graph size')
    I,J=[tr.tensor([[b in z[t] for b in bs] for z in x['facts']],(n,k),torch.bool) for t in ('I','J')]
    sm={s['slot_id']:s for s in x['slots']};Pa=tr.tensor([[b in sm[s]['parent_slot_ids'] for b in bs] for s in bs],(k,k),torch.bool)
    o={t:tr.tensor(post[t],shape) for t,shape in [('b',(2**k,k)),('q',(2**k,)),('r',(2**k,n)),('p_BMS',(n,3))]};o['p']=o.pop('p_BMS')
    ws=tr.tensor(row['w_slot'],(k,38));wf=tr.tensor(row['w_fact'],(n,40));x17=tr.tensor(row['x17'],(n,17));need(torch.equal(x17[:,12:15],o['p']),'prior mismatch')
    aug=torch.cat((wf,(J.float()@ws)/J.sum(1,keepdim=True).clamp_min(1),J.sum(1,keepdim=True).float()),1)
    d=dict(o=o,I=I,J=J,Pa=Pa,ws=ws,wf=wf,x=x17,aug=aug,prior_C=float(post['C']))
    return row,d


def predictions(nets,d):
    res={};prior=d['o']['p'];F=float(prior[:,2].mean());C=d['prior_C'];Ci=float(prior[:,2].prod())
    with torch.no_grad():
        for m,net in nets.items():
            z=tr.predict(net,d,m,full=True)
            if m.startswith('joint'):
                a2.check(z);need(torch.allclose(z['prior'],prior,atol=2e-6,rtol=0),'prior marginal replay')
            need(bool(torch.isfinite(z['p']).all() and (z['p']>=0).all()) and torch.allclose(z['p'].sum(1),torch.ones(len(prior)),atol=3e-6,rtol=0),'invalid post')
            need(torch.allclose(z['joint'].sum(2),prior,atol=3e-6,rtol=0) and torch.allclose(z['joint'].sum(1),z['p'],atol=3e-6,rtol=0),'event margins')
            r={k:float(z[k]) for k in ('F','C','C_ind')};r.update(p_BMS=z['p'].tolist(),joint=z['joint'].tolist(),prior_F=F,prior_C=C,prior_C_ind=Ci,delta_F=r['F']-F)
            if m.startswith('joint'):
                r.update(delta_V_joint=.5*(r['F']-F+r['C']-C),delta_V_ind=.5*(r['F']-F+r['C_ind']-Ci))
            res[m]=r
    return res


def load(root):
    rp=root/SOURCE;r=core.read(rp);c=r['config'];need(r['status']=='STATE_REFRESH_COMPLETE' and r['complete'] and rp.parent.name==h.digest(c)[:16],'state refresh incomplete');need(c['script_sha256']==core.sha(Path(sr.__file__)),'state script changed')
    hashes={SOURCE:core.sha(rp)}
    def readout(name):
        p=rp.parent/name;need(core.sha(p)==r['output_sha256'][name],'state output changed '+name);hashes[str(p.relative_to(root))]=core.sha(p);return core.rows(p)
    actions=readout('public_actions.jsonl');states=index(readout('public_states.jsonl'),lambda s:(s['qid'],s['stage']));cohort=readout('cohort.jsonl');features=index(readout('online_features.jsonl'),lambda f:f['snapshot_id']);plans0=index(readout('feature_plans.jsonl'),lambda p:p['snapshot_id'])
    need(len(cohort)==60 and len(features)==119 and set(features)==set(plans0),'state coverage')
    posts={s:index(readout(f'posterior_seed_{s}.jsonl'),lambda p:p['snapshot_id']) for s in SEEDS};need(all(set(p)==set(features) for p in posts.values()),'posterior coverage')
    plans=[];excluded=[]
    for p in actions:
        s=states[(p['qid'],p['before_stage'])];need(s['snapshot_id']==p['before_snapshot_id'] and p['agent'] in s['legal_agents'] and s['fallback_required']==p['fallback_required'],'state/action identity')
        sid=p['before_snapshot_id']
        if p['fallback_required'] or sid not in features or features[sid]['status']!='feature_ready':
            excluded.append(dict(**{k:p[k] for k in tr.IDENTITY},reason='schema_fallback' if p['fallback_required'] else 'feature_unavailable'));continue
        f=features[sid];validate_public(p,f)
        need({k:p['payload'][k] for k in ('question','facts','slots','bridge_slot_ids','visible_evidence')}==plans0[sid]['public_payload'],'public snapshot mismatch')
        for seed in SEEDS:need(posts[seed][sid]['seed']==seed,'posterior seed');v2.posterior_identity(posts[seed][sid],f,seed)
        plans.append(p)
    need(len(actions)==529 and len(plans)==412 and len(excluded)==117,'unexpected unified coverage');ix=index(plans,v2.key)
    groups=collections.defaultdict(list)
    for p in actions:groups[(p['qid'],p['before_stage'])].append(p)
    for gg in groups.values():need(len({p['payload']['query'] for p in gg})==1 and {p['agent'] for p in gg}==set(states[(gg[0]['qid'],gg[0]['before_stage'])]['legal_agents']),'noncommon query or missing candidate')
    # Reconstruct lexical transformer exclusively from original TRAIN public action texts.
    fr=root/FIT;fit=core.read(fr);fc=fit['config'];need(fit['summary']['status']=='A2T_DEVELOPMENT_TRAIN_PASS' and fr.parent.name==core.digest(fc)[:16],'fit mismatch');need(fc['script_sha256']==core.sha(Path(tr.__file__)),'training script changed')
    for m in (tr.a1,a2,core,ef,v2,v3,v4):need(fc['helper_sha256'][Path(m.__file__).name]==core.sha(Path(m.__file__)),'training helper changed')
    oldrp=root/tr.REPORT;oldrep=core.read(oldrp);oc=oldrep['config'];need(oldrep['complete'] and oldrep['confirmation_gate_pass'] and fc['source_sha256'][tr.REPORT]==core.sha(oldrp),'old match source mismatch')
    need(oc['script_sha256']==core.sha(Path(v4.__file__)) and oc['v3_sha256']==core.sha(Path(v3.__file__)),'old matching protocol changed')
    op=root/v2.PREFLIGHT;orep=core.read(op);pp=op.parent/'public_action_plans.jsonl';need(core.sha(pp)==orep['output_sha256'][pp.name] and core.sha(pp)==oc['source_sha256'][str(pp.relative_to(root))],'old public plans mismatch')
    oldplans=core.rows(pp);oldix=index(oldplans,v2.key);train=[p for p in oldplans if p['split']=='train'];need(len(train)==1465 and sorted({p['qid'] for p in train})==oc['lexical_fit_qids'] and not {p['qid'] for p in train}&{p['qid'] for p in plans},'lexical train split mismatch')
    lex=v2.Lexical([p['payload'] for p in train]);need(lex.provenance()==oc['lexical'],'train lexical fingerprint mismatch')
    bg={v2.key(p):lex.compute(p['payload'],features[p['before_snapshot_id']]['lexical_node_texts']) for p in plans}
    # Verify old matching shards against the frozen training fingerprint before reuse.
    oldsh={p.stem:core.sha(p) for p in (oldrp.parent/'actions').glob('*.json')};need(set(oldsh)==set(oldix) and core.digest(oldsh)==fc['action_shards_sha256'],'old match shard fingerprint mismatch')
    reuse={};reusehash={}
    for i,p in ix.items():
        if i not in oldix or oldix[i]['payload']!=p['payload']:continue
        path=oldrp.parent/'actions'/(i+'.json');z=core.read(path);need(core.sha(path)==oldsh[i],'old shard changed');v3.verify_record(z,oldix[i]);need(v3.terminal(z),'old incomplete match')
        z=dict(z,plan_sha256=core.digest(p));v3.verify_record(z,p);reuse[i]=z;reusehash[i]=oldsh[i]
    nets={};hashes.update({FIT:core.sha(fr),tr.REPORT:core.sha(oldrp),v2.PREFLIGHT:core.sha(op),str(pp.relative_to(root)):core.sha(pp)})
    for seed in SEEDS:
        nets[seed]={}
        for m in tr.MODELS:
            net=tr.make(m)
            if net is not None:
                rel=f'{m}/seed_{seed}/model.pt';path=fr.parent/rel;need(core.sha(path)==fit['output_sha256'][rel],'weight hash '+rel);hashes[str(path.relative_to(root))]=core.sha(path);net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));net.eval()
            nets[seed][m]=net
    cfg=dict(version=VERSION,source_sha256=hashes,script_sha256=core.sha(Path(__file__)),helper_sha256={Path(m.__file__).name:core.sha(Path(m.__file__)) for m in (sr,tr,v4,v3,v2,core,a2,ef,h)},lexical=lex.provenance(),lexical_values_sha256=core.digest(bg),plans_sha256=core.digest(plans),excluded_sha256=core.digest(excluded),reuse_sha256=reusehash,old_shards_sha256=core.digest(oldsh),seeds=list(SEEDS),models=list(tr.MODELS),model=v2.MODEL,revision=v2.MODEL,endpoint=v2.ENDPOINT,prompt=v3.BASE_PROMPT,rules=v3.RULES,retry=v3.RETRY,temperature=0,max_tokens=4096,torch=str(torch.__version__),numpy=np.__version__,sklearn=v2.sklearn.__version__)
    return cfg,plans,excluded,features,posts,bg,nets,reuse


def self_test():
    torch.manual_seed(42)
    for k in (0,1,6):
        n=k+1;bs=[f'e{i}' for i in range(k)];ids=[f'f{i}' for i in range(n)];facts=[dict(fact_id=i,I=[],J=[bs[j]] if j<k else bs) for j,i in enumerate(ids)];slots=[dict(slot_id=b,parent_slot_ids=bs[j-1:j] if j else []) for j,b in enumerate(bs)]
        p=dict(qid='q',dataset='hotpotqa',split='val',stage='R1_B',before_stage='t0',before_snapshot_id='s',round=1,agent='B',payload=dict(question='q',facts=facts,slots=slots,bridge_slot_ids=bs,visible_evidence=[],query='q',candidate=dict(agent_id='B',documents=[]),remaining_budget=2,previous_communication=[]))
        f=dict(qid='q',dataset='hotpotqa',split='val',snapshot_id='s',structure={},fact_order=ids,bridge_order=bs,feature_u=torch.zeros(n,19).tolist(),feature_v=torch.zeros(k,19).tolist(),status='feature_ready')
        I=torch.zeros(n,k,dtype=torch.bool);J=torch.tensor([[b in z['J'] for b in bs] for z in facts],dtype=torch.bool).reshape(n,k);Pa=torch.tensor([[b in z['parent_slot_ids'] for b in bs] for z in slots],dtype=torch.bool).reshape(k,k)
        o=core.infer(torch.rand(k,2),torch.rand(n),I,J,Pa);post=dict(f,seed=42,**{t:o[t].tolist() for t in ('b','q','r','C')},p_BMS=o['p'].tolist());checks=v3.parse({'facts':[dict(id=i,entity_match=None,relation_match=0,doc_ids=[]) for i in ids],'slots':[dict(id=b,possible_slot_value=None,doc_ids=[]) for b in bs]},p['payload']);need(not checks['errors'],'synthetic parse')
        row,d=model_input(p,f,post,([0.]*12,[[0.,0.]]*n),checks);nets={m:tr.make(m) for m in tr.MODELS};z=predictions(nets,d);need(len(z)==7 and z['joint_full']['C']<=min(x[2] for x in z['joint_full']['p_BMS'])+3e-6,'synthetic predictions');need(len(row['w_fact'][0])==40 and len(row['x17'][0])==17 and len(row['w_slot'])==k,'synthetic dimensions')
        # No post-action input enters matching/feature/model interfaces.
        pp=dict(p,offline_feedback={'secret':'not used'});_,dd=model_input(pp,f,post,([0.]*12,[[0.,0.]]*n),checks);need(predictions(nets,dd)==z,'future metadata changed prediction')
    print('ACTION_REFRESH_SELF_TEST_PASS')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--self-test',action='store_true');ap.add_argument('--live',action='store_true');ap.add_argument('--max-new-calls',type=int,default=0);a=ap.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.self_test:self_test();return
    root=a.root.resolve();cfg,plans,excluded,features,posts,bg,nets,reuse=load(root);ix=index(plans,v2.key);out=root/'advanced_v1/A3-C/action_refresh_1205_v1'/core.digest(cfg)[:16];records=dict(reuse);new=0
    def restore():
        for path in (out/'actions').glob('*.json'):
            i=path.stem;need(i in ix,'unexpected action shard');z=core.read(path);v3.verify_record(z,ix[i]);need(i not in reuse or z==reuse[i],'reused record changed');records[i]=z
    def summary():
        ss={}
        for ds in DS:
            pp=[p for p in plans if p['dataset']==ds];ids=[v2.key(p) for p in pp];audit=v4.audit_records(pp,records,ids);raw=audit['raw'];fresh=[r for i,r in records.items() if i in ids and i not in reuse];calls=[c for r in fresh for c in r['attempts']];pending=sum(i not in records or not v3.terminal(records[i]) for i in ids);ss[ds]=dict(public_actions=len(pp)+sum(e['dataset']==ds for e in excluded),eligible_actions=len(pp),excluded_actions=sum(e['dataset']==ds for e in excluded),exact_match_reuse=sum(i in reuse for i in ids),completed_actions=raw['completed_actions'],pending_actions=pending,maximum_pending_logical_calls=sum(2-len(records[i]['attempts']) if i in records else 2 for i in ids if i not in records or not v3.terminal(records[i])),new_logical_calls=len(calls),new_reported_tokens=sum((c.get('usage') or {}).get('total_tokens') or 0 for c in calls),raw_matching=raw,effective_error_actions=audit['final_effective_error_actions'],metadata_only_error_actions=audit['final_metadata_only_error_actions'])
        return ss
    restore();print(json.dumps(dict(status='ACTION_REFRESH_PREFLIGHT_PASS',summary=summary(),output=str(out),api_calls=0),indent=2),flush=True)
    if not a.live:return
    need(a.max_new_calls>0,'explicit positive logical call cap required');need(os.environ.get('MARL_BASE_URL','').rstrip('/')==v2.ENDPOINT and os.environ.get('MARL_MODEL')==v2.MODEL and os.environ.get('MARL_MODEL_REVISION')==v2.MODEL and os.environ.get('MARL_API_KEY'),'frozen API environment required')
    out.mkdir(parents=True,exist_ok=True);sh=out/'actions';sh.mkdir(exist_ok=True);step=ef.load_step09(root)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);restore();cp=out/'config.json';core.atomic(cp,cfg) if not cp.exists() else need(core.read(cp)==cfg,'config mismatch')
        try:
            for p in plans:
                i=v2.key(p)
                while i not in records or not v3.terminal(records[i]):
                    if new>=a.max_new_calls:break
                    aa=records.get(i,{}).get('attempts',[]);j=len(aa)+1;need(j<=2,'retry limit');client=step.SamplingClient(out/'matching.sqlite',v2.ENDPOINT,v2.MODEL,v2.MODEL,os.environ['MARL_API_KEY'],max_tokens=4096,temperature=0)
                    try:c=h.call(client,v2.MODEL,v3.prompt(p['payload'],j),p['payload'],lambda x:v3.parse(x,p['payload']))
                    finally:client.close()
                    z=dict(plan_sha256=core.digest(p),action_id=i,attempts=[*aa,c],call=c,checks=v3.checks(c,p['payload']));core.atomic(sh/(i+'.json'),z);records[i]=z;new+=1;print(p['dataset'],p['qid'],p['stage'],j,c['status'],len(z['checks']['errors']),flush=True);need(c['status'] not in ('transport_error','model_mismatch'),'transport/model failure saved; inspect')
                if new>=a.max_new_calls:break
        finally:
            v2.validate_hashes(root,cfg['source_sha256']);complete=all(i in records and v3.terminal(records[i]) for i in ix);outputs={}
            if complete:
                exports={'excluded_actions':excluded,'public_action_plans':plans}
                for seed in SEEDS:
                    rr=[];ff=[]
                    for p in plans:
                        i=v2.key(p);sid=p['before_snapshot_id'];rec=records[i];row,d=model_input(p,features[sid],posts[seed][sid],bg[i],rec['checks']);ident=dict(**{k:p[k] for k in tr.IDENTITY},before_stage=p['before_stage'],action_id=i,seed=seed);tokens=sum((c.get('usage') or {}).get('total_tokens') or 0 for c in rec['attempts']);missing=sum(type((c.get('usage') or {}).get('total_tokens'))!=int for c in rec['attempts']);ff.append(dict(**ident,**row,match_logical_tokens=tokens,match_missing_usage=missing,reused=i in reuse,public_match_status=rec['call']['status']));rr.append(dict(**ident,models=predictions(nets[seed],d),match_logical_tokens=tokens,match_missing_usage=missing))
                    exports[f'action_features_seed_{seed}']=ff;exports[f'action_predictions_seed_{seed}']=rr
                for name,rows in exports.items():path=out/(name+'.jsonl');ef.atomic_lines(path,rows);outputs[path.name]=core.sha(path)
            rep=dict(status='ACTION_REFRESH_COMPLETE' if complete else 'ACTION_REFRESH_PARTIAL',complete=complete,config=cfg,summary=summary(),new_calls_this_run=new,output_sha256=outputs,notes=['Validation only; frozen historical weights, original train-only TFIDF reconstruction, unchanged v3/v4 protocol and masks.','Reuse only identical public action payload and original verified prompt, with original cost retained.','Scores for all candidates from current A1 posterior only; no future edges or targets loaded.','117 schema fallback actions retained separately; actual fallback, static update ablation, policy rollout, cost budgeting and formal protocol-matched training remain.']);core.atomic(out/'report.json',rep);print(json.dumps({k:v for k,v in rep.items() if k!='config'},indent=2),flush=True);print('REPORT:',out/'report.json',flush=True)
if __name__=='__main__':main()
