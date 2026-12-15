#!/usr/bin/env python3
"""A0-D.1: prepare immutable train/val annotation inputs from frozen sources.
Python 3.10+, standard library only. No API, no training, no gold/private reads.
Default is dry run; --write creates a new output directory, never overwrites.
"""
import argparse, collections, hashlib, json, pathlib, tempfile, shutil
from collections import Counter
P=pathlib.Path
ORIGINAL=P('/mnt/sda1/data/home/shizaiqi/MARL/marl/zuixin')
MODEL='train_models_full/8c321e9f828c1c8c'
VB='validation_supervision_batch/b5ba970ccabb2046'
TB='train_supervision_batch/2d22c2ed294742da'
COHORTS=[('train','pilot20','pilot_step07_raw/ec063284ead084f9/report.json','pilot_step08_states/7162aee139bbafc2'),('train','remaining180','train_supervision_ready/48cb3e1124b37ee3/report.json',TB+'/state'),('val','val60',VB+'/derived_raw/report.json',VB+'/state')]
AGENTS=('B','C','D')
VERSION='advanced-a0d-input-v1'

def require(ok,msg):
    if not ok: raise ValueError(msg)
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(x): return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def unique(rows,key):
    out={}
    for x in rows:
        k=key(x);require(k not in out,'duplicate key '+str(k));out[k]=x
    return out

def visible(units):
    require(isinstance(units,list),'missing evidence units')
    unique(units,lambda u:u['unit_id'])
    for u in units:
        require(set(u)=={'unit_id','doc_id','title','text'},'unexpected evidence fields')
        require(u['unit_id']=='u'+digest({k:u[k] for k in ('doc_id','title','text')})[:24],'unit hash mismatch')
    return [{k:u[k] for k in ('unit_id','title','text')} for u in units]

def graph_nodes(nodes):
    if nodes is None:return None
    require(isinstance(nodes,list) and nodes,'empty graph')
    ids=set()
    for n in nodes:
        require(set(n)=={'id','question','depends_on'} and n['id'] not in ids,'invalid old node structure')
        require(set(n['depends_on'])<=ids,'non-topological graph or missing parent')
        ids.add(n['id'])
    return nodes

def units_from_observation(obs):
    catalog={d['doc_id']:d['title'] for c in obs['candidates'] for d in c['documents']}
    units=[{k:d[k] for k in ('doc_id','title','text')} for d in obs['initial_evidence']]
    for h in obs['history']:
        require(h['status'] in ('ok','no_evidence'),'failed history cannot become evidence')
        units.extend(dict(doc_id=x['doc_id'],title=catalog[x['doc_id']],text=x['quote']) for x in h['evidence'])
    byid={}
    for u in units:
        k='u'+digest(u)[:24];require(k not in byid or byid[k]==u,'unit collision');byid[k]=u
    return [dict(unit_id=k,**byid[k]) for k in sorted(byid)]

def build(split,cohort,raw,state,target):
    rows=unique(raw['records'],lambda x:x['qid']); jobs=unique(state['jobs'],lambda x:x['snapshot_id'])
    edges=unique(state['edges'],lambda x:(x['qid'],x['stage']));ts=unique(target['records'],lambda x:(x['qid'],x['stage']))
    require(target['config']==state['config'] and edges.keys()==ts.keys(),'state/target config or edge mismatch')
    excluded=unique(state['excluded'],lambda x:x['qid']); bystage={}; snapout=[]; audit=[]; questions=[]; actionout=[]; feedbackout=[]
    for sid,j in jobs.items():
        q=j['qid'];r=rows[q];p=j['payload'];nodes=graph_nodes(r['nodes'])
        require(r['split']==split and j['dataset']==r['dataset'] and j['graph_id']==r['graph_id'],'snapshot identity mismatch '+q)
        require(set(p)=={'question','graph','visible_evidence','masked_node_ids'} and p['graph']=={'nodes':nodes} and p['question']==r['initial_observation']['question'],'snapshot payload mismatch '+q)
        require(sid==digest(dict(qid=q,graph_id=j['graph_id'],evidence_version_id=j['evidence_version_id'])),'snapshot hash mismatch '+q)
        for stage in j['stages']:
            require((q,stage) not in bystage,'duplicate stage mapping');bystage[q,stage]=sid
        snapout.append(dict(split=split,qid=q,dataset=r['dataset'],snapshot_id=sid,graph_id=j['graph_id'],evidence_version_id=j['evidence_version_id'],payload={k:p[k] for k in ('question','graph','visible_evidence')}))
        audit.append(dict(split=split,qid=q,snapshot_id=sid,stages=j['stages'],old_graph_coverage=j['graph_coverage'],old_graph_eligible=j['graph_eligible'],old_audit_reviewed=j['audit_reviewed'],old_masked_node_ids=p['masked_node_ids']))
    covered={q for q,s in bystage};require(covered|set(excluded)==set(rows) and not covered&set(excluded),'fixed cohort accounting mismatch')
    for q,r in rows.items():
        require(r['split']==split,'split mismatch '+q);obs=r['initial_observation'];nodes=graph_nodes(r['nodes'])
        require(set(obs)=={'qid','question','initial_evidence','candidates','remaining_budget','legal_agents','history'} and obs['qid']==q and obs['remaining_budget']==2 and not obs['history'] and obs['legal_agents']==list(AGENTS),'initial observation mismatch '+q)
        require([c['agent_id'] for c in obs['candidates']]==list(AGENTS) and all(set(c)=={'agent_id','documents'} and all(set(d)=={'doc_id','title'} for d in c['documents']) for c in obs['candidates']),'private candidate field '+q)
        require(units_from_observation(obs)==r['initial_units'] and digest(r['initial_units'])==r['initial_evidence_version_id'],'initial evidence mismatch '+q)
        # Schema construction input is initial-only; old audit masks/labels are never included.
        questions.append(dict(split=split,cohort=cohort,dataset=r['dataset'],qid=q,graph_id=r['graph_id'],initial_snapshot_id=bystage.get((q,'t0')),payload=dict(question=obs['question'],graph={'nodes':nodes},visible_evidence=visible(r['initial_units']))))
        if q not in covered:
            audit.append(dict(split=split,qid=q,snapshot_id=None,old_source_status=r['status'],old_exclusion=excluded[q],new_schema_status='pending_fallback' if nodes is None else 'pending_no_complete_trajectory'))
            continue
        require(r['status']=='attempted','covered row not attempted '+q)
        stages={'t0':(r['initial_units'],None,None,None)}
        require([b['agent_id'] for b in r['branches']]==list(AGENTS),'R1 branch order')
        for b in r['branches']:
            a=b['agent_id'];st='R1_'+a;stages[st]=(b['evidence_after'],b,'t0',obs)
            require([x['agent_id'] for x in b['paths']]==[x for x in AGENTS if x!=a],'R2 branch order')
            for x in b['paths']:stages['R2_'+a+'_'+x['agent_id']]=(x['evidence_after'],x,st,b['feedback']['observation_after'])
        require({s for qq,s in bystage if qq==q}==set(stages),'stage coverage mismatch '+q)
        for stage,(us,b,prev,before) in stages.items():
            sid=bystage[q,stage];j=jobs[sid]
            require(visible(us)==j['payload']['visible_evidence'] and digest(us)==j['evidence_version_id'],'stage evidence mismatch '+q+' '+stage)
            if b is None:continue
            e=edges[q,stage];t=ts[q,stage];f=b['feedback'];qr=b['query'];a=b['agent_id'];bs=bystage[q,prev]
            require(all(t[k]==v for k,v in e.items()) and e['before']==prev and e['after']==stage and e['agent']==a and e['dataset']==r['dataset'] and e['round']==(1 if prev=='t0' else 2),'edge mismatch '+q+' '+stage)
            require(t['before_snapshot_id']==bs and t['after_snapshot_id']==sid and t['same_evidence']==(bs==sid),'target snapshot linkage mismatch')
            require(qr['status']=='ok' and f['status'] in ('ok','no_evidence') and e['feedback_status']==f['status'] and f['observation_before']==before and f['parent_state_id']==digest(before) and f['agent_id']==a and f['query']==qr['query'],'feedback provenance mismatch '+q+' '+stage)
            require(a in before['legal_agents'] and before['remaining_budget']>0,'illegal action')
            cand=next(c for c in before['candidates'] if c['agent_id']==a);quotes=f['verified_evidence'];allowed={d['doc_id'] for d in cand['documents']}
            require(all(set(x)=={'doc_id','quote'} and x['doc_id'] in allowed and isinstance(x['quote'],str) and x['quote'].strip() for x in quotes) and bool(quotes)==(f['status']=='ok') and json.loads(f['raw_reply'])=={'evidence':quotes},'feedback ownership or raw quote mismatch')
            after=dict(before,remaining_budget=before['remaining_budget']-1,legal_agents=[x for x in before['legal_agents'] if x!=a] if before['remaining_budget']>1 else [],history=before['history']+[dict(agent_id=a,query=qr['query'],status=f['status'],evidence=quotes)])
            require(f['observation_after']==after and units_from_observation(after)==us and b['evidence_version_id']==digest(us),'actual feedback/evidence mismatch')
            key=dict(split=split,qid=q,dataset=r['dataset'],stage=stage)
            actionout.append(dict(**key,before_stage=prev,before_snapshot_id=bs,round=e['round'],agent=a,query=qr['query'],candidate=cand,remaining_budget=before['remaining_budget'],legal_agents=before['legal_agents'],previous_communication=[{k:h[k] for k in ('agent_id','query','status')} for h in before['history']]))
            feedbackout.append(dict(**key,after_snapshot_id=sid,before_snapshot_id=bs,feedback_status=f['status'],verified_evidence=quotes,response_id=f.get('response_id'),request_sha256=f.get('request_sha256'),usage=f.get('usage'),same_evidence=bs==sid))
    require(len(actionout)==len(edges)==9*len(covered) and len(bystage)==10*len(covered),'coverage count mismatch')
    return dict(questions=questions,snapshots=snapout,actions=actionout,offline_feedback=feedbackout,offline_audit=audit)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=P,default=ORIGINAL);ap.add_argument('--output',type=P);ap.add_argument('--write',action='store_true');a=ap.parse_args();root=a.root.resolve();out=(a.output or root/'advanced_v1/A0-D/inputs_v1').resolve()
    require(out.is_relative_to(root/'advanced_v1/A0-D'),'output must be under advanced_v1/A0-D')
    require(not out.exists(),'output already exists: '+str(out)) if a.write else None
    tracked={}
    def load(rel,expected=None):
        p=root/rel;h=sha(p);require(expected is None or h==expected,'source SHA256 mismatch '+rel);tracked[rel]=h;return read(p)
    ar=load('advanced_v1/A0-R/audit.json');require(ar['status']=='PASS' and not ar['issues'],'A0-R audit not passed')
    cfg=load(MODEL+'/config.json');frozen=load(MODEL+'/results.json');require(frozen['config']==cfg,'frozen model config mismatch')
    hashes={str(P(k).relative_to(ORIGINAL)):v for k,v in cfg['source_sha256'].items()}
    bc=load(VB+'/config.json');require(bc['split']=='val' and bc['train_results_sha256']==tracked[MODEL+'/results.json'],'validation source mismatch')
    replay=load('advanced_v1/A0-R/validation_replay.json');require(replay['config']['batch_sha256']==tracked[VB+'/config.json'],'validation replay batch mismatch')
    dm=load('data_processed_v2/manifest.json');fixed={}
    for ds in ('hotpotqa','musique'):
        for sp in ('train','val','test'):
            ids=dm['datasets'][ds]['splits'][sp]['qids'];require(len(ids)==len(set(ids))==(30 if sp=='val' else 100),'fixed manifest count mismatch');fixed[ds,sp]=set(ids)
    allids=[q for ids in fixed.values() for q in ids];require(len(allids)==len(set(allids))==460,'manifest split overlap')
    outputs={};summary={}
    for sp,cohort,rp,sd in COHORTS:
        raw=load(rp,hashes[rp] if sp=='train' else bc['derived_raw_sha256']);state=load(sd+'/report.json',hashes[sd+'/report.json'] if sp=='train' else None);tg=load(sd+'/transition_targets.json',hashes[sd+'/transition_targets.json'] if sp=='train' else None)
        require(state['config']['raw_source_sha256']==tracked[rp],'state raw hash mismatch '+cohort)
        if sp=='val':require(state['config']==dict(bc['state'],batch_wrapper_sha256=bc['wrapper_sha256']),'val state protocol mismatch')
        z=build(sp,cohort,raw,state,tg)
        for k,v in z.items():outputs.setdefault((sp,k),[]).extend(v)
        summary[cohort]={'questions':len(z['questions']),'communication_qids':len({x['qid'] for x in z['snapshots']}),'snapshots':len(z['snapshots']),'actions':len(z['actions'])}
    for sp in ('train','val'):
        qq=outputs[sp,'questions'];unique(qq,lambda x:x['qid']);unique(outputs[sp,'snapshots'],lambda x:x['snapshot_id']);unique(outputs[sp,'actions'],lambda x:(x['qid'],x['stage']))
        for ds in ('hotpotqa','musique'):require({x['qid'] for x in qq if x['dataset']==ds}==fixed[ds,sp],'fixed qid mismatch '+ds+'/'+sp)
    require(list(summary.values())==[dict(questions=20,communication_qids=20,snapshots=57,actions=180),dict(questions=180,communication_qids=167,snapshots=448,actions=1503),dict(questions=60,communication_qids=56,snapshots=142,actions=504)],'unexpected frozen counts')
    report=dict(version=VERSION,status='PASS',mode='write' if a.write else 'dry_run',cohorts=summary,source_sha256=tracked,script_sha256=sha(P(__file__)),notes=['Only train/val inputs exported. Test qids checked via manifest only.','Old masks and feedback kept in offline files; no old labels exported as new truth.','No new labels, no API, no training. Existing UQ caches unchanged.'])
    if a.write:
        out.parent.mkdir(parents=True,exist_ok=True);tmp=P(tempfile.mkdtemp(prefix='.a0d_',dir=out.parent))
        try:
            for (sp,k),records in outputs.items():
                p=tmp/sp/(k+'.jsonl');p.parent.mkdir(exist_ok=True)
                with p.open('x',encoding='utf-8') as f:
                    for r in records:f.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n')
            report['output_sha256']={str(p.relative_to(tmp)):sha(p) for p in sorted(tmp.rglob('*.jsonl'))}
            (tmp/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            require(all(sha(root/k)==h for k,h in tracked.items()),'source changed during export')
            require(not out.exists(),'output appeared during export');tmp.rename(out)
        finally:
            if tmp.exists():shutil.rmtree(tmp)
    print(json.dumps({'status':'PASS','mode':report['mode'],'cohorts':summary,'output':str(out) if a.write else None},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
