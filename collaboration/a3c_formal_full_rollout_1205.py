#!/usr/bin/env python3
'''Fixed-cohort validation replay: frozen weights, full candidates, original fallback.
No API, training, test or budget claim. Original frozen V0 is not retrained V1.
Failures retain observed evidence and get no terminal answer; no forced-answer substitution.
'''
import argparse, collections, importlib, json, random, sys
from pathlib import Path
import torch
import joblib
import a3c_formal_cached_rollout_1205 as roll
import a3c_fixed_rollout_1205 as old
import a3c_action_refresh_1205 as ar
import a2t_formal_train_1205 as ft
import a2t_formal_action_features_1205 as fa

gr=roll.gr; need=gr.need; read=gr.read; rows=gr.rows; sha=gr.sha; idx=gr.index; v2=fa.v2
DS=roll.DS; SEEDS=roll.SEEDS; MODES=roll.MODES
INPUT='advanced_v1/A3-C/formal_complete_inputs_1205_v1/3cfe3eb2db88e7c1/report.json'
AF=ft.REPORT
POLICIES=(*roll.POLICIES,'V0-original-frozen','V3-Static')
PAIRS=(*roll.PAIRS,('V3-Joint','V3-Static'),('V3-Joint','V0-original-frozen'))
STAGES=('t0','R1_B','R1_C','R1_D')

def old_models(root,track,qids):
    sys.path.insert(0,str(root));m=importlib.import_module('11_train_transition_models');step=fa.ef.load_step09(root)
    op=track(root/old.OLD);r=read(op);c=r['config']
    need(op.parent.name==m.pilot.digest(c)[:16] and c['seeds']==list(SEEDS) and c['local_class_order']==list(m.t.C) and c['transition_class_order']==list(m.C) and c['local_features']==list(step.FEATURES) and c['base_features']==list(m.BASE) and c['extra_features']==list(m.EXTRA),'original fit identity')
    tq={q for f in c['folds'] for q in f['held_qids']};need(not tq&set(qids),'original fit validation leakage')
    for n,h in c['code_sha256'].items():track(root/n,h)
    nets={}
    for run in r['runs']:
        s=run['seed'];need(run['config_sha256']==m.pilot.digest(c),'old seed identity');p=op.parent/f'seed{s}'
        w=read(track(p/'weights.json',run['artifacts_sha256']['weights.json']));pr=joblib.load(track(p/'preprocessors.joblib',run['artifacts_sha256']['preprocessors.joblib']))
        need(w['seed']==s and w['local_class_order']==list(m.t.C) and w['transition_class_order']==list(m.C),'old class order')
        need(all(set(z['train_qids'])<=tq for z in w['local'].values()) and set(w['transition']['M2-Matrix']['training_qids'])<=tq,'old fit provenance')
        net=m.Net('M2-Matrix');net.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in w['transition']['M2-Matrix']['state_dict'].items()});net.eval();lex=m.Lexical.__new__(m.Lexical);lex.w=pr['word_tfidf'];lex.c=pr['char_tfidf'];nets[s]=(w['local'],net,lex,pr['node_scaler'])
    need(set(nets)==set(SEEDS),'old seed coverage');return m,nets

def original_scores(orig,obs,q,m,net,kind):
    if not orig or orig['status']!='ready':return None
    out={}
    for c in obs['candidates']:
        a=c['agent_id']
        if a not in obs['legal_agents']:continue
        p={'payload':{'question':obs['question'],'query':q,'candidate':c}}
        z=old.old_prediction(net,m,orig['graph'],orig['base'],orig['texts'],p,kind)
        if z is None:return None
        out[a]=z['delta_F']
    need(set(out)==set(obs['legal_agents']),'original legal set');return out

def bind_validation_seed(r,f,seed):
    # The formal validation exporter has no row-level seed. The caller has
    # already verified the seed-specific file path and SHA256 against A2 fit.
    # Never overwrite conflicting metadata or accept train/OOF rows here.
    need(r.get('split')==f.get('split')=='val' and seed in SEEDS,'validation posterior seed source')
    need('seed' not in r or r['seed']==seed,'validation posterior seed conflict')
    v2.posterior_identity(r,f,seed)
    return dict(r,seed=seed)

def score_vectors(z):
    out={p:(z[m]['F'] if k=='F' else .5*(z[m]['F']+z[m][k])) for p,(m,k) in roll.SPECS.items()};return out

def replay(raw,groups,policy,rd):
    stage='t0';owner=raw;units=raw['initial_units'];trace=[];routes=[];answer=None
    if raw['status']!='attempted':return dict(trace=trace,units=units,answer=None,status=raw['status'],routes=routes,successful_rounds=0)
    success=0
    for _ in range(rd):
        g=groups.get(stage);sc=(g or {}).get('scores',{}).get(policy)
        if sc is None:return dict(trace=trace,units=units,answer=None,status=(g or {}).get('reasons',{}).get(policy,'unavailable_public_state_or_query'),routes=routes,successful_rounds=success)
        need(set(sc)==set(roll.expected(stage)),'incomplete candidate set');a=gr.pick(sc);routes.append(g['routes'][policy]);trace.append(a)
        owner0,branches=roll.get_group(raw,stage);need(owner0 is not None,'public state drift');br=branches[a];f=br.get('feedback');qr=owner0['query_common'];link=br.get('query') or {}
        if not f or f.get('status') not in roll.GOOD:return dict(trace=trace,units=units,answer=None,status='feedback_'+(f or {}).get('status','missing'),routes=routes,successful_rounds=success)
        need(link.get('query')==qr['query']==f['query'] and link.get('common_prompt_sha256')==qr['prompt_sha256'],'selected common query mismatch');obs=raw['initial_observation'] if stage=='t0' else owner0['feedback']['observation_after'];need(f['observation_before']==obs,'selected feedback history mismatch')
        units=br['evidence_after'];answer=br.get('answer');stage=roll.child(stage,a);success+=1
    st=(answer or {}).get('status','missing')
    if st=='ok':need(answer['input']['question']==raw['initial_observation']['question'] and answer['input']['visible_evidence']==[{k:u[k] for k in ('unit_id','title','text')} for u in units],'answer evidence mismatch')
    return dict(trace=trace,units=units,answer=answer if st=='ok' else None,status='complete' if st=='ok' else 'answer_'+st,routes=routes,successful_rounds=success)

def main(root,a2report=None):
    hashes={}
    def track(p,expected=None):
        h=sha(p);need(expected is None or h==expected,'source hash mismatch '+str(p));hashes[str(p.relative_to(root))]=h;return p
    def export(p,r,n,lines=True):
        f=track(p.parent/n,r['output_sha256'][n]);return rows(f) if lines else read(f)
    ip=track(root/INPUT);ir=read(ip);need(ir['status']=='FORMAL_A3_PUBLIC_INPUTS_COMPLETE' and ir['complete'] and ir['max_remaining_protocol_calls']==0,'input incomplete')
    groups=idx(export(ip,ir,'decision_groups.json',False),lambda z:(z['qid'],z['stage']));missing=idx(export(ip,ir,'unavailable_groups.json',False),lambda z:(z['qid'],z['stage']));orig=idx(export(ip,ir,'original_features.jsonl'),lambda z:z['snapshot_id']);plans=idx(export(ip,ir,'public_action_plans.jsonl'),lambda z:(z['qid'],z['stage']));match=export(ip,ir,'match_records.json',False)
    need(len(groups)==1584 and len(missing)==16 and not set(groups)&set(missing) and len(orig)==796 and len(plans)==2924 and set(match)=={v2.key(p) for p in plans.values()},'public input coverage')
    for p in plans.values():fa.verify_record(match[v2.key(p)],p);need(fa.terminal(match[v2.key(p)]),'nonterminal match')
    vp=track(root/roll.VAL,ir['config']['source_sha256'][roll.VAL]);vr=read(vp);need(vr['complete'] and vr['status']=='FORMAL_VAL_COLLECT_COMPLETE','val source')
    raw={}
    for i in vr['checkpoint_index']:
        z=read(track(vp.parent/i['checkpoint'],i['sha256']));r=z['row'];q=r['qid'];need(q==i['qid']==z['qid'] and r['dataset']==i['dataset'] and r['split']=='val' and q not in raw,'checkpoint identity');raw[q]=r
    need(collections.Counter(r['dataset'] for r in raw.values())=={d:200 for d in DS} and set(groups)|set(missing)=={(q,st) for q in raw for st in STAGES},'fixed cohort')
    fp=track(root/fa.FR,ir['config']['source_sha256'][fa.FR]);fr=read(fp);need(fr['status']=='FORMAL_A1_FEATURES_COMPLETE','A1 features incomplete');features=idx([z for z in export(fp,fr,'online_features.jsonl') if z['split']=='val' and z['status']=='feature_ready'],lambda z:z['snapshot_id'])
    ap=track(root/AF,ir['config']['source_sha256'][AF]);af=read(ap);need(af['status']=='FORMAL_A2_ACTION_FEATURES_COMPLETE','A2 feature source');trp=export(ap,af,'public_action_plans.jsonl');lex=v2.Lexical([p['payload'] for p in trp if p['split']=='train']);need(lex.provenance()==af['config']['lexical'],'train lexical identity')
    candidates=[root/a2report] if a2report else [p for p in sorted((root/roll.A2).glob('*/report.json')) if read(p).get('status')=='FORMAL_A2_TRAIN_COMPLETE'];need(len(candidates)==1,'select completed A2 report with --a2-report');rp=track(candidates[0]);fit=read(rp);c=fit['config'];need(fit['status']=='FORMAL_A2_TRAIN_COMPLETE' and c['seeds']==list(SEEDS) and set(c['models'])==set(MODES) and c['source_sha256'][AF]==sha(ap),'A2 fit identity')
    m,oldnets=old_models(root,track,raw)
    post={};nets={};cached={}
    for s in SEEDS:
        pp=root/fa.A1/'joint19'/f'seed_{s}'/'validation_predictions.jsonl';post[s]=idx(rows(track(pp,c['source_sha256'][str(pp.relative_to(root))])),lambda r:r['snapshot_id']);need(set(post[s])==set(features),'val posterior coverage')
        post[s]={sid:bind_validation_seed(r,features[sid],s) for sid,r in post[s].items()}
        nets[s]={};cached[s]={}
        for name in MODES:
            net=ft.b.make(name);pre=f'{name}/seed_{s}/'
            if net is not None:
                w=track(rp.parent/(pre+'model.pt'),fit['output_sha256'][pre+'model.pt']);net.load_state_dict(torch.load(w,map_location='cpu',weights_only=True));net.eval()
            nets[s][name]=net
            cached[s][name]=idx(export(rp,fit,pre+'validation_predictions.jsonl'),lambda r:(r['qid'],r['stage']))
    fdir=root/roll.FORMAL;frz=read(track(fdir/'report.json',vr['config']['formal_report_sha256']));need(frz['summary']['status']=='FORMAL_DATA_FREEZE_PASS','freeze identity')
    cfg=dict(version='formal-a3-full-fixed-1205-v1',sources=hashes,script_sha256=sha(Path(__file__)),helpers={Path(x.__file__).name:sha(Path(x.__file__)) for x in (roll,old,ar,ft,fa,gr)},policies=list(POLICIES),seeds=list(SEEDS),eta=0,scope='fixed 400 validation qids, all legal public candidates, frozen original fallback, no strict V1 or budget')
    out=root/'advanced_v1/A3-C/formal_full_rollout_1205_v1'/gr.digest(cfg)[:16];out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():
        r=read(out/'report.json');need(r['config']==cfg,'resume identity');[gr.checked(out/k,v) for k,v in r['output_sha256'].items()];show(r,out/'report.json');return
    print('FORMAL_A3_FULL_ROLLOUT_PREFLIGHT_PASS api_calls=0',flush=True)
    bg={k:lex.compute(p['payload'],features[p['before_snapshot_id']]['lexical_node_texts']) for k,p in plans.items()};scores={};reuse_checks=collections.Counter()
    for s in SEEDS:
        result={q:{} for q in raw}
        for (q,stage),g in sorted(groups.items()):
            r=raw[q];owner,branches=roll.get_group(r,stage);need(owner is not None and g['legal_agents']==list(roll.expected(stage)) and g['query']==owner['query_common']['query'],'group drift');obs=r['initial_observation'] if stage=='t0' else owner['feedback']['observation_after'];sid=g['snapshot_id'];need(orig[sid]['qid']==q,'original snapshot identity');legal=g['legal_agents'];cd={c['agent_id']:c for c in obs['candidates']}
            rng=random.Random(f'{s}|{q}|{stage}|random');ss={'Random':{a:rng.random() for a in legal},'Keyword':{a:roll.keyword(g['query'],cd[a]) for a in legal}};routes={p:'public_baseline' for p in ss};reasons={}
            dual=original_scores(orig[sid],obs,g['query'],m,oldnets[s],'dual');ss['V0-original-frozen']=dual;routes['V0-original-frozen']='original';reasons['V0-original-frozen']='original_feature_or_catalog_unavailable'
            isjoint=g['route']=='auto_released_candidate';static_ok=isjoint and (q,'t0') in groups and groups[q,'t0']['snapshot_id'] in post[s]
            if isjoint:
                for a in legal:
                    k=(q,roll.child(stage,a));p=plans[k];need(p['before_snapshot_id']==sid and p['payload']['query']==g['query'] and p['payload']['candidate']==cd[a],'public candidate identity');row,d=ar.model_input(p,features[sid],post[s][sid],bg[k],match[v2.key(p)]['checks']);z=ar.predictions(nets[s],d)
                    for name in MODES:
                        prev=cached[s][name].get(k)
                        if prev is not None:
                            need(prev['before_snapshot_id']==sid and all(abs(z[name][f]-prev[f])<4e-6 for f in ('F','C','C_ind')),'frozen prediction replay mismatch '+str((s,k,name)));reuse_checks[name]+=1
                    for policy,val in score_vectors(z).items():ss.setdefault(policy,{})[a]=val;routes[policy]='joint'
                    if static_ok:
                        zz=z['joint_full'] if stage=='t0' else old.static_prediction(p,row,post[s][groups[q,'t0']['snapshot_id']],post[s][sid],nets[s]['joint_full']);ss.setdefault('V3-Static',{})[a]=.5*(zz['F']+zz['C']);routes['V3-Static']='joint_static'
            if not isjoint or not static_ok:
                flat=original_scores(orig[sid],obs,g['query'],m,oldnets[s],'flat')
                for p in (*roll.SPECS,'V3-Static') if not isjoint else ('V3-Static',):ss[p]=flat;routes[p]='C-Flat/M2-Matrix-original';reasons[p]='fallback_feature_or_catalog_unavailable'
            need(set(ss)==set(POLICIES) and all(x is None or set(x)==set(legal) for x in ss.values()),'score group coverage');result[q][stage]=dict(scores=ss,routes=routes,reasons=reasons,source_route=g['route'])
        scores[s]=result;print('SCORES',s,len(groups),flush=True)
    # Freeze action choices and all trajectories BEFORE opening offline gold.
    roll.atomic(out/'scores.json',scores)
    paths={s:{p:{rd:{q:replay(r,scores[s][q],p,rd) for q,r in raw.items()} for rd in (1,2)} for p in POLICIES} for s in SEEDS}
    # Export only choices/status, not answer text, before gold.
    roll.atomic(out/'paths.json',{s:{p:{rd:{q:{k:x[k] for k in ('trace','status','routes','successful_rounds')} for q,x in qq.items()} for rd,qq in rr.items()} for p,rr in pp.items()} for s,pp in paths.items()})
    results={};per={}
    for ds in DS:
        ids=sorted(q for q,r in raw.items() if r['dataset']==ds);gold=[]
        for rel in (f'data_processed/{ds}/val/gold_offline_only.jsonl',f'environments/{ds}/val/audit_offline_only.jsonl',f'data_processed/{ds}/val/corpus_env_only.jsonl'):
            gold.append(idx(rows(gr.checked(fdir/rel,frz['output_sha256'][rel])),lambda z:z['qid']))
        need(all(set(x)==set(ids) for x in gold),'gold coverage');results[ds]={};per[ds]={}
        for rd in (1,2):
            rr={s:{p:[] for p in POLICIES} for s in SEEDS}
            for s in SEEDS:
                for p in POLICIES:
                    for q in ids:
                        x=paths[s][p][rd][q];z=roll.score(x,raw[q],*(g[q] for g in gold));z.update(routes=x['routes'],successful_rounds=x['successful_rounds'],fallback_used=float('C-Flat/M2-Matrix-original' in x['routes']));rr[s][p].append(z)
            keys=('Recall','R0','DocumentRecall','EM','F1','full_support','full_support_correct','completed','nonabstain','successful_rounds','fallback_used')
            agg={p:gr.stat([{k:gr.mean([x[k] for x in rr[s][p]]) for k in keys} for s in SEEDS]) for p in POLICIES};ci={a+' minus '+b:{k:gr.bootstrap(rr,a,b,k) for k in ('Recall','EM','F1')} for a,b in PAIRS};counts={p:{s:dict(collections.Counter(x['status'] for x in rr[s][p])) for s in SEEDS} for p in POLICIES};changes={a+' vs '+b:gr.stat([{'path_change_rate':gr.mean([float(x['trace']!=y['trace']) for x,y in zip(rr[s][a],rr[s][b])])} for s in SEEDS]) for a,b in PAIRS}
            results[ds][str(rd)]=dict(fixed_qids=200,metrics=agg,paired_bootstrap=ci,status_counts=counts,path_changes=changes);per[ds][str(rd)]=rr
    roll.atomic(out/'per_qid.json',per);rep=dict(status='FORMAL_A3_FULL_FIXED_ROLLOUT_COMPLETE',api_calls=0,config=cfg,results=results,cached_prediction_replay_checks=dict(reuse_checks),output_sha256={n:sha(out/n) for n in ('scores.json','paths.json','per_qid.json')},notes=['All 200 qids per dataset retained; missing paths have last observed evidence and no terminal answer, not forced answer.','V0 frozen historical original Dual/M2-Matrix; fallback frozen original Flat/M2-Matrix F only; not protocol-matched retrained V1. Empty original catalog or absent features remain unavailable, not a random substitution.','Static uses fixed initial structured posterior and current public action inputs; if initial posterior unavailable use original fallback.','Keyword title overlap diagnostic. No gold in choice, no test, no API, no hard token budget, no external semantic routing/iterative retrieval.']);roll.atomic(out/'report.json',rep);show(rep,out/'report.json')

def show(r,p):
    print(r['status'],'api_calls=0',flush=True)
    for d in DS:
        for rd,v in r['results'][d].items():
            print(d,'R'+rd,'fixed',v['fixed_qids']);
            for m,x in v['metrics'].items():print(m,' '.join(f'{k}={x[k]["mean"]:.6f}±{x[k]["sample_std"]:.6f}' for k in ('Recall','EM','F1','completed','fallback_used')))
            for k in ('V3-Joint minus V2','V3-Joint minus V3-Ind','V3-Joint minus MatrixAug-F','V3-Joint minus V3-Static','V3-Joint minus V0-original-frozen'):print(k,json.dumps(v['paired_bootstrap'][k]))
    print('REPORT:',p,flush=True)

def seed_interface_selftest():
    # Exercise the real legacy action adapter with formal-shaped validation
    # predictions, which deliberately omit the seed, for every model mode.
    for k in (0,1,2,6):
        torch.manual_seed(42+k);n=k+1;bs=[f'e{i}' for i in range(k)];ids=[f'f{i}' for i in range(n)]
        I=torch.zeros(n,k,dtype=torch.bool);J=I.clone();Pa=torch.zeros(k,k,dtype=torch.bool)
        for j in range(k):I[j+1,j]=True;J[j,j]=J[j+1,j]=True
        for j in range(1,k):Pa[j,j-1]=True
        facts=[dict(fact_id=i,I=[b for j,b in enumerate(bs) if I[t,j]],J=[b for j,b in enumerate(bs) if J[t,j]]) for t,i in enumerate(ids)]
        slots=[dict(slot_id=b,parent_slot_ids=[e for j,e in enumerate(bs) if Pa[t,j]]) for t,b in enumerate(bs)]
        p=dict(qid='q',dataset='hotpotqa',split='val',stage='R1_B',before_stage='t0',before_snapshot_id='s',round=1,agent='B',payload=dict(question='q',facts=facts,slots=slots,bridge_slot_ids=bs,visible_evidence=[],query='q',candidate=dict(agent_id='B',documents=[]),remaining_budget=2,previous_communication=[]))
        f=dict(qid='q',dataset='hotpotqa',split='val',snapshot_id='s',structure={},fact_order=ids,bridge_order=bs,feature_u=torch.rand(n,19).tolist(),feature_v=torch.rand(k,19).tolist(),status='feature_ready')
        o=ar.core.infer(torch.rand(k,2),torch.rand(n),I,J,Pa)
        r=dict(f,**{t:o[t].tolist() for t in ('b','q','r','C')},p_BMS=o['p'].tolist());assert 'seed' not in r
        checks=ar.v3.parse({'facts':[dict(id=i,entity_match=None,relation_match=None,doc_ids=[]) for i in ids],'slots':[dict(id=b,possible_slot_value=None,doc_ids=[]) for b in bs]},p['payload'])
        for seed in SEEDS:
            post=bind_validation_seed(r,f,seed);assert post['seed']==seed and 'seed' not in r
            row,d=ar.model_input(p,f,post,([0.]*12,[[0.,0.]]*n),checks)
            nets={m:ft.b.make(m) for m in MODES};z=ar.predictions(nets,d);assert set(z)==set(MODES)
            zz=old.static_prediction(p,row,post,post,nets['joint_full']);assert abs(zz['C']-z['joint_full']['C'])<3e-6
        for bad in (dict(r,seed=99),dict(r,split='train'),dict(r,qid='other')):
            try:bind_validation_seed(bad,f,42)
            except ValueError:pass
            else:raise AssertionError('invalid posterior accepted')
    print('FORMAL_A3_VALIDATION_SEED_INTERFACE_PASS (synthetic, zero API)')

def selftest():
    seed_interface_selftest()
    roll.selftest();ob={'legal_agents':list(roll.AGENTS),'candidates':[{'agent_id':a,'documents':[{'title':a}]} for a in roll.AGENTS],'question':'Q'};r={'qid':'q','status':'attempted','initial_observation':ob,'initial_units':[],'query_common':{'status':'ok','query':'B','prompt_sha256':'p'},'branches':[]}
    for a in roll.AGENTS:r['branches'].append({'agent_id':a,'query':{'query':'B','common_prompt_sha256':'p'},'feedback':{'status':'ok','query':'B','observation_before':ob},'evidence_after':[],'answer':{'status':'ok','input':{'question':'Q','visible_evidence':[]},'result':{'answer':'a'}}})
    g={'t0':{'scores':{'V2':{'B':1,'C':0,'D':0}},'routes':{'V2':'C-Flat/M2-Matrix-original'}}};assert replay(r,g,'V2',1)['status']=='complete';z=replay(r,g,'V2',2);assert z['status']=='unavailable_public_state_or_query' and z['answer'] is None and z['successful_rounds']==1;assert replay(r,{},'V2',1)['trace']==[];assert replay(dict(r,status='provider_rejected'),g,'V2',1)['status']=='provider_rejected';print('FORMAL_A3_FULL_FIXED_SELFTEST_PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--a2-report',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.self_test:selftest()
    else:main(a.root.resolve(),a.a2_report)
