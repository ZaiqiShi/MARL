#!/usr/bin/env python3
"""
新增六组不确定性对照实验（第二阶段：第 6 组 Advanced-Lite）。

【本轮要求 / 控制变量】
    暂停 A2-T 的实体事件与事实事件联合转移方案，六组统一采用 MatrixAug，
    先单独考察不同当前不确定性估计对转移预测及最终协作的影响。
    本轮不改动作价值函数，不加 B→M 解锁奖励，也不引入新的转移模型。
    六组定义如下（状态顺序固定为 B/M/S）：
      1. No-UQ         ：不使用估计概率，以 (1/3, 1/3, 1/3) 作为统一先验。
      2. Initial-UQ    ：初版 C-Dual (13→16→2) 推导的三态软概率。
      3. Advanced-UQ   ：完整进阶 A1-U (joint19) 的三态软概率。
      4. Reference-BMS ：查询前参考 B/M/S 标签的 one-hot；未知标签用均匀分布。
                           仅作诊断对照，不是可部署方法；不输入查询后参考标签。
      5. Advanced-Hard ：完整 A1-U 三态概率的 argmax 类别转为 one-hot。
      6. Advanced-Lite ：瘦身 A1-U 的三态软概率（保留绑定和事实支持估计）。

【统一 MatrixAug 与公平对照】
    每个事实节点 i 与候选 Agent a 的输入为 79 维：
      40 维节点–动作特征 + 38 维相关槽位–动作特征均值 + 1 维相关槽位数量。
    MLP: 79→64→9，输出 reshape 为 3×3 矩阵 T_i(a)，逐行 softmax。
    给定查询前 p_i=[P(B),P(M),P(S)]，联合转移 J_i(z,z')=p_i(z)T_i(a)[z,z']，
    后态概率 p'_i=p_i T_i(a)。各方法分别训练 MatrixAug，不共享训练后权重。
    三处同步替换：节点 BMS 输入、槽位聚合 BMS 输入、后态边缘化使用的 p_i。
    六组均屏蔽原自节点/父节点的六维 BMS 采样频率（置零而非删维），避免
    No-UQ / Advanced-Hard 直接获得旧软概率；其余证据、结构、路由与匹配特征
    保留。因此 No-UQ 是移除显式状态估计的对照，并非移除所有证据相关特征。
    MatrixAug 原训练损失不变：后态 CE + 已知前后态的条件转移 CE
    + 独立节点完整链 BCE。完整链损失仍存在于 MatrixAug，而非瘦身 A1-U。
    协作只使用 F(a)=节点预计 P(S) 的均值（同一快照下等价于最大化 ΔF）；
    不使用完整链 C 作为动作评分，不加解锁奖励。原异常/不可用路径回退共用
    归档 MatrixAug-F 的评分与路由；回退不作为新的不确定性估计结果解释。

【数据、训练与评价口径】
    HotpotQA / MuSiQue 各 Train250、Val200；两个数据集联合训练、分别报告，
    Seed 42/43/44。复用原工程公开动作、证据快照、核验标签和真实回复缓存。
    训练按 qid 分批（16 题），AdamW，最多 100 epoch，patience=10，
    按验证后态 Brier 选 MatrixAug checkpoint；未知监督标签按掩码处理。
    不重新训练冻结 LLM，不重新采集回复（新增 API 调用为 0）。
    对原缓存做 SHA-256、样本 ID、事实顺序及划分检查；按实际路径回放 1/2 轮，
    锁定动作选择后才加载离线答案 gold 计算 Recall/EM/F1。
    报告后态 Accuracy、Macro-F1、Brier、Changed Accuracy、B→M/M→S F1、
    动作 Top1、支持增益 MAE、独立链 Brier 及协作 Recall/EM/F1。
    本轮为验证集开发实验，不是独立测试集结论。

【导师瘦身要求：仅修改 A1-U 当前不确定性估计】
    保留：原 19 维槽位/节点特征、共享实体槽位、实体绑定概率、条件事实支持
    概率、B/M/S 三态判断与独立实体/事实监督。
    删除：上游就绪条件的双输出绑定头、联合绑定配置 q(b|X) 的 2^K 枚举、
    联合完整链概率 C 和 A1-U 的链 BCE。槽位仍共享于相关事实节点，
    不是将每个事实节点的实体完全拆成互不相干的变量。
    两个 MLP 均为 19→32→1 + sigmoid：
      p_k=P(b_k=1|X)（每个共享槽位的边缘绑定概率）；
      s_i=P(f_i=1|必要槽位全部绑定,X)（条件事实支持概率）。
    在槽位绑定独立近似下，令 I_i 为事实输入槽位集合，J_i 为必要槽位集合
    （含 I_i 及相关输出槽位），空集合乘积为 1：
      A_i=∏_{k∈I_i} p_k；R_i=s_i ∏_{k∈J_i} p_k；
      P(B_i)=1-A_i；P(M_i)=A_i-R_i；P(S_i)=R_i。
    A1-Lite 损失：已知绑定标签 BCE + 必要槽位全部真绑定时的事实 BCE
    + 已知节点状态 CE。没有联合链概率及链 BCE；验证状态 Brier 选 epoch。
    对每个 seed 重新训练全训练池的 Lite 模型，并按相同 qid 五折生成 OOF：
    内层选择 epoch 后用该折训练池重训，对 heldout qid 预测。
    训练 MatrixAug 使用 Lite OOF，验证/回放使用全训练池 Lite 的验证预测。
    重新训练 3 个 MatrixAug；保留其 79→64→9 结构、损失及 F-only 决策。
    注意：这里的独立近似仅替代 A1-U 当前状态联合推断；未修改 MatrixAug 的
    后态独立链 BCE，也未将其加入动作评分。前五组已完成的结果不重算。

【运行与输出】
    从 advanced_v1 的父目录执行（--root 指向父目录，不是 advanced_v1 本身）：
      python advanced_v1/code/matrixaug_lite_ablation.py --root . --out matrixaug_lite_results --previous matrixaug_results/report.json
    --previous 必须为第一阶段原始 report.json；校验完成状态、种子、数据规模、
    模型/评分口径及共有缓存哈希后合并。不用重新运行已完成的前五组。
    依赖原工程 code/ 下 a1u_formal_train_1205、a2t_formal_train_1205、
    a3c_formal_full_rollout_1205 及对应固定归档路径；需 PyTorch、NumPy、scikit-learn。
    输出 Lite 全训练/OOF 权重、各快照绑定/支持/BMS 概率、Lite 当前状态指标、
    第六组 MatrixAug 权重、训练/评价记录、协作路径及最终六组 report.json。
    建议使用新输出目录，避免覆盖既有实验结果。
"""
import argparse, sys, json, random, copy, collections, hashlib, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--previous',type=Path,required=True)
args=ap.parse_args();root=args.root.resolve();base=root/'advanced_v1';out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(base/'code'))
import a2t_formal_train_1205 as ft
import a1u_formal_train_1205 as a1
import a3c_formal_full_rollout_1205 as full
b=ft.b;gr=full.gr;roll=full.roll;fa=full.fa;v2=full.v2
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
SEEDS=(42,43,44); MODES=('Advanced-Lite',)
a1dir=base/'A1-U/formal_fit_1205_v1/04a6d05de962f953'
a2dir=base/'A2-T/formal_action_features_1205_v1/7b004fbb825feed0'
oldfit=base/'A2-T/formal_fit_1205_v1/ec9beedd94de7061'
rp=base/'A3-C/formal_full_rollout_1205_v1/63803abddf7e77ce/report.json'
frp=root/fa.FR;erp=root/a1.EVENT;ip=root/full.INPUT
def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as f:return [json.loads(x) for x in f if x.strip()]
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sources={}
# 缓存来源校验：拒绝与归档报告哈希不一致的数据，记录实验来源。
def checked(p,h):
    got=sha(p);assert got==h,(p,got,h);sources[str(p.relative_to(root))]=got;return p
def export(rp,name,isrows=True):
    p=checked(rp.parent/name,read(rp)['output_sha256'][name]);return rows(p) if isrows else read(p)
def ix(rr,key):
    d={key(x):x for x in rr};assert len(d)==len(rr);return d
def tensor(x):return torch.tensor(x,dtype=torch.float32)
def label(x):return {'B':0,'M':1,'S':2,None:-1}[x]
start=time.monotonic()
fit=read(oldfit/'report.json');orig=read(rp);feat=read(a2dir/'report.json');ev=read(erp)
for p in (a2dir/'report.json',frp,erp):
    checked(p,fit['config']['source_sha256'][str(p.relative_to(root))])
plans=ix(export(a2dir/'report.json','public_action_plans.jsonl'),lambda r:v2.key(r))
events=ix(export(erp,'offline_events.jsonl'),lambda r:(r['qid'],r['stage']))
features=ix([r for r in export(frp,'online_features.jsonl') if r['status']=='feature_ready'],lambda r:r['snapshot_id'])
labs={}
for rel,h in ev['config']['sources'].items():
    lp=checked(root/rel,h);lr=read(lp)
    # label exports also checked against A1's frozen training source manifest
    lpath=lp.parent/'snapshot_labels.jsonl'
    checked(lpath,read(a1dir/'fit_report.json')['config']['source_sha256'][str(lpath.relative_to(root))])
    for l in rows(lpath):
        sid=l['snapshot_id'];assert sid not in labs;labs[sid]=l
assert len(plans)==6668 and len(features)==1985
# 查询前证据核验参考状态，-1 代表未知；仅 Reference-BMS 作为输入，其余用于监督/评价。
refs={}
for sid,f in features.items():
    l=labs[sid];m={x['fact_id']:label(x['state']) for x in l['policies']['primary_dev']['states']}
    refs[sid]=torch.tensor([m[i] for i in f['fact_order']],dtype=torch.long)
# A1-Lite 核心：两个 19→32→1 概率头；共享槽位独立边缘化，不枚举配置、不计算 C。
class Lite(torch.nn.Module):
    def __init__(self):
        super().__init__();self.binding=torch.nn.Sequential(torch.nn.Linear(19,32),torch.nn.ReLU(),torch.nn.Linear(32,1));self.fact=torch.nn.Sequential(torch.nn.Linear(19,32),torch.nn.ReLU(),torch.nn.Linear(32,1))
    def forward(self,u,v,I,J):
        bp=self.binding(v).squeeze(-1).sigmoid();sp=self.fact(u).squeeze(-1).sigmoid()
        ready=torch.where(I,bp[:,None,:],1.).prod(-1);supported=torch.where(J,bp[:,None,:],1.).prod(-1)*sp
        return bp,sp,torch.stack((1-ready,ready-supported,supported),-1)
sdids=list(features);ld=[a1.b.convert(features[s],labs[s],'primary_dev') for s in sdids]
L=len(ld);N=max(len(d['ids']) for d in ld);K=max(len(d['bs']) for d in ld)
U=torch.zeros(L,N,19);V=torch.zeros(L,K,19);I=torch.zeros(L,N,K,dtype=torch.bool);J=I.clone();BY=torch.full((L,K),-1,dtype=torch.long);FY=torch.full((L,N),-1,dtype=torch.long);ZY=FY.clone()
LQ=collections.defaultdict(list)
for i,d in enumerate(ld):
    n,k=len(d['ids']),len(d['bs']);U[i,:n]=d['u'];V[i,:k]=d['v'];I[i,:n,:k]=d['I'];J[i,:n,:k]=d['J'];BY[i,:k]=d['by'];FY[i,:n]=d['fy'];ZY[i,:n]=d['zy'];LQ[d['qid']].append(i);assert torch.equal(d['zy'],refs[d['snapshot_id']])
# 仅在事实标签已知且其全部必要槽位的参考绑定为 1 时监督条件事实支持头。
FM=(FY>=0)&((BY[:,None,:]==1)|(~J)).all(-1)
TQ={d['qid'] for d in ld if d['split']=='train'};VQ={d['qid'] for d in ld if d['split']=='val'};assert not TQ&VQ

# 瘦身模型独立训练：绑定 BCE、条件支持 BCE、BMS CE；不含 A1 完整链损失。
def lite_fit(qids,sel,seed,epochs=100):
    torch.manual_seed(seed);rng=random.Random(seed);net=Lite();opt=torch.optim.AdamW(net.parameters(),lr=a1.lib.LR,weight_decay=a1.lib.WD);qs=sorted(qids);best=None;bv=float('inf');be=0;hist=[]
    if sel:vi=torch.tensor([i for q in sorted(sel) for i in LQ[q]])
    for ep in range(1,epochs+1):
        net.train();rng.shuffle(qs)
        for st in range(0,len(qs),a1.lib.BATCH):
            ix=torch.tensor([i for q in qs[st:st+a1.lib.BATCH] for i in LQ[q]])
            bp,sp,p=net(U[ix],V[ix],I[ix],J[ix]);by=BY[ix];fy=FY[ix];zy=ZY[ix];bm=by>=0;fm=FM[ix];zm=zy>=0;loss=p.sum()*0
            if bm.any():loss+=F.binary_cross_entropy(bp[bm].clamp(a1.core.EPS,1-a1.core.EPS),by[bm].float())
            if fm.any():loss+=F.binary_cross_entropy(sp[fm].clamp(a1.core.EPS,1-a1.core.EPS),fy[fm].float())
            if zm.any():loss+=-p[zm,zy[zm]].clamp_min(a1.core.EPS).log().mean()
            opt.zero_grad();loss.backward();opt.step()
        if sel:
            net.eval()
            with torch.no_grad():
                _,_,p=net(U[vi],V[vi],I[vi],J[vi]);y=ZY[vi];m=y>=0;val=float(((p[m]-F.one_hot(y[m],3))**2).sum(-1).mean())
            hist.append(val)
            if val<bv:bv=val;be=ep;best=copy.deepcopy(net.state_dict())
            if ep-be>=a1.lib.PATIENCE:break
    if sel:net.load_state_dict(best)
    else:be=ep
    net.eval();return net,dict(selected_epoch=be,epochs_run=ep,validation_brier=hist,parameters=sum(p.numel() for p in net.parameters()))

# 返回绑定概率、条件支持概率、三态概率；检查概率非负且三态和为 1。
def lite_predict(net,qids):
    ix=[i for q in sorted(qids) for i in LQ[q]]
    with torch.no_grad():
        bp,sp,p=net(U[ix],V[ix],I[ix],J[ix]);assert torch.isfinite(p).all() and (p>=-1e-7).all() and torch.allclose(p.sum(-1),torch.ones_like(p[:,:,0]),atol=1e-6)
        return {sdids[i]:dict(p_BMS=p[j,:len(ld[i]['ids'])].tolist(),binding_prob=bp[j,:len(ld[i]['bs'])].tolist(),s=sp[j,:len(ld[i]['ids'])].tolist()) for j,i in enumerate(ix)}
# 只在已知参考三态上计算瘦身 A1 当前状态指标。
def lite_metrics(pred):
    from sklearn.metrics import f1_score
    result={}
    for ds in b.DS:
        ss=[s for s in pred if features[s]['dataset']==ds];p=torch.cat([tensor(pred[s]['p_BMS']) for s in ss]);y=torch.cat([refs[s] for s in ss]);m=y>=0;p=p[m];y=y[m]
        result[ds]=dict(n_states=len(y),accuracy=float((p.argmax(-1)==y).float().mean()),macro_f1=float(f1_score(y.numpy(),p.argmax(-1).numpy(),labels=[0,1,2],average='macro')),state_brier=float(((p-F.one_hot(y,3))**2).sum(-1).mean()))
    return result
lite_runs=[]
# 按 seed 加载/生成当前三态概率：训练侧为 qid 折外预测，验证侧为全训练池预测。
def priors(seed):
    path=checked(a1dir/'joint19'/f'seed_{seed}'/'validation_predictions.jsonl',read(a1dir/'joint19'/f'seed_{seed}'/'done.json')['validation_predictions.jsonl']);p={'joint19':{r['snapshot_id']:tensor(r['p_BMS']) for r in rows(path)}}
    oofdir=a1dir/'oof'/f'seed_{seed}';done=read(oofdir/'done.json');tr=rows(checked(oofdir/'oof_predictions.jsonl',done['oof_predictions.jsonl']));p['joint19'].update({r['snapshot_id']:tensor(r['p_BMS']) for r in tr});folds=read(checked(oofdir/'folds.json',done['folds.json']))
    net,h=lite_fit(TQ,VQ,seed);vp=lite_predict(net,VQ);pred=dict(vp);m=lite_metrics(vp);torch.save(net.state_dict(),out/f'lite_a1_seed{seed}.pt');print('LITE A1 validation',seed,h['selected_epoch'],m,flush=True);foldinfo=[]
    for f in folds:
        pool,inner,held=map(set,(f['fit_qids'],f['inner_selection_qids'],f['heldout_qids']));assert not pool&held and pool|held==TQ and inner<=pool
        _,hh=lite_fit(pool-inner,inner,seed);net,h2=lite_fit(pool,set(),seed,hh['selected_epoch']);fp=lite_predict(net,held);assert not set(fp)&set(pred);pred.update(fp);torch.save(net.state_dict(),out/f'lite_a1_oof_seed{seed}_fold{f["fold"]}.pt');foldinfo.append(dict(fold=f['fold'],selected_epoch=hh['selected_epoch'],held_qids=len(held)));print('LITE OOF',seed,f['fold'],hh['selected_epoch'],flush=True)
    assert set(pred)==set(features)==set(p['joint19']);p['lite19']={s:tensor(x['p_BMS']) for s,x in pred.items()};save(out/f'lite_a1_predictions_seed{seed}.json',pred);rr=dict(seed=seed,fit=h,folds=foldinfo,metrics=m);lite_runs.append(rr);save(out/f'lite_a1_seed{seed}.json',rr);return p

# Remove all direct sampling-frequency uncertainty features from MatrixAug.
# Keep its 79-dimensional layout and all other inputs. Source priors replace
# both the direct and slot-pooled BMS features AND prior used for marginalization.
# 同时替换节点/槽位 BMS 特征，统一屏蔽原概率频率，保持 79 维接口。
def replace(row,plan,p0):
    n,k=len(row['fact_order']),len(row['bridge_order']);ids=row['fact_order'];bs=row['bridge_order']
    J=torch.tensor([[s in f['J'] for s in bs] for f in plan['payload']['facts']],dtype=torch.float32).reshape(n,k)
    assert ids==[f['fact_id'] for f in plan['payload']['facts']]
    wf=tensor(row['w_fact']).reshape(n,40).clone();ws=tensor(row['w_slot']).reshape(k,38).clone()
    wf[:,12:15]=p0
    wf[:,17:23]=0 # six raw self/parent BMS frequency features
    ws[:,:6]=0
    if k:ws[:,31:34]=(J.T@p0)/J.sum(0)[:,None]
    aug=torch.cat((wf,(J@ws)/J.sum(1,keepdim=True).clamp_min(1),J.sum(1,keepdim=True)),1)
    return aug
# 按实验组选择当前先验 p_i；Reference 仅用查询前标签，Hard 仅用预测类别。
def getprior(p,sid,mode):
    x=p['joint19'][sid]
    if mode=='Advanced-Lite':return p['lite19'][sid]
    if mode=='No-UQ':return torch.full_like(x,1/3)
    if mode=='Initial-UQ':return p['cdual13'][sid]
    if mode=='Advanced-UQ':return x
    if mode=='Advanced-Hard':return F.one_hot(x.argmax(-1),3).float()
    y=refs[sid];return torch.where((y>=0)[:,None],F.one_hot(y.clamp_min(0),3).float(),torch.full_like(x,1/3))
# 对齐动作特征与离线前后态监督；后态标签只用于训练或评价。
def make_data(seed,p):
    path=checked(a2dir/f'seed_{seed}'/'online_action_features.jsonl',feat['output_sha256'][f'seed_{seed}/online_action_features.jsonl'])
    rr=ix(rows(path),lambda r:r['action_id']);assert set(rr)==set(plans)
    d=[]
    for i,pl in plans.items():
        row=rr[i];sid=pl['before_snapshot_id'];e=events[pl['qid'],pl['stage']];pol=e['policies']['primary_dev'];fs={r['id']:r for r in pol['facts']}
        assert row['fact_order']==features[sid]['fact_order']
        pre=torch.tensor([label(fs[f]['before_state']) for f in row['fact_order']])
        y=torch.tensor([label(fs[f]['after_state']) for f in row['fact_order']])
        # exact current reference state alignment when known
        assert torch.equal(pre,refs[sid]),(sid,pre,refs[sid])
        assert torch.equal(tensor(row['x17'])[:,12:15],p['joint19'][sid])
        d.append(dict(**{k:pl[k] for k in b.IDENTITY},action_id=i,after_snapshot_id=e['after_snapshot_id'],same_evidence=e['same_evidence'],ids=row['fact_order'],bs=row['bridge_order'],y=y,pre=pre,chain=pol['after_chain_label'],policy=pol,row=row,plan=pl))
    return d
# 构造训练张量，填充节点维度；-1 标签与 mask 排除未知/填充位置。
def pack(dd,p,mode):
    N=max(len(d['ids']) for d in dd);L=len(dd)
    X=torch.zeros(L,N,79);P=torch.full((L,N,3),1/3);Y=torch.full((L,N),-1,dtype=torch.long);PRE=Y.clone();CY=torch.full((L,),-1,dtype=torch.long);mask=torch.zeros(L,N,dtype=torch.bool)
    for i,d in enumerate(dd):
        n=len(d['ids']);sid=d['before_snapshot_id'];pr=getprior(p,sid,mode)
        X[i,:n]=replace(d['row'],d['plan'],pr);P[i,:n]=pr;Y[i,:n]=d['y'];PRE[i,:n]=d['pre'];mask[i,:n]=True
        if d['chain'] is not None:CY[i]=d['chain']
    return X,P,Y,PRE,CY,mask
# 每组独立初始化并训练 MatrixAug；保留三项原损失及相同 checkpoint 选择规则。
def fit_matrix(dd,packed,seed,mode):
    X,P,Y,PRE,CY,M=packed;tr=collections.defaultdict(list);va=[]
    for i,d in enumerate(dd):
        if d['split']=='train':tr[d['qid']].append(i)
        else:va.append(i)
    va=torch.tensor(va);qs=sorted(tr);rng=random.Random(seed);torch.manual_seed(seed);net=b.make('matrix_aug');opt=torch.optim.AdamW(net.parameters(),lr=b.LR,weight_decay=b.WD);best=None;bv=float('inf');be=0;hist=[]
    # original three losses, masked and averaged per term across same qid batches
    # 行 softmax 得条件转移矩阵；先验逐行加权后沿前态轴求和，得到 p_after。
    def forward(ix):
        logits=net.net(X[ix]);T=logits.reshape(*logits.shape[:-1],3,3).softmax(-1);J=P[ix,:,:,None]*T;post=J.sum(-2)
        return T,J,post
    for ep in range(1,b.EPOCHS+1):
        net.train();rng.shuffle(qs)
        for st in range(0,len(qs),b.BATCH):
            ix=torch.tensor([i for q in qs[st:st+b.BATCH] for i in tr[q]])
            T,J,post=forward(ix);y=Y[ix];pr=PRE[ix];c=CY[ix];m=M[ix]
            valid=y>=0;paired=valid&(pr>=0);cv=c>=0;loss=0
            if valid.any():loss+=-post[valid,y[valid]].clamp_min(b.core.EPS).log().mean()
            if paired.any():loss+=-T[paired,pr[paired],y[paired]].clamp_min(b.core.EPS).log().mean()
            if cv.any():
                chain=torch.where(m,post[:,:,2],torch.ones_like(post[:,:,2])).prod(1)
                loss+=F.binary_cross_entropy(chain[cv].clamp(b.core.EPS,1-b.core.EPS),c[cv].float())
            opt.zero_grad();loss.backward();opt.step()
        net.eval()
        with torch.no_grad():
            _,_,post=forward(va);y=Y[va];ok=y>=0;v=float(((post[ok]-F.one_hot(y[ok],3))**2).sum(-1).mean())
        hist.append(v)
        if v<bv:bv=v;be=ep;best=copy.deepcopy(net.state_dict())
        if ep-be>=b.PATIENCE:break
    net.load_state_dict(best);net.eval()
    print('MATRIX',seed,mode,'epoch',be,'Brier',bv,flush=True)
    return net,dict(selected_epoch=be,epochs_run=ep,validation_brier=hist,parameters=sum(p.numel() for p in net.parameters()))
# 在验证集计算后态、关键转移及动作排序指标，分别按数据集汇报。
def evaluate(dd,packed,net):
    X,P,Y,PRE,CY,M=packed;va=[i for i,d in enumerate(dd) if d['split']=='val'];rr=[]
    with torch.no_grad():
        for i in va:
            d=dd[i];n=len(d['ids']);z=net({'aug':X[i,:n],'o':{'p':P[i,:n]}})
            r={k:d[k] for k in (*b.IDENTITY,'action_id','after_snapshot_id','same_evidence')};r.update(fact_order=d['ids'],bridge_order=d['bs'],p_BMS=z['p'].tolist(),prior_BMS=P[i,:n].tolist(),joint=z['joint'].tolist(),C=float(z['C']),C_ind=float(z['C_ind']),F=float(z['F']),joint_kind='learned_independent_node_matrix')
            rr.append(r)
    mm={}
    for ds in b.DS:
        r=b.subset(rr,ds);m,_=b.metrics(dd,r);m['extra']=ft.summarize_extra(dd,r);mm[ds]=m
    return mm,rr
# prepare full fixed-round rollout assets from exactly original protocol
ir=read(ip);groups=ix(export(ip,'decision_groups.json',False),lambda z:(z['qid'],z['stage']))
allplans=ix(export(ip,'public_action_plans.jsonl'),lambda z:(z['qid'],z['stage']))
match=export(ip,'match_records.json',False)
old_scores=export(rp,'scores.json',False)
# Missing exact training action exports for some rollout candidates are
# reconstructed using the original public lexical transform and check cache.
# Match archived reference F from original MatrixAug model before using.
lex=v2.Lexical([pl['payload'] for pl in plans.values() if pl['split']=='train'])
assert all(lex.provenance()[k]['vocabulary_sha256']==feat['config']['lexical'][k]['vocabulary_sha256'] for k in ('word','char'))
bg={k:lex.compute(pl['payload'],features[pl['before_snapshot_id']]['lexical_node_texts']) for k,pl in allplans.items()}
vp=checked(root/roll.VAL,ir['config']['source_sha256'][roll.VAL]);vr=read(vp)
raw={}
for i in vr['checkpoint_index']:
    r=read(checked(vp.parent/i['checkpoint'],i['sha256']))['row'];raw[r['qid']]=r
assert collections.Counter(r['dataset'] for r in raw.values())=={'hotpotqa':200,'musique':200}
print('Input cache verified',len(plans),'actions',len(features),'snapshots',len(raw),'validation questions',flush=True)
runs=[];allpaths={};replay_errors=[]
# 主循环：每个随机种子、每组先训练并保存权重，再以 F-only 做缓存协作回放。
for seed in SEEDS:
    p=priors(seed);dd=make_data(seed,p);nets={}
    for mode in MODES:
        packed=pack(dd,p,mode);net,h=fit_matrix(dd,packed,seed,mode);mm,rr=evaluate(dd,packed,net);nets[mode]=net
        pre=out/f'{mode}_seed{seed}'
        torch.save(net.state_dict(),pre.with_suffix('.pt'))
        save(pre.with_suffix('.json'),dict(mode=mode,seed=seed,fit=h,metrics=mm))
        runs.append(dict(mode=mode,seed=seed,fit=h,metrics=mm))
        print('METRICS',seed,mode,{ds:{k:round(mm[ds][k],5) for k in ('post_brier','macro_f1','changed_accuracy')} for ds in b.DS},flush=True)
    # 对自动候选重新评分；其他路由沿用统一归档回退，避免改变协作协议。
    scores=copy.deepcopy(old_scores[str(seed)])
    for (q,stage),g in groups.items():
        dst=scores[q][stage]
        for mode in MODES:
            dst['scores'][mode]=None if dst['scores']['MatrixAug-F'] is None else dict(dst['scores']['MatrixAug-F'])
            dst['routes'][mode]=dst['routes']['MatrixAug-F']
            if 'MatrixAug-F' in dst['reasons']:dst['reasons'][mode]=dst['reasons']['MatrixAug-F']
        if g['route']!='auto_released_candidate':continue
        for a in g['legal_agents']:
            key=(q,roll.child(stage,a));pl=allplans[key];sid=pl['before_snapshot_id'];f=features[sid]
            post={'p_BMS':p['joint19'][sid].tolist()}
            row=v2.vectors(pl,f,post,bg[key],match[v2.key(pl)]['checks'])
            with torch.no_grad():
                for mode,net in nets.items():
                    pr=getprior(p,sid,mode);aug=replace(row,pl,pr);z=net({'aug':aug,'o':{'p':pr}});dst['scores'][mode][a]=float(z['F'])
    allpaths[seed]={mode:{rd:{q:full.replay(r,scores[q],mode,rd) for q,r in raw.items()} for rd in (1,2)} for mode in MODES}
    save(out/f'paths_seed{seed}.json',{m:{rd:{q:{k:x[k] for k in ('trace','status','routes','successful_rounds')} for q,x in qq.items()} for rd,qq in pp.items()} for m,pp in allpaths[seed].items()})
    print('ROLLOUT complete',seed,flush=True)
# Only now open offline answer gold, after choices have been frozen.
fdir=root/roll.FORMAL;frz=read(checked(fdir/'report.json',vr['config']['formal_report_sha256']))
res={}
for ds in b.DS:
    ids=sorted(q for q,r in raw.items() if r['dataset']==ds);gold=[]
    for rel in (f'data_processed/{ds}/val/gold_offline_only.jsonl',f'environments/{ds}/val/audit_offline_only.jsonl',f'data_processed/{ds}/val/corpus_env_only.jsonl'):
        gold.append(ix(rows(checked(fdir/rel,frz['output_sha256'][rel])),lambda z:z['qid']))
    assert all(set(x)==set(ids) for x in gold)
    res[ds]={}
    for rd in (1,2):
        res[ds][rd]={}
        for mode in MODES:
            aa=[]
            for seed in SEEDS:
                scored=[roll.score(allpaths[seed][mode][rd][q],raw[q],*(g[q] for g in gold)) for q in ids]
                aa.append({k:float(np.mean([r[k] for r in scored])) for k in ('Recall','EM','F1','completed')})
            res[ds][rd][mode]=gr.stat(aa)
# 汇总三个种子的均值、样本标准差和原始指标。
agg={}
keys=['accuracy','macro_f1','post_brier','changed_accuracy','events.B->M.f1','events.M->S.f1','chain.brier','extra.ranking.top1_hit','extra.added_support.mae']
for ds in b.DS:
    agg[ds]={}
    for mode in MODES:
        vals={}
        for k in keys:
            ar=[b.path_value(r['metrics'][ds],k) for r in runs if r['mode']==mode]
            vals[k]=dict(mean=float(np.mean(ar)),sample_std=float(np.std(ar,ddof=1)),seeds=ar)
        agg[ds][mode]=vals
report=dict(status='COMPLETE',api_calls=0,elapsed_seconds=time.monotonic()-start,config=dict(seeds=SEEDS,train_per_dataset=250,val_per_dataset=200,mode_names=MODES,architecture='MatrixAug 79-64-9, row softmax',mask='raw self/parent BMS frequencies masked in node and slot features for all variants; replaced BMS3 in node, pooled slot and marginalization; no-UQ constant uniform; hard argmax one-hot; reference one-hot known current labels, uniform unknown',initial='C-Dual matched 13-16-2 with same grouped nested OOF folds; archived heldout validation predictions',training='same pooled 16-qid batches, AdamW, epochs<=100, patience10, pooled val post-Brier selection; vectorized exact loss formulation',fallback='identical archived MatrixAug-F fallback scores, shared for all modes',score='F only',source_sha256=sources),reference_unknown={sp:{ds:sum(int((refs[s]<0).sum()) for s in features if features[s]['split']==sp and features[s]['dataset']==ds) for ds in b.DS} for sp in ('train','val')},transition=agg,collaboration=res,runs=runs)
# 合并第一阶段的原始报告，先校验共同实验口径及缓存，再追加第六组。
prev=read(args.previous);assert prev['status']=='COMPLETE' and prev['config']['seeds']==list(SEEDS)
assert prev['config']['train_per_dataset']==250 and prev['config']['val_per_dataset']==200
assert prev['config']['architecture']==report['config']['architecture'] and prev['config']['score']=='F only'
for k,v in sources.items():assert prev['config']['source_sha256'][k]==v,k
for ds in b.DS:
    prev['transition'][ds].update(agg[ds])
    for rd in (1,2):prev['collaboration'][ds][str(rd)].update(res[ds][rd])
prev['runs']+=runs;prev['config']['mode_names']+=list(MODES)
prev['config']['lite']='A1-U-Lite: same 19D slot/node features, two 19-32-1 sigmoid heads, marginal independent slot probabilities; P(B)=1-prod_I p; P(S)=s*prod_J p; P(M)=prod_I p-P(S). Binding BCE on known own labels; fact BCE on all-J-bound mask; BMS CE; no C, chain BCE, conditional parent head or configuration enumeration. MatrixAug loss and F-only scoring unchanged. Same nested OOF folds.'
prev['config']['previous_report_sha256']=sha(args.previous);prev['lite_a1_runs']=lite_runs;prev['sixth_elapsed_seconds']=time.monotonic()-start
save(out/'report.json',prev)
print('DONE',out/'report.json',flush=True)
