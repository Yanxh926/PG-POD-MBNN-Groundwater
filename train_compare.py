
from pathlib import Path
import csv, json
import numpy as np

ROOT=Path(__file__).resolve().parent; OUT=ROOT/"outputs"; OUT.mkdir(exist_ok=True)
POD=np.load(OUT/"pod_model.npz"); C=np.load(OUT/"pod_coefficients.npz")
D=np.load(r"D:\Project\c01_261030a_韶关东阳光地下水ML模拟\c04_多尺度复合工况\ml_dataset\multiscale_head_dataset.npz")
x=C["inputs"].astype(float); y=C["coefficients"].astype(float); groups=C["groups"].astype(str); cases=C["cases"].astype(str)
train=groups=="train"; val=groups=="validation"; test=groups=="test"
xmean=x[train].mean(0); xstd=x[train].std(0); ymean=y[train].mean(0); ystd=y[train].std(0)
xs=(x-xmean)/xstd; ys=(y-ymean)/ystd; modes=POD["modes"].astype(float); active=POD["active_mask"].astype(bool)

def init_dense(rng,a,b):
    q=np.sqrt(6/(a+b)); return rng.uniform(-q,q,(a,b)),np.zeros(b)
def init_model(kind,seed):
    r=np.random.default_rng(seed)
    if kind=="mlp":
        w1,b1=init_dense(r,7,24); w2,b2=init_dense(r,24,24); wo,bo=init_dense(r,24,y.shape[1]); return [w1,b1,w2,b2,wo,bo]
    wr,br=init_dense(r,2,8); wv,bv=init_dense(r,2,8); ww,bw=init_dense(r,3,8)
    wf,bf=init_dense(r,24,24); wd,bd=init_dense(r,24,24); wo,bo=init_dense(r,24,y.shape[1]); ws,_=init_dense(r,7,y.shape[1])
    return [wr,br,wv,bv,ww,bw,wf,bf,wd,bd,wo,bo,ws]

def forward(kind,x,p):
    if kind=="mlp":
        h1=np.tanh(x@p[0]+p[1]); h2=np.tanh(h1@p[2]+p[3]); out=h2@p[4]+p[5]
        return out,(x,h1,h2)
    hr=np.tanh(x[:,:2]@p[0]+p[1]); hv=np.tanh(x[:,2:4]@p[2]+p[3]); hw=np.tanh(x[:,4:]@p[4]+p[5])
    cat=np.concatenate([hr,hv,hw],1); h=np.tanh(cat@p[6]+p[7]); d=np.tanh(h@p[8]+p[9]); h2=h+0.5*d
    return h2@p[10]+p[11]+x@p[12],(x,hr,hv,hw,cat,h,d,h2)

def loss_grad(kind,x,y,p,metric,l2=1e-6):
    pred,c=forward(kind,x,p); diff=pred-y; loss=float(np.mean(np.sum((diff@metric)*diff,1)))
    delta=2*(diff@metric)/len(x); g=[np.zeros_like(v) for v in p]
    if kind=="mlp":
        xx,h1,h2=c; g[4]=h2.T@delta; g[5]=delta.sum(0); dh2=delta@p[4].T
        dz2=dh2*(1-h2*h2); g[2]=h1.T@dz2; g[3]=dz2.sum(0); dz1=(dz2@p[2].T)*(1-h1*h1); g[0]=xx.T@dz1; g[1]=dz1.sum(0)
    else:
        xx,hr,hv,hw,cat,h,d,h2=c; g[10]=h2.T@delta;g[11]=delta.sum(0);g[12]=xx.T@delta
        dh2=delta@p[10].T; dd=0.5*dh2; dzd=dd*(1-d*d);g[8]=h.T@dzd;g[9]=dzd.sum(0)
        dh=dh2+dzd@p[8].T; dzh=dh*(1-h*h);g[6]=cat.T@dzh;g[7]=dzh.sum(0);dcat=dzh@p[6].T
        for off,hb,cols,pi in [(0,hr,slice(0,2),0),(8,hv,slice(2,4),2),(16,hw,slice(4,7),4)]:
            dz=dcat[:,off:off+8]*(1-hb*hb);g[pi]=xx[:,cols].T@dz;g[pi+1]=dz.sum(0)
    for i in range(0,len(p),2):
        if i<len(p) and p[i].ndim==2: loss+=l2*np.sum(p[i]*p[i]);g[i]+=2*l2*p[i]
    return loss,g

def train_model(kind,metric,seed,max_epochs=12000,patience=1200):
    p=init_model(kind,seed); m=[np.zeros_like(v) for v in p];v=[np.zeros_like(v) for v in p]
    best=[q.copy() for q in p];score=np.inf;stale=0;hist=[]
    for ep in range(1,max_epochs+1):
        loss,g=loss_grad(kind,xs[train],ys[train],p,metric)
        for i,gg in enumerate(g):
            m[i]=.9*m[i]+.1*gg;v[i]=.999*v[i]+.001*gg*gg
            p[i]-=.006*(m[i]/(1-.9**ep))/(np.sqrt(v[i]/(1-.999**ep))+1e-8)
        if ep%20==0:
            pv,_=forward(kind,xs[val],p);dv=pv-ys[val];sv=float(np.mean(np.sum((dv@metric)*dv,1)));hist.append((ep,loss,sv))
            if sv<score-1e-8:score=sv;best=[q.copy() for q in p];stale=0
            else:stale+=20
            if stale>=patience:break
    return best,hist

base_metric=np.diag(ystd*ystd)/active.sum()
poly=np.loadtxt(r"D:\Project\c01_261030a_韶关东阳光地下水ML模拟\c04_多尺度复合工况\data\aoi_polygon.csv",delimiter=",",skiprows=1)
from matplotlib.path import Path as MplPath
rr,cc=np.indices(active.shape[1:]); xx=434715+30*cc; yy=2738942-30*rr
aoi2=MplPath(poly).contains_points(np.c_[xx.ravel(),yy.ravel()]).reshape(xx.shape); aoi3=active&aoi2[None]
local_modes=modes[:,aoi3[active]]; local_raw=local_modes@local_modes.T/max(local_modes.shape[1],1)
first=np.argmax(active,axis=0); valid=active.any(0); maps=[]
for mode in modes:
    f=np.full(active.shape,np.nan);f[active]=mode;top=np.full(valid.shape,np.nan);top[valid]=f[first[valid],rr[valid],cc[valid]];maps.append(top)
grad_vectors=[]
for top in maps:
    gx=np.diff(top,axis=1);gy=np.diff(top,axis=0);grad_vectors.append(np.r_[gx[np.isfinite(gx)],gy[np.isfinite(gy)]])
minlen=min(map(len,grad_vectors));gm=np.array([g[:minlen] for g in grad_vectors]);grad_raw=gm@gm.T/max(minlen,1)
def scale(m): return m*(np.trace(np.eye(len(m)))/max(np.trace(m),1e-20))
Dstd=np.diag(ystd); improved_metric=base_metric+0.35*(Dstd@scale(local_raw)@Dstd)/active.sum()+0.35*(Dstd@scale(grad_raw)@Dstd)/active.sum()

rows=[]; models={}
actual=D["heads"].astype(np.float32); baseline=POD["baseline_head"].astype(float); mean_delta=POD["mean_delta_active"].astype(float)
def top_map(v):
    f=np.full(active.shape,np.nan);f[active]=v;out=np.full(valid.shape,np.nan);out[valid]=f[first[valid],rr[valid],cc[valid]];return out
def gradient_rmse(a,b):
    values=[]
    for axis in (0,1):
        da=np.diff(a,axis=axis);db=np.diff(b,axis=axis);ok=np.isfinite(da)&np.isfinite(db);values.append((da[ok]-db[ok])**2)
    return float(np.sqrt(np.mean(np.concatenate(values))))
for kind,metric,label in [("mlp",base_metric,"普通MLP"),("branch",improved_metric,"分支残差-空间约束网络")]:
    candidates=[]
    for seed in [261101,261102,261103,261104,261105]:
        p,hist=train_model(kind,metric,seed); pv,_=forward(kind,xs[val],p); cv=pv*ystd+ymean
        pred_fields=mean_delta+cv@modes; true_fields=D["delta_heads"][val][:,active]; vr=float(np.sqrt(np.mean((pred_fields-true_fields)**2)))
        candidates.append((vr,p,hist,seed))
    candidates.sort(key=lambda z:z[0]);selected=candidates[:1] if kind=="mlp" else candidates[:3]
    p=selected[0][1];hist=selected[0][2];seed=selected[0][3];models[kind]=[z[1] for z in selected]
    pp=np.mean([forward(kind,xs,z[1])[0] for z in selected],axis=0);coeff=pp*ystd+ymean
    delta_pred=mean_delta+coeff@modes
    for split_name, split_mask in (("train",train),("validation",val),("test",test)):
      for i in np.where(split_mask)[0]:
        truth=D["delta_heads"][i][active];err=delta_pred[i]-truth
        rows.append({"model":label,"split":split_name,"case":cases[i],"rmse_m":np.sqrt(np.mean(err*err)),"mae_m":np.mean(np.abs(err)),
                     "aoi_rmse_m":np.sqrt(np.mean(err[aoi3[active]]**2)),
                     "top_gradient_rmse_m_per_cell":gradient_rmse(top_map(delta_pred[i]),top_map(truth)),
                     "max_abs_m":np.max(np.abs(err))})
    save={"kind":np.array(kind),"x_mean":xmean,"x_std":xstd,"y_mean":ymean,"y_std":ystd,"seed":np.array(seed),"ensemble_count":np.array(len(selected))}
    for member,z in enumerate(selected):
      for i,q in enumerate(z[1]):save[f"param_{member}_{i}"]=q
    np.savez_compressed(OUT/f"{kind}_model.npz",**save)
with (OUT/"test_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary={}
for label in ["普通MLP","分支残差-空间约束网络"]:
    z=[r for r in rows if r["model"]==label];summary[label]={}
    for split_name in ("train","validation","test"):
      q=[r for r in z if r["split"]==split_name];summary[label][split_name]={"mean_rmse_m":float(np.mean([r["rmse_m"] for r in q])),"max_rmse_m":float(np.max([r["rmse_m"] for r in q])),"mean_mae_m":float(np.mean([r["mae_m"] for r in q])),
       "mean_aoi_rmse_m":float(np.mean([r["aoi_rmse_m"] for r in q])),"mean_top_gradient_rmse_m_per_cell":float(np.mean([r["top_gradient_rmse_m_per_cell"] for r in q])),"max_abs_m":float(np.max([r["max_abs_m"] for r in q]))}
summary["rmse_improvement_percent"]=100*(1-summary["分支残差-空间约束网络"]["test"]["mean_rmse_m"]/summary["普通MLP"]["test"]["mean_rmse_m"])
summary["aoi_rmse_improvement_percent"]=100*(1-summary["分支残差-空间约束网络"]["test"]["mean_aoi_rmse_m"]/summary["普通MLP"]["test"]["mean_aoi_rmse_m"])
summary["gradient_rmse_improvement_percent"]=100*(1-summary["分支残差-空间约束网络"]["test"]["mean_top_gradient_rmse_m_per_cell"]/summary["普通MLP"]["test"]["mean_top_gradient_rmse_m_per_cell"])
(OUT/"network_comparison_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(summary,ensure_ascii=False,indent=2))
