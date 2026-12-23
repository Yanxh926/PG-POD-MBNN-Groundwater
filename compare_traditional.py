
from pathlib import Path
import csv,json,numpy as np
ROOT=Path(__file__).resolve().parent;OUT=ROOT/"outputs";OUT.mkdir(exist_ok=True)
C=np.load(OUT/"pod_coefficients.npz");P=np.load(OUT/"pod_model.npz");D=np.load(r"D:\Project\c01_261030a_韶关东阳光地下水ML模拟\c04_多尺度复合工况\ml_dataset\multiscale_head_dataset.npz")
x=C["inputs"].astype(float);y=C["coefficients"].astype(float);groups=C["groups"].astype(str);cases=C["cases"].astype(str)
tr=groups=="train";va=groups=="validation";te=groups=="test";xm=x[tr].mean(0);xs0=x[tr].std(0);ym=y[tr].mean(0);ys0=y[tr].std(0);xn=(x-xm)/xs0;yn=(y-ym)/ys0
modes=P["modes"].astype(float);mean=P["mean_delta_active"].astype(float);active=P["active_mask"].astype(bool);truth=D["delta_heads"][:,active]
poly=np.loadtxt(r"D:\Project\c01_261030a_韶关东阳光地下水ML模拟\c04_多尺度复合工况\data\aoi_polygon.csv",delimiter=",",skiprows=1)
from matplotlib.path import Path as MplPath
rr,cc=np.indices(active.shape[1:]);xx=434715+30*cc;yy=2738942-30*rr;aoi2=MplPath(poly).contains_points(np.c_[xx.ravel(),yy.ravel()]).reshape(xx.shape);aoi_active=(active&aoi2[None])[active]
valid=active.any(0);first=np.argmax(active,axis=0)
def top_map(v):
 f=np.full(active.shape,np.nan);f[active]=v;o=np.full(valid.shape,np.nan);o[valid]=f[first[valid],rr[valid],cc[valid]];return o
def grad_rmse(a,b):
 z=[]
 for axis in (0,1):
  da=np.diff(a,axis=axis);db=np.diff(b,axis=axis);ok=np.isfinite(da)&np.isfinite(db);z.append((da[ok]-db[ok])**2)
 return float(np.sqrt(np.mean(np.concatenate(z))))

class Tree:
 def __init__(self,depth=6,minleaf=3,mtry=3,rng=None):self.depth=depth;self.minleaf=minleaf;self.mtry=mtry;self.rng=rng or np.random.default_rng()
 def fit(self,x,y):self.root=self._grow(x,y,0);return self
 def _grow(self,x,y,d):
  node={"v":y.mean(0)};n=len(x)
  if d>=self.depth or n<2*self.minleaf:return node
  best=None;features=self.rng.choice(x.shape[1],min(self.mtry,x.shape[1]),replace=False);parent=np.sum((y-y.mean(0))**2)
  for f in features:
   vals=np.unique(np.quantile(x[:,f],np.linspace(.1,.9,9)))
   for t in vals:
    left=x[:,f]<=t;nl=left.sum()
    if nl<self.minleaf or n-nl<self.minleaf:continue
    yl,yr=y[left],y[~left];score=np.sum((yl-yl.mean(0))**2)+np.sum((yr-yr.mean(0))**2)
    if best is None or score<best[0]:best=(score,f,float(t),left)
  if best is None or parent-best[0]<1e-10:return node
  _,f,t,left=best;node.update(f=f,t=t,l=self._grow(x[left],y[left],d+1),r=self._grow(x[~left],y[~left],d+1));return node
 def predict(self,x):
  out=[]
  for row in x:
   n=self.root
   while "f" in n:n=n["l"] if row[n["f"]]<=n["t"] else n["r"]
   out.append(n["v"])
  return np.asarray(out)

def forest_predict(depth,ntrees=160):
 rng=np.random.default_rng(261101);pred=np.zeros((len(xn),yn.shape[1]))
 for _ in range(ntrees):
  idx=rng.integers(0,tr.sum(),tr.sum());tree=Tree(depth,3,3,rng).fit(xn[tr][idx],yn[tr][idx]);pred+=tree.predict(xn)/ntrees
 return pred
def boost_predict(depth,lr,ntrees=260):
 rng=np.random.default_rng(261102);base=yn[tr].mean(0);pred=np.tile(base,(len(xn),1));ptr=np.tile(base,(tr.sum(),1))
 for _ in range(ntrees):
  idx=rng.choice(tr.sum(),int(.8*tr.sum()),replace=False);res=yn[tr]-ptr;tree=Tree(depth,4,7,rng).fit(xn[tr][idx],res[idx]);pred+=lr*tree.predict(xn);ptr+=lr*tree.predict(xn[tr])
 return pred
def lssvr_predict(gamma,lam):
 a=xn[tr];dist=((a[:,None,:]-a[None,:,:])**2).sum(2);k=np.exp(-gamma*dist);alpha=np.linalg.solve(k+lam*np.eye(len(a)),yn[tr])
 kt=np.exp(-gamma*((xn[:,None,:]-a[None,:,:])**2).sum(2));return kt@alpha

def cnn(seed=261103):
 rng=np.random.default_rng(seed);F=12;K=3;L=5;W=rng.normal(0,.25,(F,K));b=np.zeros(F);Wh=rng.normal(0,.15,(F*L,24));bh=np.zeros(24);Wo=rng.normal(0,.15,(24,yn.shape[1]));bo=np.zeros(yn.shape[1]);p=[W,b,Wh,bh,Wo,bo];m=[np.zeros_like(q) for q in p];v=[np.zeros_like(q) for q in p];best=[q.copy() for q in p];score=1e99;stale=0
 metric=np.diag(ys0*ys0)/active.sum()
 def fw(xx,p):
  z=np.stack([xx[:,j:j+K]@p[0].T+p[1] for j in range(L)],2);h=np.tanh(z);flat=h.reshape(len(xx),-1);hh=np.tanh(flat@p[2]+p[3]);return hh@p[4]+p[5],(xx,h,flat,hh)
 for ep in range(1,10001):
  pred,c=fw(xn[tr],p);diff=pred-yn[tr];delta=2*(diff@metric)/tr.sum();xx,h,flat,hh=c;g=[np.zeros_like(q) for q in p]
  g[4]=hh.T@delta;g[5]=delta.sum(0);dh=(delta@p[4].T)*(1-hh*hh);g[2]=flat.T@dh;g[3]=dh.sum(0);dz=(dh@p[2].T).reshape(h.shape)*(1-h*h)
  g[1]=dz.sum((0,2));g[0]=sum(dz[:,:,j].T@xx[:,j:j+K] for j in range(L))
  for i,gg in enumerate(g):m[i]=.9*m[i]+.1*gg;v[i]=.999*v[i]+.001*gg*gg;p[i]-=.006*(m[i]/(1-.9**ep))/(np.sqrt(v[i]/(1-.999**ep))+1e-8)
  if ep%20==0:
   pv,_=fw(xn[va],p);dv=pv-yn[va];s=float(np.mean(np.sum((dv@metric)*dv,1)))
   if s<score-1e-8:score=s;best=[q.copy() for q in p];stale=0
   else:stale+=20
   if stale>=1200:break
 return fw(xn,best)[0]

def val_rmse(pred):
 coeff=pred*ys0+ym;field=mean+coeff@modes;return float(np.sqrt(np.mean((field[va]-truth[va])**2)))
candidates={}
for depth in (4,6,8):
 p=forest_predict(depth);candidates[("随机森林",depth)]=(val_rmse(p),p)
for depth,lr in ((2,.03),(2,.06),(3,.03),(3,.06)):
 p=boost_predict(depth,lr);candidates[("梯度提升树",depth,lr)]=(val_rmse(p),p)
for gamma in (.03,.1,.3,1.0):
 for lam in (.01,.1,1.0):
  p=lssvr_predict(gamma,lam);candidates[("RBF-LS-SVR",gamma,lam)]=(val_rmse(p),p)
predictions={}
for name in ("随机森林","梯度提升树","RBF-LS-SVR"):
 key=min((k for k in candidates if k[0]==name),key=lambda k:candidates[k][0]);predictions[name]=(key,candidates[key][1])
predictions["轻量1D-CNN"]=(("轻量1D-CNN",),cnn())
rows=[];summary={}
for name,(settings,pred) in predictions.items():
 coeff=pred*ys0+ym;field=mean+coeff@modes
 for split,mask in (("train",tr),("validation",va),("test",te)):
  err=field[mask]-truth[mask];case_rmse=np.sqrt(np.mean(err*err,axis=1));case_mae=np.mean(np.abs(err),axis=1);aoi_rmse=np.sqrt(np.mean(err[:,aoi_active]**2,axis=1))
  gi=[grad_rmse(top_map(field[i]),top_map(truth[i])) for i in np.where(mask)[0]]
  item={"model":name,"split":split,"sample_count":int(mask.sum()),"mean_rmse_m":float(case_rmse.mean()),"max_rmse_m":float(case_rmse.max()),"mean_mae_m":float(case_mae.mean()),"mean_aoi_rmse_m":float(aoi_rmse.mean()),"mean_top_gradient_rmse_m_per_cell":float(np.mean(gi))};rows.append(item)
 summary[name]={"selected_hyperparameters":list(settings[1:]),**{r["split"]:{k:r[k] for k in ("mean_rmse_m","max_rmse_m","mean_mae_m","mean_aoi_rmse_m","mean_top_gradient_rmse_m_per_cell")} for r in rows if r["model"]==name}}
with (OUT/"traditional_ml_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/"traditional_ml_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(summary,ensure_ascii=False,indent=2))
