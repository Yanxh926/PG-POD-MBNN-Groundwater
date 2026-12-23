
import argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent; OUT=ROOT/"outputs"

def forward(x,p):
    hr=np.tanh(x[:,:2]@p[0]+p[1]);hv=np.tanh(x[:,2:4]@p[2]+p[3]);hw=np.tanh(x[:,4:]@p[4]+p[5])
    h=np.tanh(np.concatenate([hr,hv,hw],1)@p[6]+p[7]);d=np.tanh(h@p[8]+p[9]);h2=h+0.5*d
    return h2@p[10]+p[11]+x@p[12]

ap=argparse.ArgumentParser()
ap.add_argument("--recharge",type=float,required=True);ap.add_argument("--recharge-pattern",type=float,required=True)
ap.add_argument("--river-west",type=float,required=True);ap.add_argument("--river-east",type=float,required=True)
ap.add_argument("--q1",type=float,required=True);ap.add_argument("--q2",type=float,required=True);ap.add_argument("--q3",type=float,required=True)
ap.add_argument("--output",type=Path,default=ROOT/"predicted_head_field.npz");a=ap.parse_args()
m=np.load(OUT/"branch_model.npz");count=int(m["ensemble_count"]);members=[[m[f"param_{j}_{i}"] for i in range(13)] for j in range(count)];pod=np.load(OUT/"pod_model.npz")
x=np.array([[a.recharge,a.recharge_pattern,a.river_west,a.river_east,a.q1,a.q2,a.q3]])
xs=(x-m["x_mean"])/m["x_std"];coeff=np.mean([forward(xs,p) for p in members],axis=0)*m["y_std"]+m["y_mean"]
delta=pod["mean_delta_active"].astype(float)+coeff[0]@pod["modes"].astype(float)
head=pod["baseline_head"].astype(float);mask=pod["active_mask"].astype(bool);head[mask]+=delta
np.savez_compressed(a.output,head=head.astype(np.float32),inputs=x[0].astype(np.float32),pod_coefficients=coeff[0].astype(np.float32))
print(f"Saved {a.output}; shape={head.shape}; finite={np.isfinite(head).sum()}")
