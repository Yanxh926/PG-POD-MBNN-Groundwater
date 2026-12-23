
from pathlib import Path
import json, numpy as np
ROOT=Path(__file__).resolve().parent
DATA=Path(r"D:\Project\c01_261030a_韶关东阳光地下水ML模拟\c04_多尺度复合工况\ml_dataset\multiscale_head_dataset.npz")
OUT=ROOT/"outputs"; OUT.mkdir(parents=True,exist_ok=True)
d=np.load(DATA); delta=d["delta_heads"].astype(np.float64); mask=d["active_mask"].astype(bool)
groups=d["groups"].astype(str); cases=d["cases"].astype(str); inputs=d["inputs"].astype(np.float64)
fit=np.isin(groups,["baseline","train","extreme"]); fields=delta[:,mask]
mean=fields[fit].mean(0); centered=fields-mean
_,s,vt=np.linalg.svd(centered[fit],full_matrices=False); energy=np.cumsum(s*s)/np.sum(s*s)
n=min(int(np.searchsorted(energy,0.99999)+1),40); modes=vt[:n]; coeff=centered@modes.T
recon=mean+coeff@modes; rmse=np.sqrt(np.mean((recon-fields)**2,axis=1))
np.savez_compressed(OUT/"pod_model.npz",modes=modes.astype(np.float32),mean_delta_active=mean.astype(np.float32),
 baseline_head=d["baseline_head"],active_mask=mask,selected_mode_count=np.array(n),singular_values=s.astype(np.float32))
np.savez_compressed(OUT/"pod_coefficients.npz",inputs=inputs,coefficients=coeff.astype(np.float32),cases=cases,groups=groups)
summary={"modes":n,"energy":float(energy[n-1]),"active_cells":int(mask.sum()),
 "fit_samples":int(fit.sum()),"validation_samples":int(np.sum(groups=="validation")),"test_samples":int(np.sum(groups=="test")),
 "fit_mean_rmse_m":float(rmse[fit].mean()),"validation_mean_rmse_m":float(rmse[groups=="validation"].mean()),
 "test_mean_rmse_m":float(rmse[groups=="test"].mean()),"test_max_rmse_m":float(rmse[groups=="test"].max())}
(OUT/"pod_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(summary,ensure_ascii=False,indent=2))
