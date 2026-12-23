
from pathlib import Path
import csv,json,numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;OUT=ROOT/"outputs"
traditional=json.loads((OUT/"traditional_ml_summary.json").read_text(encoding="utf-8"));neural=json.loads((OUT/"network_comparison_summary.json").read_text(encoding="utf-8"))
sources=[("随机森林",traditional["随机森林"]),("梯度提升树",traditional["梯度提升树"]),("RBF-LS-SVR",traditional["RBF-LS-SVR"]),("轻量1D-CNN",traditional["轻量1D-CNN"]),("普通MLP",neural["普通MLP"]),("本文方法",neural["分支残差-空间约束网络"])]
rows=[]
for name,d in sources:
 for split in ("train","validation","test"):
  s=d[split];rows.append({"model":name,"split":split,"mean_rmse_m":s["mean_rmse_m"],"max_rmse_m":s["max_rmse_m"],"mean_mae_m":s["mean_mae_m"],"mean_aoi_rmse_m":s.get("mean_aoi_rmse_m",np.nan),"mean_top_gradient_rmse_m_per_cell":s.get("mean_top_gradient_rmse_m_per_cell",np.nan)})
with (OUT/"all_methods_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
test={r["model"]:r for r in rows if r["split"]=="test"};main=test["本文方法"]
gains={k:100*(1-main["mean_rmse_m"]/v["mean_rmse_m"]) for k,v in test.items() if k!="本文方法"}
report={"proposed_test_rmse_m":main["mean_rmse_m"],"proposed_test_aoi_rmse_m":main["mean_aoi_rmse_m"],"rmse_reduction_vs_each_baseline_percent":gains,"validation_to_test_rmse_change_m":main["mean_rmse_m"]-[r for r in rows if r["model"]=="本文方法" and r["split"]=="validation"][0]["mean_rmse_m"]}
(OUT/"final_comparison_summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":9})
names=[x[0] for x in sources];colors=["#8DA0CB","#66C2A5","#FC8D62","#E78AC3","#A6D854","#1F78B4"]
fig,ax=plt.subplots(1,2,figsize=(8.0,3.2))
ax[0].barh(names,[test[n]["mean_rmse_m"] for n in names],color=colors);ax[0].invert_yaxis();ax[0].set_xlabel("独立测试集全域RMSE/m");ax[0].grid(axis="x",alpha=.25)
ax[1].barh(names,[test[n]["mean_aoi_rmse_m"] for n in names],color=colors);ax[1].invert_yaxis();ax[1].set_xlabel("独立测试集AOI RMSE/m");ax[1].grid(axis="x",alpha=.25)
fig.tight_layout();fig.savefig(OUT/"all_methods_test_comparison.png",dpi=300);plt.close(fig)
print(json.dumps(report,ensure_ascii=False,indent=2))
