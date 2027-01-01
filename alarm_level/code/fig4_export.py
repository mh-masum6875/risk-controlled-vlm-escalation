import pandas as pd, numpy as np, json
from PIL import Image, ImageDraw
import os; ROOT=os.environ.get("RCC_ROOT","."); R=f"{ROOT}/outputs"; O=f"{ROOT}/certify/fig4"; os.makedirs(O, exist_ok=True)
c=pd.read_parquet(f"{R}/candidates/dfire/yolo26s/candidates.parquet")
f=pd.read_parquet(f"{R}/candidates/dfire/yolo26s/frames.parquet")
s=pd.read_parquet(f"{R}/vlm_scores/dfire/yolo26s/qwen3vl-4b/crop/scores.parquet")
c=c.merge(s[["cand_id","p_yes"]],on="cand_id")
top=c.sort_values("score",ascending=False).groupby("frame_idx").head(1).merge(f[["frame_idx","image","n_gt","width","height"]],on="frame_idx")
neg=top[top.n_gt==0]; pos=top[(top.n_gt>0)&top.is_true]
print("neg",len(neg),"pos",len(pos))
picks={}
a=neg[neg.score>=0.6]; picks["a_fa_rejected"]=a.sort_values("p_yes").iloc[0]
picks["b_fa_accepted"]=neg.sort_values("p_yes").iloc[-1]
b=pos[pos.score<0.3]; picks["c_weak_hazard_confirmed"]=b.sort_values("p_yes").iloc[-1]
picks["d_hazard_rejected"]=pos.sort_values("p_yes").iloc[0]
rows=[]
for k,r in picks.items():
    im=Image.open(r.image).convert("RGB"); W,H=im.size
    cx,cy=(r.x1+r.x2)/2,(r.y1+r.y2)/2; w=max(r.x2-r.x1,32)*2.0; h=max(r.y2-r.y1,32)*2.0; sd=max(w,h)
    L=int(max(0,cx-sd/2)); T=int(max(0,cy-sd/2)); Rr=int(min(W,cx+sd/2)); B=int(min(H,cy+sd/2))
    cr=im.crop((L,T,Rr,B)); sc=448/max(cr.size); cr=cr.resize((round(cr.size[0]*sc),round(cr.size[1]*sc)),Image.LANCZOS)
    cr.save(f"{O}/{k}.png")
    rows.append(dict(key=k,frame=r.frame_id,cls=int(r.cls),score=float(r.score),p_yes=float(r.p_yes),n_gt=int(r.n_gt),is_true=bool(r.is_true),bx1=(r.x1-L)*sc,by1=(r.y1-T)*sc,bx2=(r.x2-L)*sc,by2=(r.y2-T)*sc))
pd.DataFrame(rows).to_csv(f"{O}/fig4_meta.csv",index=False); print(pd.DataFrame(rows).to_string())
