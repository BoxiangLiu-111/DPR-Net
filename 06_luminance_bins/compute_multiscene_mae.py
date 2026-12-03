from pathlib import Path
import hashlib, json, sys
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('E:/underwater_to_air/outputs')
OUT = ROOT / 'multiscene_luminance_MAE_20261202'
OUT.mkdir(exist_ok=True)
SCENES = {'S03': range(100,155), 'S14': range(699,780), 'S17': range(888,951), 'S20': range(1097,1116), 'S21': range(1116,1138)}
src = pd.read_csv(ROOT/'S21_luminance_error_20261110/multimodel/source_sha256.csv')
dirs = {r.model: Path(r.path).parent for r in src[src.image_id=='1116.png'].itertuples()}
models = [m for m in dirs if m != 'GT']
expected = [(s,f'{i:04d}.png',m,p/f'{i:04d}.png') for s,ids in SCENES.items() for i in ids for m,p in dirs.items()]
missing = [str(p) for _,_,_,p in expected if not p.is_file()]
if missing:
    (OUT/'missing_files.json').write_text(json.dumps(missing,ensure_ascii=False,indent=2),encoding='utf-8')
    raise RuntimeError(f'{len(missing)} missing files; see missing_files.json')
print(f'Preflight OK: {len(expected)} files, 240 matched samples, 6 result groups plus GT',flush=True)
old = pd.read_csv(ROOT/'CGPCM_photometric_20261023/bins_per_image.csv')
old = old[old.n_bins==10].set_index(['scene','image_id','bin'])
rows, sources, checks = [], [], []
for scene, ids in SCENES.items():
    for i in ids:
        name=f'{i:04d}.png'
        def read(model):
            p=dirs[model]/name
            raw=p.read_bytes()
            sources.append(dict(scene=scene,image_id=name,model=model,path=str(p),sha256=hashlib.sha256(raw).hexdigest()))
            im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if im is None: raise RuntimeError(str(p))
            return im
        def lum(im):
            a=im.astype(np.float32)/255.
            return .299*a[...,2]+.587*a[...,1]+.114*a[...,0]
        gt=read('GT'); gy=lum(gt)
        idx=np.minimum((gy*10).astype(np.int32),9).ravel()
        counts=np.bincount(idx,minlength=10)
        for model in models:
            im=read(model)
            if im.shape!=gt.shape: raise RuntimeError(f'Shape mismatch: {scene} {name} {model}')
            sums=np.bincount(idx,weights=np.abs(lum(im)-gy).ravel(),minlength=10)
            for b in range(10):
                value=sums[b]/counts[b] if counts[b] else np.nan
                rows.append(dict(scene=scene,image_id=name,bin=b,left=b/10,right=(b+1)/10,model=model,n_pixels=int(counts[b]),mae=value))
                if model in ('NAFNet','DPR-Net (Ours)'):
                    ref=old.loc[(scene,name,b)]
                    assert int(ref['count'])==counts[b], (scene,name,b,'pixel count')
                    col='sum_abs_N' if model=='NAFNet' else 'sum_abs_C'
                    err=abs(value-ref[col]/counts[b]) if counts[b] else 0.
                    checks.append(err)
                    assert err<1e-6,(scene,name,b,model,err)
        del gt, gy, idx, im
        if i==min(ids) or (i-min(ids)+1)%10==0: print(scene,name,flush=True)
    df=pd.DataFrame([r for r in rows if r['scene']==scene])
    df.to_csv(OUT/f'{scene}_per_image_bin_mae.csv',index=False)
    print(f'{scene} completed ({len(ids)} images)',flush=True)
df=pd.DataFrame(rows)
df.to_csv(OUT/'per_image_bin_mae_all_scenes.csv',index=False)
pd.DataFrame(sources).to_csv(OUT/'source_sha256.csv',index=False,encoding='utf-8-sig')
summary=df.groupby(['scene','model','bin','left','right'],as_index=False).agg(n_images=('mae','count'),n_pixels=('n_pixels','sum'),mean=('mae','mean'),sd=('mae','std'))
summary.to_csv(OUT/'summary_mean_sd_all_scenes.csv',index=False)
s21=pd.read_csv(ROOT/'S21_luminance_error_20261110/multimodel/summary_mean_sd.csv')
merged=summary[summary.scene=='S21'].merge(s21,on=['model','bin'],suffixes=('_new','_old'))
diff=(merged.mean_new-merged.mean_old).abs().max()
assert diff<1e-6,diff
styles=[('#777777','^'),('#9467bd','D'),('#009e73','^'),('#cc79a7','s'),('#0072b2','o'),('#d55e00','s')]
plt.rcParams.update({'font.family':'Times New Roman','font.size':12,'pdf.fonttype':42,'svg.fonttype':'none','xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True})
coverage=[]
for scene,ids in SCENES.items():
    s=summary[summary.scene==scene]
    s.to_csv(OUT/f'{scene}_summary_mean_sd.csv',index=False)
    count=s[s.model=='Turbid Input'].sort_values('bin')
    frac=count.loc[count.left>=.4,'n_pixels'].sum()/count.n_pixels.sum()*100
    coverage.append(dict(scene=scene,n_images=len(ids),pixels_above_0_4_percent=frac))
    fig,ax=plt.subplots(figsize=(11,7.8))
    fig.subplots_adjust(left=.11,right=.97,top=.92,bottom=.29)
    ax.axvspan(.4,1,color='#fbf6e8',zorder=0)
    ax.axhline(0,color='#808890',ls='--',label='GT (ideal reference)')
    inset=ax.inset_axes([.07,.53,.40,.40])
    for model,(color,marker) in zip(models,styles):
        t=s[s.model==model].sort_values('bin')
        x=(t.left+t.right)/2
        for axis in (ax,inset):
            mask = t.left < .4 if axis is inset else np.ones(len(t), dtype=bool)
            axis.errorbar(x[mask],t['mean'][mask],yerr=t.sd[mask],color=color,marker=marker,mfc='white',ms=5,lw=1.4,elinewidth=.8,capsize=2,label=model)
    ax.set(xlim=(0,1),ylim=(-.005,.75),xlabel='GT luminance',ylabel='Luminance MAE',title=f'Scene {scene} (n = {len(ids)})')
    ax.set_xticks(np.arange(0,1.01,.1))
    ax.text(.64,.96,f'GT pixels in [0.4, 1]: {frac:.4f}%',transform=ax.transAxes,ha='center',va='top',fontsize=11,color='#6b5730')
    inset.set(xlim=(0,.4),ylim=(0,.27),title='Low luminance [0, 0.4): enlarged')
    inset.tick_params(labelsize=9); inset.title.set_fontsize(10)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=4,frameon=False,fontsize=10)
    fig.text(.11,.055,'Points: equal-weight mean of per-image bin MAE; bars: ±1 sample SD.\nBT.601 on RGB/255; common GT bins; empty bins retained as gaps.\nAdjacent frames may be correlated; SD describes frame variation, not statistical significance.',fontsize=10)
    for ext in ('png','pdf','svg'): fig.savefig(OUT/f'{scene}_multimodel_luminance_MAE.{ext}',dpi=400,facecolor='white')
    plt.close(fig)
pd.DataFrame(coverage).to_csv(OUT/'scene_coverage.csv',index=False)
report=dict(samples=240,source_files=len(sources),models=models,scenes={k:len(v) for k,v in SCENES.items()},max_baseline_MAE_difference=float(max(checks)),max_S21_mean_difference=float(diff),status='passed')
(OUT/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False),flush=True)
