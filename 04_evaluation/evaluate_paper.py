"""Saved PNG evaluation for Tables 1–3, with scene mean and sample SD."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import torch
import paper_metrics as metrics


def evaluate(config):
    cfg=json.loads(Path(config).read_text(encoding='utf-8-sig'))
    profile=cfg.get('profile','main')
    keys=metrics.ABLATION if profile=='ablation' else metrics.MAIN
    scenes={}
    if cfg.get('outdoor'):
        scenes={f'{i:03d}.png': 'Scene1' if i<12 else 'Scene2' for i in range(24)}
    else:
        manifest=Path(__file__).resolve().parents[1]/'07_test_manifest/test_images_240.csv'
        with manifest.open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        scenes={r['ImageName']:r['Scene'] for r in rows}
        if len(rows)!=240 or len(scenes)!=240:raise ValueError('Expected 240 unique images')
    device=torch.device(cfg.get('device','cuda:0'))
    perceptual=metrics.lpips.LPIPS(net='alex',version='0.1',verbose=False).to(device).eval() if 'lpips' in keys else None
    output=Path(cfg['output_dir'])
    if output.exists() and any(output.iterdir()):raise FileExistsError(output)
    all_rows=[];scene_rows=[];summary=[]
    for method,folder in cfg['methods'].items():
        records=[]
        for name,scene in sorted(scenes.items()):
            pred=metrics.read_color_image(Path(folder)/name)
            gt=metrics.read_color_image(Path(cfg['gt_dir'])/name)
            if pred.shape!=gt.shape:raise ValueError(f'{method}: shape mismatch {name}')
            row={'method':method,'image_name':name,'scene':scene,**metrics.score(pred,gt,perceptual,device,keys)}
            records.append(row);all_rows.append(row)
        means=[]
        for scene in sorted(set(scenes.values())):
            group=[r for r in records if r['scene']==scene]
            row={'method':method,'scene':scene,'count':len(group),**{k:statistics.mean(r[k] for r in group) for k in keys}}
            means.append(row);scene_rows.append(row)
        row={'method':method}
        for k in keys:
            row[k+'_mean']=statistics.mean(r[k] for r in means)
            row[k+'_sample_sd']=statistics.stdev(r[k] for r in means)
        summary.append(row)
    output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('per_image',all_rows),('per_scene',scene_rows),('table_mean_sd',summary)]:
        with (output/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    evaluate(p.parse_args().config)
