"""Paper parameter count and full-resolution inference latency only."""
import argparse
import csv
import json
from pathlib import Path
import random
import time
import numpy as np
from PIL import Image
import torch
from adapters import Pipeline


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(Path(__file__).with_name('config.json')))
    p.add_argument('--output',required=True);p.add_argument('--methods',nargs='+',default=['NAFNet','Ours'])
    a=p.parse_args();cfg=json.loads(Path(a.config).read_text(encoding='utf-8-sig'))
    output=Path(a.output)
    if output.exists() and any(output.iterdir()):raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=True)
    manifest=Path(__file__).resolve().parents[1]/'07_test_manifest/test_images_240.csv'
    with manifest.open(encoding='utf-8-sig',newline='') as f:names=[r['ImageName'] for r in csv.DictReader(f)]
    if len(names)!=240 or len(set(names))!=240:raise ValueError('Expected 240 images')
    settings=cfg['settings'];device=torch.device(settings['device'])
    torch.set_num_threads(settings['cpu_threads'])
    def synchronize():
        if device.type=='cuda':torch.cuda.synchronize(device)
    def read(name):
        with Image.open(Path(cfg['dataset']['input_dir'])/name) as im:return np.array(im.convert('RGB'))
    summary=[]
    for method in a.methods:
        pipeline=Pipeline(method,cfg['models'][method],settings,device)
        image=read(names[0])
        for _ in range(settings['warmup']):pipeline.restore(image)
        synchronize();rows=[]
        for repeat in range(settings['repeats']):
            order=list(names);random.Random(settings['seed']+repeat).shuffle(order)
            for name in order:
                image=read(name);synchronize();start=time.perf_counter_ns()
                result=pipeline.restore(image);synchronize()
                rows.append({'image_name':name,'repeat':repeat,'runtime_ms':(time.perf_counter_ns()-start)/1e6})
                if result.shape!=image.shape:raise ValueError('Output shape mismatch')
        per_image=[np.mean([r['runtime_ms'] for r in rows if r['image_name']==name]) for name in names]
        summary.append({'method':method,'parameters':pipeline.parameters(),'parameters_million':pipeline.parameters()/1e6,'seconds_per_image':float(np.mean(per_image))/1000})
        with (output/(method+'_latency.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        del pipeline
        if device.type=='cuda':torch.cuda.empty_cache()
    with (output/'paper_complexity.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
