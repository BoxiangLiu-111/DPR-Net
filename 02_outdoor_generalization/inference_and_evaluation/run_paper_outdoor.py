import argparse, importlib.util, json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from restore_worker import restore_factory

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',default=str(Path(__file__).with_name('paper_plan.json')))
    p.add_argument('--method',required=True,choices=['NAFNet','Ours','AirNet','AOD-Net','TurbulentWater']);a=p.parse_args()
    cfg=json.loads(Path(a.plan).read_text(encoding='utf8'));work=Path(cfg['work']);work.mkdir(parents=True,exist_ok=True)
    (work/'run_plan.json').write_text(json.dumps(cfg),encoding='utf8')
    restore,details=restore_factory(a.method,cfg['sources'][a.method],work)
    folder=work/'restored'/a.method
    if folder.exists() and any(folder.iterdir()):raise FileExistsError(folder)
    folder.mkdir(parents=True,exist_ok=True)
    helper=None
    if a.method=='AirNet':
        path=Path(__file__).resolve().parents[1]/'airnet_brightness_normalization/run_airnet_brightness24.py'
        spec=importlib.util.spec_from_file_location('brightness_normalization',path);helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    with torch.inference_mode():
        for i in range(24):
            name=f'{i:03d}.png'
            with Image.open(Path(cfg['dataset_root'])/'input'/name) as im:rgb=np.array(im.convert('RGB'))
            if helper:
                rgb,record=helper.darken(rgb);pred=restore(rgb);pred,_=helper.match_mean(pred,record['original_mean_y'])
            else:pred=restore(rgb)
            Image.fromarray(pred).save(folder/name);print(a.method,name,flush=True)
    base=Path(__file__).resolve().parents[2]
    settings={'outdoor':True,'profile':'main','gt_dir':str(Path(cfg['dataset_root'])/'GT'),'methods':{a.method:str(folder)},'output_dir':str(work/'metrics'/a.method)}
    config=work/(a.method+'_evaluation.json');config.write_text(json.dumps(settings),encoding='utf8')
    subprocess.run([sys.executable,str(base/'04_evaluation/evaluate_paper.py'),'--config',str(config)],check=True)

if __name__=='__main__':main()
