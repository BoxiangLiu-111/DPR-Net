"""Replay historical inference on input-only RGB; no GT is loaded here."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'metrics'))
from run_generalization import digest,stamp

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None: raise ImportError(path)
    mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod)
    return mod

def load_file(path):
    import torch
    try: return torch.load(path,map_location='cpu',weights_only=False)
    except TypeError: return torch.load(path,map_location='cpu')

def get_state(raw):
    import torch
    for key in ('params_ema','params','state_dict','model','net'):
        if isinstance(raw,dict) and isinstance(raw.get(key),dict): return raw[key]
    if isinstance(raw,dict) and raw and all(torch.is_tensor(x) for x in raw.values()): return raw
    raise ValueError('Unknown checkpoint container')

def restore_factory(method,info,work):
    import numpy as np
    import torch
    import yaml
    import cv2
    from PIL import Image
    root=Path(info['root']); weight=Path(info['weight']); device=torch.device('cuda:0')
    sys.path.insert(0,str(root)); os.chdir(root)
    raw=load_file(weight)
    if method in ('AirNet','AOD-Net'):
        c=raw.get('config')
        if not isinstance(c,dict) or c.get('model')!=method:
            raise ValueError(f'{method}: checkpoint must contain its original training/inference config')
        inference=c['inference']
        if (int(inference['tile']),int(inference['overlap']))!=(1024,128):
            raise ValueError(f'Unexpected historical tiling: {inference}')
        comp=module('historical_comparison',root/'water_air_500e/comparison.py')
        model=comp.load_model(c)
        model.load_state_dict(comp.state(raw),strict=True)
        model.eval().to(device)
        backend=comp.operator_backend(c)
        stamp(f'{method}: original infer_tiled, settings={inference}, backend={backend}, epoch={raw.get("epoch")}, val_best={raw.get("best_psnr")}')
        def restore(rgb):
            return cv2.cvtColor(comp.infer_tiled(model,cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),device,
                int(inference['tile']),int(inference['overlap']),bool(inference['amp'])),cv2.COLOR_BGR2RGB)
        return restore,{'inference':inference,'backend':backend,'epoch':raw.get('epoch'),'best_psnr':raw.get('best_psnr')}
    if method=='NAFNet':
        # Import archived architecture directly in an isolated package namespace;
        # utility logger shim avoids importing unrelated BasicSR training registries.
        import types,logging
        for package,folder in [('basicsr',root/'basicsr'),('basicsr.models',root/'basicsr/models'),
                               ('basicsr.models.archs',root/'basicsr/models/archs')]:
            pkg=types.ModuleType(package); pkg.__path__=[str(folder)]; sys.modules[package]=pkg
        util=types.ModuleType('basicsr.utils'); util.get_root_logger=lambda *a,**k:logging.getLogger('NAFNet')
        sys.modules['basicsr.utils']=util
        architecture=module('basicsr.models.archs.NAFNet_arch',root/'basicsr/models/archs/NAFNet_arch.py')
        model=architecture.NAFNet(img_channel=3,width=32,enc_blk_nums=[2,2,4,8],middle_blk_num=12,dec_blk_nums=[2,2,2,2])
        common=module('naf_original_common',HERE/'historical/test_common_10scenes.py')
        state,key=common.extract_state_dict(raw)
        model.load_state_dict(common.strip_prefixes(state),strict=True); model.eval().to(device)
        stamp(f'NAFNet: net_g_9600; original whole-image FP16 inference, state={key}; no tiled fallback')
        def restore(rgb):
            bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            x=common.bgr_to_rgb_tensor(bgr).unsqueeze(0)
            x,h,w=common.pad_tensor_reflect(x,16); x=x.to(device)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                pred=model(x)
                if isinstance(pred,(list,tuple)): pred=pred[-1]
            return cv2.cvtColor(common.tensor_to_bgr_uint8(pred[0,:,:h,:w]),cv2.COLOR_BGR2RGB)
        return restore,{'inference':'whole-image CUDA AMP FP16; pad16; original round-to-uint8',
                        'architecture_sha256':digest(root/'basicsr/models/archs/NAFNet_arch.py'),
                        'historical_script_sha256':digest(HERE/'historical/test_NAFNet_newdatasets.py')}
    if method=='Ours':
        config=yaml.safe_load((root/'global_curve_newdatasets.yml').read_text(encoding='utf-8-sig'))
        from photometric.model import GlobalCurveNet
        from photometric.curve import apply_curve_numpy
        c=config['model']; model=GlobalCurveNet(channels=tuple(c['channels']),curve_nodes=int(c['curve_nodes']),max_curve_delta=float(c['max_curve_delta']))
        model.load_state_dict(raw['model'],strict=True); model.eval().to(device)
        size=(int(config['data']['val_predict_width']),int(config['data']['val_predict_height']))
        baseline=work/'restored/NAFNet'
        stamp(f'Ours: best_fullres epoch={raw.get("epoch")}; predictor={size}; baseline=NAFNet net_g_9600')
        def restore(rgb):
            # Caller supplies the saved NAFNet PNG, exactly as the original test.
            im=Image.fromarray(rgb).resize(size,Image.Resampling.LANCZOS)
            x=torch.from_numpy((np.asarray(im,dtype=np.float32)/255).transpose(2,0,1).copy())[None].to(device)
            with torch.inference_mode(): knots=model.predict_knots(x)[0].float().cpu().numpy()
            return apply_curve_numpy(rgb,knots)
        return restore,{'config':config['model'],'predict_size':size,'epoch':raw.get('epoch'),
                        'baseline_weight_sha256':digest(Path(json.loads((work/'run_plan.json').read_text())['sources']['NAFNet']['weight']))}
    if method=='TurbulentWater':
        from types import SimpleNamespace
        sys.path.insert(0,str(root/'water_air_500e/legacy_test_code'))
        import networks
        common=module('turb_original_common',root/'water_air_500e/legacy_test_code/test_common_10scenes.py')
        args=SimpleNamespace(weight_X_L1=1.,weight_Y_L1=1.,weight_Z_L1=1.,weight_Y_VGG=0.,
            weight_Z_VGG=0.,weight_Z_Adv=0.,freeze_cc_net=False,freeze_warp_net=False,
            warp_net=True,color_net=True,warp_net_downsample=3,color_net_downsample=3,
            color_net_skip=True,dim=32,n_res=8,norm='gn',denormalize=False)
        model=networks.Model(args)
        state,key=common.extract_state_dict(raw)
        status=model.load_state_dict(common.strip_prefixes(state),strict=False)
        critical=[k for k in status.missing_keys if k.startswith(('cc_net.','warp_net.','color_net.'))]
        if critical: raise RuntimeError(f'Missing restoration parameters: {critical}')
        model.eval().to(device)
        cfg=yaml.safe_load((root/'options/TurbulentWater-water-air-766.yml').read_text(encoding='utf-8-sig'))
        val=cfg['validation']
        if (int(val['tile_size']),int(val['tile_overlap']))!=(1024,128): raise ValueError(val)
        helpers=module('historical_training_helpers',root/'train_underwater_500e.py')
        # Fix the tile to its historical configured size. OOM must be reported,
        # rather than silently changing the inference protocol for this dataset.
        stamp(f'TurbulentWater: original tiled_restore_once; tile1024 overlap128 amp={val.get("use_amp",True)}; state={key}')
        def restore(rgb):
            output=helpers.tiled_restore_once(model,rgb.astype(np.float32)/255,device,
                int(val['tile_size']),int(val['tile_overlap']),bool(val.get('use_amp',True)))
            return np.rint(np.clip(output,0,1)*255).astype(np.uint8)
        return restore,{'validation':val,'tile_fallback':'disabled; OOM is fatal',
                        'ignored_training_keys':list(status.unexpected_keys)}
    raise ValueError(method)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--plan',required=True,type=Path)
    p.add_argument('--method',required=True); p.add_argument('--first-only',action='store_true')
    args=p.parse_args(); plan=json.loads(args.plan.read_text(encoding='utf-8')); method=args.method
    work=Path(plan['work']); info=plan['sources'][method]
    import numpy as np
    from PIL import Image
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.manual_seed(42); torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    src=Path(plan['dataset_root'])/'input'
    if method=='Ours': src=work/'restored/NAFNet'
    names=[f'{n:03d}.png' for n in range(24)]
    if args.first_only: names=names[:1]
    output=work/'restored'/method; output.mkdir(parents=True,exist_ok=True)
    restore,details=restore_factory(method,info,work)
    source_root=Path(info['root'])
    protocol={'method':method,'selected_weight':info['weight'],'weight_sha256':digest(info['weight']),
              'worker_sha256':digest(__file__),'details':details,
              'sources':{str(p.relative_to(source_root)):digest(p) for p in source_root.rglob('*.py') if '__pycache__' not in p.parts},
              'torch':torch.__version__,'torchvision':__import__('torchvision').__version__,
              'cuda':torch.version.cuda,'input_hashes':{n:digest(src/n) for n in names}}
    # A full run has a different input inventory from the first-image smoke run.
    state=output/('smoke_protocol.json' if args.first_only else 'inference_protocol.json')
    canonical=json.loads(json.dumps(protocol))
    if state.exists() and json.loads(state.read_text())!=canonical:
        raise RuntimeError(f'Protocol changed: {state}; use a new work directory')
    state.write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    start=time.monotonic(); computed=0
    with torch.inference_mode():
        for i,name in enumerate(names,1):
            target=output/name; record=output/(name+'.json')
            signature={'input':digest(src/name),'weight':protocol['weight_sha256'],
                       'worker':protocol['worker_sha256'],'details':json.loads(json.dumps(details))}
            if target.exists() and record.exists():
                previous=json.loads(record.read_text())
                if previous['signature']!=signature or previous['sha256']!=digest(target):
                    raise RuntimeError(f'Existing output does not match current protocol: {target}')
                stamp(f'{method} [{i}/{len(names)}] CACHED {name}'); continue
            if target.exists(): raise RuntimeError(f'Untracked output exists: {target}')
            begin=time.monotonic()
            with Image.open(src/name) as im:
                if im.mode!='RGB' or im.size!=(3840,2880): raise ValueError(src/name)
                rgb=np.array(im)
            pred=restore(rgb)
            if not isinstance(pred,np.ndarray) or pred.dtype!=np.uint8 or pred.shape!=rgb.shape:
                raise ValueError(f'Invalid output for {method}/{name}')
            temporary=output/(name+'.tmp.png'); Image.fromarray(pred).save(temporary,format='PNG'); os.replace(temporary,target)
            record.write_text(json.dumps({'signature':signature,'sha256':digest(target)}))
            computed+=1; elapsed=time.monotonic()-start
            eta=(len(names)-i)*elapsed/computed
            stamp(f'{method} [{i}/{len(names)}] SAVED {name}; seconds={time.monotonic()-begin:.1f}; ETA={eta/60:.1f} min')
    if not args.first_only:
        if {p.name for p in output.glob('*.png')}!=set(names): raise RuntimeError('Unexpected saved image inventory')
        (output/'RESTORATION_COMPLETED.json').write_text(json.dumps({'method':method,'images':24}))
    stamp(f'{method}: {"FIRST IMAGE PASSED" if args.first_only else "24 IMAGES COMPLETE"}')

if __name__=='__main__': main()
