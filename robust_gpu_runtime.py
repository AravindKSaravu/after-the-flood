"""Isolated project environment and allocated-GPU checks; no historical writes."""
import argparse,gc,json,os,site,subprocess,sys
from pathlib import Path
from matched_runtime import require_capacity

ROOT=Path(__file__).resolve().parent


def prepare():
    job=os.environ['SLURM_JOB_ID'];assert job.isdigit()
    require_capacity(ROOT,3*1024**3)
    target=ROOT/'work/robust_roads/runtime-env'/job
    if target.exists():assert (target/'.robust-owned').read_text()==job
    else:
        target.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(target)],check=True)
        (target/'.robust-owned').write_text(job)
        inherited=[p for p in sys.path if p and 'site-packages' in p and Path(p).is_dir()]
        python=target/'bin/python'
        purelib=subprocess.check_output([str(python),'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],text=True).strip()
        (Path(purelib)/'rutgers_shared_packages.pth').write_text(''.join(f'import site; site.addsitedir({p!r})\n' for p in inherited))
    print(str(target),flush=True)


def preflight():
    import torch,torchvision
    from robust_model import ReviewedRoadPixels,FAMILIES
    from robust_ai_labels_v3 import verify
    from matched_common import read,save
    assert torch.cuda.is_available(),'No allocated CUDA GPU available'
    supported=(torch.__version__.startswith('2.10.') and torchvision.__version__.startswith('0.25.')) or (torch.__version__.startswith('2.13.') and torchvision.__version__.startswith('0.28.'))
    assert supported,('Unregistered torch/torchvision pair; inspect before fitting',torch.__version__,torchvision.__version__)
    verify();cfg=read(ROOT/'results/robust_roads/gpu_v2/protocol.json');checks=[]
    for family in FAMILIES:
        torch.cuda.reset_peak_memory_stats();model=ReviewedRoadPixels(family,pretrained=False).cuda().train()
        x=torch.zeros(cfg['batch_size'],3,cfg['crop_size'],cfg['crop_size'],device='cuda')
        with torch.autocast('cuda'):z=model(x)
        assert torch.isfinite(z).all();z.float().mean().backward()
        checks.append({'family':family,'peak_bytes':torch.cuda.max_memory_allocated(),'synthetic_forward_backward':True})
        del z,x,model;gc.collect();torch.cuda.empty_cache()
    record={'job':os.environ['SLURM_JOB_ID'],'GPU':torch.cuda.get_device_name(),'torch':torch.__version__,
            'torchvision':torchvision.__version__,'synthetic_GPU_checks':checks,'test_data_loaded':False}
    save(ROOT/'work/robust_roads/gpu-preflight.json',record);print(json.dumps(record),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','preflight']);a=p.parse_args()
    {'prepare':prepare,'preflight':preflight}[a.stage]()
