"""Training-source visual/palette checks. Never accesses Francine test images."""
import hashlib
import argparse
import io
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from matched_common import ROOT,SPEC,WORK,RAW,read,save,sha,protocol
from matched_sources import HTTPZip
from matched_data import palette_target


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cached-only',action='store_true');args=parser.parse_args()
    p=protocol()['jiujiang'];out=RAW/'qa_train';out.mkdir(parents=True,exist_ok=True)
    names=[r['name'] for r in read(SPEC/'jiujiang_archive_inventory.json')['files']
           if '/clip/images_cropped/' in r['name'] and r['name'].endswith('.jpg')]
    names=sorted(names,key=lambda n:hashlib.sha256(('training-qa-v1:'+n).encode()).hexdigest())
    selected=[];color_counts={};counts={0:0,1:0}
    if args.cached_only:
        names=[f'UAVflood/clip/images_cropped/{f.name.replace("-image.jpg","")}.jpg' for f in sorted(out.glob('*-image.jpg'))]
    stream=zipfile.ZipFile(HTTPZip(p['url'],p['archive']['size'])) if not args.cached_only else None
    try:
        for name in names[:128]:
            target_name=name.replace('/images_cropped/','/targets_cropped/').rsplit('.',1)[0]+'.png'
            token=Path(name).stem;tp=out/(token+'-labels.png');ip=out/(token+'-image.jpg')
            if not tp.exists():tp.write_bytes(stream.read(target_name))
            with Image.open(tp) as f:rgb=np.asarray(f.convert('RGB'));y=palette_target(rgb)
            cls=int((y==1).sum()>=64)
            if (y!=255).sum()<64 or counts[cls]>=4:continue
            if not ip.exists():ip.write_bytes(stream.read(name))
            with Image.open(ip) as f:assert f.size==(512,512)
            assert rgb.shape==(512,512,3)
            selected.append({'image':ip.relative_to(ROOT).as_posix(),'labels':tp.relative_to(ROOT).as_posix(),
                'image_sha256':sha(ip),'labels_sha256':sha(tp),'positive_pixels':int((y==1).sum()),'clear_pixels':int((y==0).sum())})
            counts[cls]+=1
            print({'training_qa_positive_containing':counts[1],'training_qa_clear':counts[0]},flush=True)
            if min(counts.values())>=4:break
    finally:
        if stream is not None:stream.close()
    assert len(selected)>=4 and counts[1]>0 and counts[0]>0,'Training source needs visual QA with both road classes'
    fig,axes=plt.subplots(len(selected),2,figsize=(8,3.4*len(selected)),layout='constrained')
    for row,(ax,record) in enumerate(zip(axes,selected)):
        rgb=np.asarray(Image.open(ROOT/record['image']).convert('RGB'));y=palette_target(np.asarray(Image.open(ROOT/record['labels']).convert('RGB')))
        ax[0].imshow(rgb);ax[1].imshow(rgb)
        overlay=np.zeros((*y.shape,4));overlay[y==0]=[0,.9,1,.4];overlay[y==1]=[1,.05,.05,.4]
        ax[1].imshow(overlay);ax[0].set_title(Path(record['image']).stem,fontsize=8)
        ax[1].set_title('Publisher labels: cyan clear road; red flooded road',fontsize=8)
        for a in ax:a.axis('off')
    fig.savefig(SPEC/'training_source_qa.jpg',dpi=130);plt.close(fig)
    save(SPEC/'training_qa_inputs.json',{'training_event_only':True,'test_images_loaded':False,'examples':selected,
         'label_palette_source':'Jiujiang paper Table4; no masks provided to network'})


if __name__=='__main__':main()
