"""Direct image-specific road targets. Existing caches and evaluations are read-only."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import io
import math
from pathlib import Path
import time
import urllib.request
import urllib.error
import http.client
import zipfile

from affine import Affine
import numpy as np
from PIL import Image
from rasterio.features import rasterize
from shapely.geometry import LineString,Polygon,box
from shapely import transform as shape_transform
from shapely.strtree import STRtree

from matched_common import ROOT,SPEC,WORK,RAW,read,save,sha,rows,write_rows,protocol,historical


def aligned(road,vectors):
    points=np.asarray([(p['x'],p['y']) for p in road['pixels']],dtype=float)
    if str(road.get('geometry_source',road.get('source'))).lower()!='custom' and len(vectors):
        nearest=((points[:,None]-vectors[None,:,0])**2).sum(2).argmin(1)
        points=points+vectors[nearest,1]-vectors[nearest,0]
    return points


def scene_affine(annotation,vectors,data):
    roads={r['id']:r for r in annotation['road_lines']};pixels=[];metric=[]
    for r in data:
        source=aligned(roads[r['source_road_id']],vectors);target=np.asarray(r['geometry_metric'])
        assert source.shape==target.shape
        pixels.extend(source);metric.extend(target)
    pixels=np.asarray(pixels);metric=np.asarray(metric);center=pixels.mean(0)
    design=np.column_stack([pixels-center,np.ones(len(pixels))])
    coefficients,_,rank,_=np.linalg.lstsq(design,metric,rcond=None);assert rank==3
    origin=coefficients[2]-center@coefficients[:2]
    affine=Affine(coefficients[0,0],coefficients[1,0],origin[0],coefficients[0,1],coefficients[1,1],origin[1])
    predicted=design@coefficients;error=float(np.linalg.norm(predicted-metric,axis=1).max())
    assert error<protocol()['affine_max_residual_m'],error
    assert abs(affine.b)<1e-8 and abs(affine.d)<1e-8 and affine.a>0 and affine.e<0,'Require native north-up affine, not an inferred rotated grid'
    return affine,error


def palette_target(rgb):
    p=protocol()['jiujiang'];rgb=np.asarray(rgb);known=np.zeros(rgb.shape[:2],bool)
    for color in p['all_rgb_colors']:known|=(rgb==color).all(2)
    assert known.mean()>.999,'Unexpected publisher mask palette; do not guess class IDs'
    y=np.full(rgb.shape[:2],255,np.uint8)
    y[(rgb==p['clear_rgb']).all(2)]=0;y[(rgb==p['flood_rgb']).all(2)]=1
    return y


def original_road_target(mask,grid,polygons,labels,tree):
    y=np.full(mask.shape,255,np.uint8);y[mask]=0
    corners=[grid*(0,128),grid*(128,0)];region=box(*corners[0],*corners[1])
    indices=tree.query(region)
    positive=[(polygons[int(i)],1) for i in indices if labels[int(i)] in ['Partial Flooding','Total Flooding']]
    ignore=[(polygons[int(i)],1) for i in indices if labels[int(i)] not in ['Partial Flooding','Total Flooding','Road Line','Clear Road']]
    if positive:y[mask & rasterize(positive,out_shape=mask.shape,transform=grid,dtype='uint8').astype(bool)]=1
    if ignore:y[rasterize(ignore,out_shape=mask.shape,transform=grid,dtype='uint8').astype(bool)]=255
    return y


def crasar_development(metadata_only=False):
    p=protocol();reference=read(SPEC/'cache_reference.json');scene_records=read(SPEC/'crasar_sources.json')['scenes']
    output={};qa={};cropdir=WORK/'targets';cropdir.mkdir(parents=True,exist_ok=True)
    for split in ['train','validation']:
        manifest=p['development_manifests'][split];source=ROOT/manifest['path'];assert sha(source)==manifest['sha256']
        data=[r for r in rows(source) if r['event'] in p['train_events' if split=='train' else 'validation_events']]
        groups=defaultdict(list)
        for r in data:groups[r['scene']].append(r)
        result=[]
        for scene,items in sorted(groups.items()):
            record=scene_records[scene]
            for kind in ['labels','alignment']:assert sha(ROOT/record[kind]['path'])==record[kind]['sha256']
            annotation=read(ROOT/record['labels']['path']);vectors=np.asarray(read(ROOT/record['alignment']['path']))
            affine,error=scene_affine(annotation,vectors,items);qa[scene]={'max_affine_residual_m':error,'mask_checks':0}
            if metadata_only:continue
            polys=[shape_transform(Polygon([(v['x'],v['y']) for v in f['pixels']]),lambda x,y:affine*(x,y),interleaved=False) for f in annotation['polygons']]
            labels=[f['label'] for f in annotation['polygons']];tree=STRtree(polys);merged={}
            for r in items:
                for c in r['crops']:
                    image,mp=ROOT/c['image'],ROOT/c['mask']
                    assert sha(image)==reference[c['image']] and sha(mp)==reference[c['mask']]
                    mask=np.asarray(Image.open(mp))>0;left,top=c['window'];key=(int(top),int(left))
                    grid=Affine(.3,0,affine.c+left*.3,0,-.3,affine.f-top*.3)
                    if qa[scene]['mask_checks']<32 and c['valid_fraction']==1:
                        expected=rasterize([(LineString(r['geometry_metric']).buffer(4),1)],out_shape=(128,128),transform=grid,dtype='uint8').astype(bool)
                        assert np.array_equal(expected,mask),(scene,key,'cached geometry grid mismatch')
                        qa[scene]['mask_checks']+=1
                    y=original_road_target(mask,grid,polys,labels,tree)
                    if key in merged:
                        old=merged[key];assert sha(image)==old['image_sha256'],'Different RGB for one source grid window'
                        both=(old['y']!=255)&(y!=255);assert (old['y'][both]==y[both]).all()
                        old['y'][y!=255]=y[y!=255]
                    else:merged[key]={'y':y,'image':c['image'],'image_sha256':reference[c['image']]}
            assert qa[scene]['mask_checks']>0,(scene,'No fully observed cached geometry available for grid verification')
            # Unique validation scene/grid pixel ownership, determined before model fitting.
            canvas=None
            if split=='validation' and merged:
                xmin=min(k[1] for k in merged);ymin=min(k[0] for k in merged)
                xmax=max(k[1] for k in merged)+128;ymax=max(k[0] for k in merged)+128
                canvas=np.memmap(WORK/f'{scene}-ownership.bin',dtype='uint8',mode='w+',shape=(ymax-ymin,xmax-xmin));canvas[:]=0
            for (top,left),record in sorted(merged.items()):
                y=record['y']
                if canvas is not None:
                    view=canvas[top-ymin:top-ymin+128,left-xmin:left-xmin+128];known=y!=255
                    y=y.copy();y[known & (view>0)]=255;view[known]=1
                n=int((y!=255).sum())
                if n<64 and split=='train' or not n:continue
                token=hashlib.sha256(f'{scene}:{top}:{left}'.encode()).hexdigest()[:24];target=cropdir/(token+'.png')
                Image.fromarray(y).save(target)
                result.append({'id':scene+':'+token,'event':items[0]['event'],'source_group':scene,'image':record['image'],
                    'target':target.relative_to(ROOT).as_posix(),'image_sha256':record['image_sha256'],'target_sha256':sha(target),
                    'positive_pixels':int((y==1).sum()),'clear_pixels':int((y==0).sum()),'native_target_pixels':128,
                    'known_road_corridor_not_pavement_segmentation':True})
            if canvas is not None:
                canvas.flush();del canvas
                # Only the audit's own temporary ownership bitmap, never source data.
                (WORK/f'{scene}-ownership.bin').unlink()
            print({'prepared_crasar_scene':scene,'split':split,'unique_windows':len(merged)},flush=True)
        output[split]=result
    save(WORK/'affine_verification.json',qa)
    return output


def download_range(url,start,end,size,opener=None,sleep=None):
    opener=opener or urllib.request.urlopen;sleep=sleep or time.sleep
    for attempt in range(8):
        try:
            request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
            with opener(request,timeout=120) as response:
                assert response.status==206 and response.headers['Content-Range']==f'bytes {start}-{end}/{size}'
                payload=response.read(end-start+2)
            assert len(payload)==end-start+1,'Incomplete source range'
            return payload
        except (urllib.error.URLError,TimeoutError,OSError,http.client.HTTPException) as error:
            if isinstance(error,urllib.error.HTTPError) and error.code not in [408,429,500,502,503,504]:raise
            if attempt==7:raise
            delay=min(60,5*2**attempt)
            if isinstance(error,urllib.error.HTTPError):
                value=error.headers.get('Retry-After','') if error.headers else ''
                if value.isdigit():delay=max(delay,int(value))
            print({'jiujiang_range_retry':attempt+1,'start':start,'end':end,'reason':str(error),'wait_seconds':delay},flush=True)
            sleep(delay)


def data_retry_reason(log):
    if 'AssertionError: results/distinct_roads/implementation_verification.json' in log:return 'known_administrative_preflight'
    if 'download_jiujiang' in log and 'HTTP Error 504: Gateway Time-out' in log:
        return 'jiujiang_gateway_timeout'
    raise AssertionError('Unexpected data failure; inspect before retry')


def download_jiujiang():
    p=protocol()['jiujiang'];path=RAW/'UAVflood.zip';RAW.mkdir(parents=True,exist_ok=True)
    def valid():
        if not path.exists() or path.stat().st_size!=p['archive']['size']:return False
        with path.open('rb') as f:return hashlib.file_digest(f,'md5').hexdigest()==p['archive']['md5']
    if valid():return path
    assert not path.exists(),'Existing archive checksum failed; preserve for inspection'
    parts=RAW/'download_parts';parts.mkdir(exist_ok=True);size=p['archive']['size'];chunk=8*1024**2
    def fetch(index):
        start=index*chunk;end=min(size,start+chunk)-1;target=parts/f'{index:05d}.part';proof=parts/f'{index:05d}.json'
        if target.exists() and proof.exists() and sha(target)==read(proof)['sha256'] and target.stat().st_size==end-start+1:return
        # Retain the previous 8MiB layout, but request/resume 1MiB ranges to reduce gateway load.
        pieces=[]
        for position in range(start,end+1,1024**2):
            stop=min(end,position+1024**2-1);piece=parts/f'range-{position}-{stop}.part';receipt=piece.with_suffix('.json')
            if not (piece.exists() and receipt.exists() and piece.stat().st_size==stop-position+1 and sha(piece)==read(receipt)['sha256']):
                payload=download_range(p['url'],position,stop,size)
                temporary=piece.with_suffix('.partial');temporary.write_bytes(payload);temporary.replace(piece)
                save(receipt,{'sha256':sha(piece)})
            pieces.append(piece)
        temporary=target.with_suffix('.partial')
        with temporary.open('wb') as output:
            for piece in pieces:output.write(piece.read_bytes())
        assert temporary.stat().st_size==end-start+1;temporary.replace(target);save(proof,{'sha256':sha(target)})
    count=math.ceil(size/chunk)
    pool=ThreadPoolExecutor(max_workers=2);futures=[pool.submit(fetch,i) for i in range(count)]
    try:
        for done,future in enumerate(as_completed(futures),1):
            future.result()
            if done%16==0:print({'jiujiang_download_chunks':done,'total':count},flush=True)
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
    temp=path.with_suffix('.partial')
    with temp.open('wb') as out:
        for i in range(count):
            with (parts/f'{i:05d}.part').open('rb') as src:
                import shutil
                shutil.copyfileobj(src,out)
    assert temp.stat().st_size==size
    with temp.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==p['archive']['md5']
    temp.replace(path);return path


def jiujiang_development():
    archive=download_jiujiang();out=[];dest=WORK/'jiujiang';dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names=sorted(n for n in z.namelist() if '/clip/images_cropped/' in n and n.lower().endswith('.jpg'))
        for i,name in enumerate(names):
            target_name=name.replace('/images_cropped/','/targets_cropped/').rsplit('.',1)[0]+'.png'
            with Image.open(io.BytesIO(z.read(target_name))) as f:y=palette_target(np.asarray(f.convert('RGB')))
            y=np.asarray(Image.fromarray(y).resize((256,256),Image.Resampling.NEAREST))
            if (y!=255).sum()<64:continue
            with Image.open(io.BytesIO(z.read(name))) as f:image=f.convert('RGB').resize((256,256),Image.Resampling.BILINEAR)
            token=Path(name).stem;ip=dest/(token+'-rgb.png');yp=dest/(token+'-target.png');image.save(ip);Image.fromarray(y).save(yp)
            out.append({'id':'Jiujiang:'+token,'event':'Jiujiang flood 2022','source_group':'_'.join(token.split('_')[:-2]),
                'image':ip.relative_to(ROOT).as_posix(),'target':yp.relative_to(ROOT).as_posix(),
                'image_sha256':sha(ip),'target_sha256':sha(yp),'positive_pixels':int((y==1).sum()),'clear_pixels':int((y==0).sum()),'native_target_pixels':256})
            if i%1000==0:print({'jiujiang_patches':i,'total':len(names),'retained':len(out)},flush=True)
    assert len(out)>100 and sum(r['positive_pixels'] for r in out)>1000
    return out


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--affines-only',action='store_true');args=parser.parse_args()
    p=protocol();WORK.mkdir(parents=True,exist_ok=True);historical(local=False)
    result=crasar_development(args.affines_only)
    if args.affines_only:return
    assert not (WORK/'train.jsonl').exists() and not (WORK/'test.jsonl').exists()
    result['train']+=jiujiang_development()
    summary={}
    for split,data in result.items():
        write_rows(WORK/f'{split}.jsonl',data);events={r['event'] for r in data}
        assert events==set(p['train_events' if split=='train' else 'validation_events'])
        summary[split]={e:{'images':sum(r['event']==e for r in data),
            'positive_pixels':sum(r['positive_pixels'] for r in data if r['event']==e),
            'clear_pixels':sum(r['clear_pixels'] for r in data if r['event']==e)} for e in events}
    save(WORK/'development_summary.json',summary)
    save(WORK/'development_lock.json',{n:sha(WORK/n) for n in ['train.jsonl','validation.jsonl','development_summary.json','affine_verification.json']})
    print(summary,flush=True)


if __name__=='__main__':main()
