"""Public-source feasibility checks; no model fitting or held-out predictions."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work/matched_roads'
OUT=ROOT/'results/matched_roads'


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8')


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def freeze_history():
    path=OUT/'historical_reference.json'
    if not path.exists():
        result={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'results').rglob('*')
                if p.is_file() and OUT not in p.parents}
        selected=json.loads((ROOT/'results/distinct_roads/heldout/selected_checkpoints.json').read_text())
        for record in selected.values():
            p=ROOT/'work/distinct_roads/rutgers/1362432/runs'/Path(record['path']).parent.name/'best.pt'
            assert sha(p)==record['sha256'];result[p.relative_to(ROOT).as_posix()]=sha(p)
        baselines=json.loads((ROOT/'results/distinct_roads/protocol.json').read_text())['baselines']
        for record in baselines.values():
            p=ROOT/record['path'];assert sha(p)==record['sha256'];result[record['path']]=record['sha256']
        save(path,result)
    result=json.loads(path.read_text(encoding='utf8'))
    for name,digest in result.items():assert sha(ROOT/name)==digest,name
    return len(result)


class HTTPZip(io.RawIOBase):
    """Read only requested public archive bytes, rejecting broken Range responses."""
    def __init__(self,url,size):self.url=url;self.size=size;self.position=0;self.transferred=0;self.cached=b'';self.cached_start=0
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        assert 0<=self.position<=self.size
        return self.position
    def read(self,count=-1):
        if count<0:count=self.size-self.position
        count=min(count,self.size-self.position)
        if not count:return b''
        if self.cached_start<=self.position and self.position+count<=self.cached_start+len(self.cached):
            offset=self.position-self.cached_start;self.position+=count;return self.cached[offset:offset+count]
        start=self.position;fetch=min(self.size-start,max(count,65536));end=start+fetch-1
        req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}','User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req,timeout=120) as r:
            assert r.status==206 and r.headers.get('Content-Range')==f'bytes {start}-{end}/{self.size}',dict(r.headers)
            b=r.read(fetch+1)
        assert len(b)==fetch
        self.cached_start=start;self.cached=b
        self.position+=count;self.transferred+=fetch
        return b[:count]


def inventory():
    count=freeze_history();research=WORK/'research'
    tree=json.loads((research/'jiujiang_tree_root.json').read_text(encoding='utf8'))['data']
    assert len(tree)==1
    record=tree[0];url=(research/'jiujiang_download_links.txt').read_text().strip()
    stream=HTTPZip(url,record['size'])
    with zipfile.ZipFile(stream) as archive:
        files=[{'name':f.filename,'bytes':f.file_size,'compressed_bytes':f.compress_size,'crc32':f.CRC} for f in archive.infolist()]
        save(OUT/'jiujiang_archive_inventory.json',{'doi':'10.57760/sciencedb.j00001.01622','dataset_version':'V1',
             'archive':record,'download_url':url,'files':files})
        original=[f for f in files if '/origin/images/' in f['name'] and f['name'].lower().endswith(('.jpg','.jpeg'))]
        targets=[f for f in files if '/origin/targets/' in f['name'] and f['name'].lower().endswith('.png')]
        # Metadata only: do not view a new held-out image or compute a prediction.
        from PIL import Image
        exif=[]
        for item in sorted(original,key=lambda f:f['name'])[:3]:
            payload=archive.read(item['name'])
            with Image.open(io.BytesIO(payload)) as image:
                tags=image.getexif();gps=tags.get_ifd(34853) if 34853 in tags else {}
                exif.append({'file':item['name'],'shape':image.size,'exif_keys':list(tags.keys()),
                             'gps_fields':list(gps.keys()),'date_time':str(tags.get(306,'')),
                             'georeference_sidecar_not_assumed':True})
    report={'original_images':len(original),'original_targets':len(targets),'archive_files':len(files),
            'first_names':[f['name'] for f in files[:12]],'metadata_sample':exif,'bytes_transferred':stream.transferred,
            'existing_files_verified':count,'model_fitting_performed':False,'new_test_predictions_performed':False}
    save(OUT/'jiujiang_metadata_feasibility.json',report)
    print(json.dumps(report,ensure_ascii=True),flush=True)
    freeze_history()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--inventory',action='store_true');args=parser.parse_args()
    if args.inventory:inventory()
    else:print({'frozen_files_checked':freeze_history()})
