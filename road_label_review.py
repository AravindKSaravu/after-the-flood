"""Local, blind-to-predictions road-label review; unreviewed support is never clear."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import io
import json
from pathlib import Path
import secrets
import threading
import urllib.parse
import zipfile

from affine import Affine
import numpy as np
from PIL import Image
from rasterio.features import rasterize
from shapely.geometry import Polygon

from matched_common import ROOT,read,save,sha
from robust_sources import SPEC,WORK,ARCHIVE,partition,verify_history


def target_mask(source,polygons,reviewed=False):
    source=np.asarray(source);assert source.ndim==2 and np.isin(source,[0,85,170,255]).all(),'Unexpected publisher mask'
    height,width=source.shape;target=np.full(source.shape,255,np.uint8);unknown=np.zeros(source.shape,bool)
    assert len(polygons)<=200,'Too many polygons'
    for item in polygons:
        label=item['label'];assert label in ['clear','flooded','from_flood_mask','unknown'],'Invalid road label'
        points=np.asarray(item['points'],float)
        assert points.ndim==2 and points.shape[1]==2 and 3<=len(points)<=1000 and np.isfinite(points).all()
        assert (points[:,0]>=0).all() and (points[:,0]<=width).all() and (points[:,1]>=0).all() and (points[:,1]<=height).all(),'Coordinates outside acquisition image'
        shape=Polygon(points);assert shape.is_valid and shape.area>=16,'Polygon is crossed, empty or too small'
        region=rasterize([(shape,1)],out_shape=source.shape,transform=Affine.identity(),dtype='uint8').astype(bool)
        if label=='unknown':unknown|=region;continue
        values=np.full(source.shape,255,np.uint8)
        if label=='clear':values[region]=0
        elif label=='flooded':values[region]=1
        else:
            if reviewed:assert item.get('mask_checked') is True,'Publisher water-mask intersection needs explicit review'
            values[region&(source==0)]=0;values[region&(source==255)]=1
        overlap=(target!=255)&(values!=255)
        assert (target[overlap]==values[overlap]).all(),'Contradictory overlapping clear/flood polygons; edit the geometry'
        target[values!=255]=values[values!=255]
    target[unknown]=255
    return target


class ReviewStore:
    def __init__(self,demo=False):
        self.demo=demo;self.base=WORK/('review_demo' if demo else 'road_review');self.base.mkdir(parents=True,exist_ok=True)
        self.token=secrets.token_urlsafe(28);self.mutex=threading.RLock()
        if demo:
            self.tasks=[{'id':'DEMO:001','role':'train','event_group':'Synthetic software fixture','width':512,'height':384,
                'image_sha256':'synthetic','mask_sha256':'synthetic','publisher_metadata':{'SOURCE':'','FLOOD_NAME':'Synthetic fixture'}}]
        else:self.tasks=partition()['tasks']
        self.lookup={r['id']:r for r in self.tasks};self.path=self.base/'reviews.json'
        self.freeze=self.base/'demo_freeze.json' if demo else SPEC/'road_label_freeze.json'
    def reviews(self):return read(self.path) if self.path.exists() else {}
    def source(self,identifier,kind):
        task=self.lookup[identifier]
        if self.demo:
            a=np.zeros((384,512),np.uint8)
            if kind=='image':
                a=np.full((384,512,3),180,np.uint8);a[:,80:180]=[70,70,70];a[150:300,80:180]=[90,120,150]
            else:a[150:300,80:180]=255
            out=io.BytesIO();Image.fromarray(a).save(out,format='PNG');return out.getvalue()
        with zipfile.ZipFile(ARCHIVE) as z:payload=z.read(task[kind+'_member'])
        assert hashlib.sha256(payload).hexdigest()==task[kind+'_sha256'],'Changed pinned source'
        return payload
    def submit(self,body):
        with self.mutex:
            assert not self.freeze.exists(),'Labels are frozen; create a new version instead of editing'
            identifier=body['id'];assert identifier in self.lookup
            task=self.lookup[identifier];decision=body['decision'];assert decision in ['draft','reviewed','excluded']
            polygons=body.get('polygons',[]);reviewer=str(body.get('reviewer','')).strip()
            if decision!='draft':
                assert len(reviewer)>=3,'Enter your reviewer ID'
                if not self.demo:assert reviewer.casefold() not in ['codex','chatgpt','assistant','software fixture','software-fixture'],'An automated agent cannot sign as the human reviewer'
                assert body.get('identity_checked') is True and body.get('coverage_checked') is True,'Confirm source identity and road coverage review'
            with Image.open(io.BytesIO(self.source(identifier,'mask'))) as f:y=target_mask(np.array(f),polygons,decision=='reviewed')
            if decision=='reviewed':assert (y!=255).sum()>=64,'Add at least one assessable road polygon (64 pixels) or exclude with a reason'
            reason=str(body.get('reason','')).strip()
            if decision=='excluded':assert len(reason)>=8,'Explain why this image cannot supply reliable road labels'
            record={'id':identifier,'role':task['role'],'event_group':task['event_group'],'decision':decision,'reviewer':reviewer,
                'identity_checked':body.get('identity_checked') is True,'coverage_checked':body.get('coverage_checked') is True,
                'notes':str(body.get('notes',''))[:8000],'reason':reason[:2000],'polygons':polygons,
                'image_sha256':task['image_sha256'],'mask_sha256':task['mask_sha256'],
                'positive_pixels':int((y==1).sum()) if decision=='reviewed' else 0,
                'clear_pixels':int((y==0).sum()) if decision=='reviewed' else 0,'reviewed_at_utc':datetime.now(timezone.utc).isoformat()}
            history=self.base/'history'/hashlib.sha256(identifier.encode()).hexdigest()[:20]
            save(history/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.json'),record)
            records=self.reviews();records[identifier]=record;save(self.path,records);return record
    def finalize(self):
        with self.mutex:
            assert not self.freeze.exists(),'Already frozen'
            reviews=self.reviews();missing=[r['id'] for r in self.tasks if r['id'] not in reviews or reviews[r['id']]['decision']=='draft']
            assert not missing,f'{len(missing)} candidate images still need a reviewed/excluded decision; first: {missing[:5]}'
            groups={}
            for task in self.tasks:
                r=reviews[task['id']];assert r['image_sha256']==task['image_sha256'] and r['mask_sha256']==task['mask_sha256']
                if r['decision']!='reviewed':continue
                group=groups.setdefault(task['event_group'],{'role':task['role'],'images':0,'positive_images':0,'clear_images':0,'positive_pixels':0,'clear_pixels':0})
                group['images']+=1;group['positive_images']+=r['positive_pixels']>0;group['clear_images']+=r['clear_pixels']>0
                group['positive_pixels']+=r['positive_pixels'];group['clear_pixels']+=r['clear_pixels']
            if not self.demo:
                expected={r['event_group'] for r in self.tasks}
                assert set(groups)==expected,'A source event has no reviewed road support; inspect feasibility before fitting'
                for event,v in groups.items():
                    assert v['positive_images']>=2 and v['clear_images']>=2 and v['positive_pixels']>=2000 and v['clear_pixels']>=2000,f'Insufficient positive/clear road support for {event}: {v}'
                    if v['role']=='test':assert v['images']>=5,'Test needs road support in at least five candidate images'
                verify_history()
            save(self.freeze,{'source_partition_sha256':sha(SPEC/'source_partition.json') if not self.demo else 'DEMO',
                'reviews_sha256':sha(self.path),'reviews':reviews,'counts':groups,'review_type':'One human road-annotation review plus publisher-reviewed water masks; not independent expert road adjudication',
                'labels_frozen_before_training':True,'no_model_scores_shown':True,'demo_only':self.demo,
                'frozen_utc':datetime.now(timezone.utc).isoformat()})
            if not self.demo:
                save(WORK/'status.json',{'stage':'ROAD_LABELS_FROZEN_READY_FOR_PIPELINE_VERIFICATION','gpu_training_started':False,'test_inference_started':False})
            return read(self.freeze)


def serve(port=8766,demo=False):
    store=ReviewStore(demo)
    class Handler(BaseHTTPRequestHandler):
        def send(self,value,code=200,kind='application/json'):
            payload=json.dumps(value).encode() if kind=='application/json' else value
            self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
        def safe_host(self):
            assert self.headers.get('Host','').split(':')[0] in ['127.0.0.1','localhost'],'Loopback access only'
        def do_GET(self):
            try:
                self.safe_host();route=urllib.parse.urlparse(self.path)
                if route.path=='/':return self.send((ROOT/'road_label_review.html').read_bytes(),kind='text/html; charset=utf-8')
                if route.path=='/api/state':return self.send({'tasks':store.tasks,'reviews':store.reviews(),'csrf':store.token,'frozen':store.freeze.exists(),'demo':demo})
                if route.path in ['/api/image','/api/mask']:
                    identifier=urllib.parse.parse_qs(route.query)['id'][0];kind=route.path.rsplit('/',1)[-1]
                    return self.send(store.source(identifier,kind),kind='image/png' if demo or kind=='mask' else 'image/jpeg')
                self.send({'error':'Not found'},404)
            except (AssertionError,KeyError,ValueError) as e:self.send({'error':str(e)},400)
        def do_POST(self):
            try:
                self.safe_host();assert self.headers.get('X-Review-Token')==store.token,'Invalid local review token'
                origin=self.headers.get('Origin')
                assert not origin or origin in [f'http://127.0.0.1:{port}',f'http://localhost:{port}'],'Cross-origin write denied'
                size=int(self.headers.get('Content-Length','0'));assert 0<size<1024**2
                body=json.loads(self.rfile.read(size))
                if self.path=='/api/review':return self.send(store.submit(body))
                if self.path=='/api/finalize':return self.send(store.finalize())
                self.send({'error':'Not found'},404)
            except (AssertionError,KeyError,ValueError) as e:self.send({'error':str(e)},400)
        def log_message(self,fmt,*args):print(fmt%args,flush=True)
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(f'ROAD LABEL REVIEW {"DEMO ONLY" if demo else "REAL ANNOTATIONS"}: http://127.0.0.1:{port}',flush=True)
    server.serve_forever()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8766);p.add_argument('--demo',action='store_true');a=p.parse_args();serve(a.port,a.demo)
