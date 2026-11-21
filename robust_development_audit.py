"""Read-only development QA. Never loads historical held-out imagery or predictions."""
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw
import rasterio
from rasterio.windows import Window
from matched_common import ROOT,read,save,sha
from matched_data import palette_target
from robust_sources import SPEC,verify_history


def main():
    inputs=read(ROOT/'results/matched_roads/training_qa_inputs.json')['examples']
    canvas=Image.new('RGB',(1200,900),'white');draw=ImageDraw.Draw(canvas);checks=[]
    for i,r in enumerate(inputs):
        for key in ['image','labels']:assert sha(ROOT/r[key])==r[key+'_sha256']
        im=Image.open(ROOT/r['image']).convert('RGB');y=palette_target(Image.open(ROOT/r['labels']).convert('RGB'))
        assert int((y==1).sum())==r['positive_pixels'] and int((y==0).sum())==r['clear_pixels']
        a=np.array(im).copy()
        for label,color,alpha in [(1,[255,30,30],.55),(0,[0,230,230],.35)]:
            a[y==label]=((1-alpha)*a[y==label]+alpha*np.array(color)).astype('uint8')
        x=(i%2)*600;top=(i//2)*300
        canvas.paste(im.resize((280,256)),(x,top+24));canvas.paste(Image.fromarray(a).resize((280,256)),(x+290,top+24))
        draw.text((x+4,top+4),r['image'].split('/')[-1],fill='black')
        checks.append({**r,'width':im.width,'height':im.height,'known_pixels':int((y!=255).sum()),
                       'positive_fraction_of_full_image':float((y==1).mean())})
    canvas.save(SPEC/'development_qa.jpg')
    source=read(ROOT/'results/matched_roads/crasar_sources.json')['scenes']['0827-B-02']
    for key in ['labels','alignment']:assert sha(ROOT/source[key]['path'])==source[key]['sha256']
    annotation=read(ROOT/source['labels']['path'])
    # Fixed publisher-order examples selected by annotation category, not model performance.
    selected=[]
    for label in ['Partial Flooding','Total Flooding','Not Able To Determine']:
        selected.append(next((i,p) for i,p in enumerate(annotation['polygons']) if p['label']==label))
    tiff=ROOT/'data/multievent/0827-B-02.geo.tif'
    assert sha(tiff)==read(ROOT/'work/multievent/scenes/0827-B-02/provenance.json')['source_sha256']['image']
    canvas=Image.new('RGB',(1200,450),'white');draw=ImageDraw.Draw(canvas);examples=[]
    with rasterio.open(tiff) as ds:
        for column,(index,p) in enumerate(selected):
            pts=np.array([[v['x'],v['y']] for v in p['pixels']]);center=pts.mean(0)
            side=max(1024,int(np.ptp(pts,axis=0).max()*1.5));side=min(side,4096)
            left=int(np.clip(center[0]-side/2,0,max(0,ds.width-side)))
            top=int(np.clip(center[1]-side/2,0,max(0,ds.height-side)))
            rgb=ds.read([1,2,3],window=Window(left,top,side,side),out_shape=(3,400,400)).transpose(1,2,0)
            im=Image.fromarray(rgb);d=ImageDraw.Draw(im)
            points=[((x-left)*400/side,(y-top)*400/side) for x,y in pts]
            d.line(points+[points[0]],fill='red' if 'Flooding' in p['label'] else 'yellow',width=3)
            canvas.paste(im,(column*400,40));draw.text((column*400+8,8),f"Laura validation: polygon {index}, {p['label']}",fill='black')
            examples.append({'polygon_index':index,'label':p['label'],'window':[left,top,side,side]})
    canvas.save(SPEC/'laura_development_qa.jpg')
    # Local mask subset is an audit sample, never presented as the entire training corpus.
    local_masks=[]
    for path in sorted((ROOT/'data/matched_roads/qa_train').glob('*-labels.png')):
        y=palette_target(Image.open(path).convert('RGB'))
        local_masks.append({'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),
                            'positive_pixels':int((y==1).sum()),'clear_pixels':int((y==0).sum())})
    save(SPEC/'development_label_audit.json',{'historical_files_unchanged':verify_history(),
        'test_images_or_predictions_loaded':False,'original_labels_changed':False,
        'reviewer_type':'Codex visual development QA; not independent human adjudication',
        'jiujiang_six_rgb_examples':checks,'local_training_mask_subset':local_masks,
        'laura_label_counts':dict(Counter(p['label'] for p in annotation['polygons'])),
        'laura_validation_examples':examples,'laura_tiff_sha256':sha(tiff),
        'restriction':'Laura remains validation in the latest pixel experiment, despite an older cache naming it train. Never train from that legacy split field.'})
    print({'jiujiang_rgb_examples':len(checks),'local_training_mask_subset':len(local_masks),'laura_validation_examples':len(examples)})


if __name__=='__main__':main()
