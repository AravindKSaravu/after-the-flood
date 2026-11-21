"""Meaningful CPU pipeline checks on synthetic fixtures, including interruption recovery."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from robust_gpu_train import train_one,train_batch,origins,predict_native,histogram,metric,select_family,state_hash
from robust_model import FAMILIES
from robust_ai_labels_v3 import verify
from robust_sources import verify_history,SPEC
from matched_common import save,sha


def fixture(event,identifier):
    rng=np.random.default_rng(identifier);rgb=rng.integers(0,255,(96,128,3),dtype=np.uint8)
    y=np.full((96,128),255,np.uint8);y[10:35,10:40]=0;y[50:75,65:100]=1
    return {'id':str(identifier),'event':event,'role':'fixture','rgb':rgb,'y':y,
            'locations':{c:np.argwhere(y==c) for c in [0,1]}}


def main():
    torch.set_num_threads(2);device=torch.device('cpu')
    cfg={'encoder_lr':1e-4,'decoder_lr':1e-3,'weight_decay':1e-4,'warmup_epochs':1,
         'max_epochs':2,'patience':6,'steps_per_epoch':1,'crop_size':64,'batch_size':2,'test_fixture_only':True}
    train=[fixture('TRAIN-A',1),fixture('TRAIN-B',2)];val=[fixture('VALIDATION-A',3),fixture('VALIDATION-B',4)]
    assert origins(1024,512)==[0,384,512] and origins(768,512)==[0,256]
    truth=np.array([[1,1,0,0,255]],np.uint8);p=np.array([[.9,.2,.8,.1,.99]])
    assert metric(histogram(p,truth))=={'tp':1,'fp':1,'fn':1,'tn':1,'precision':.5,'recall':.5,'iou':1/3,'f1':.5}
    checks=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for family in FAMILIES:
            result=train_one(family,19,train,val,cfg,tmp/family,device,pretrained=False)
            assert result['test_evaluated'] is False
            checkpoint=torch.load(tmp/family/'best.pt',map_location='cpu',weights_only=False)
            assert checkpoint['epoch'] in [1,2]
            before=sha(tmp/family/'best.pt')
            assert train_one(family,19,train,val,cfg,tmp/family,device,pretrained=False)==result
            assert sha(tmp/family/'best.pt')==before
            checks.append({'family':family,'train_native_validation_checkpoint_and_no_repeat':'passed'})
        interrupted=tmp/'interrupted'
        assert train_one('mobilenet_unet',19,train,val,cfg,interrupted,device,pretrained=False,stop_after=1) is None
        resumed=train_one('mobilenet_unet',19,train,val,cfg,interrupted,device,pretrained=False)
        full=torch.load(tmp/'mobilenet_unet'/'last.pt',map_location='cpu',weights_only=False)
        resumed_state=torch.load(interrupted/'last.pt',map_location='cpu',weights_only=False)
        assert state_hash(full['model'])==state_hash(resumed_state['model']),'Resume changed the final CPU model'
        assert resumed['validation']==train_one('mobilenet_unet',19,train,val,cfg,tmp/'mobilenet_unet',device,pretrained=False)['validation']
        records={};hists={}
        for family in FAMILIES:
            c=torch.load(tmp/family/'best.pt',map_location='cpu',weights_only=False)
            records[family]={'family':family,'validation':c['validation']};hists[family]=c['histograms']
        recommendation=select_family(records,hists);assert not recommendation['independent_test_evaluated']
    data=verify();assert len(data['train'])==21 and len(data['validation'])==5
    result={'passed':True,'fixture_only_no_scientific_training':True,'families':checks,
            'interruption_resume_matches_uninterrupted_CPU_weights':True,'frozen_complete_run_not_retrained':True,
            'native_tile_coverage_and_confusion_counts':'passed','training_sources':21,'weak_validation_sources':5,
            'historical_files_unchanged':verify_history(),'CUDA_verified':False}
    save(SPEC/'gpu_pipeline_verification.json',result);print(result)


if __name__=='__main__':main()
