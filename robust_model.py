"""Matched RGB-only encoder comparison. No road/flood target enters forward()."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from matched_model import RoadPixels

FAMILIES=('mobilenet_dense','mobilenet_unet','resnet34_unet','efficientnet_b0_unet')


def block(cin,cout=96):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.GroupNorm(8,cout),nn.SiLU(),
                         nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.GroupNorm(8,cout),nn.SiLU())


class ReviewedRoadPixels(nn.Module):
    def __init__(self,family='mobilenet_unet',pretrained=True):
        super().__init__();assert family in FAMILIES;self.family=family
        if family=='mobilenet_dense':
            self.legacy=RoadPixels(tuned=True,pretrained=pretrained)
            # Same encoder update policy across new arms; historical weights stay untouched.
            for p in self.legacy.encoder.parameters():p.requires_grad=True
            return
        if family=='mobilenet_unet':
            self.encoder=models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None).features
            self.indices=(1,3,8,12);channels=(16,24,48,576)
        elif family=='efficientnet_b0_unet':
            self.encoder=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None).features
            self.indices=(2,3,5,8);channels=(24,40,112,1280)
        else:
            base=models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            self.encoder=nn.Sequential(nn.Sequential(base.conv1,base.bn1,base.relu,base.maxpool),
                                       base.layer1,base.layer2,base.layer3,base.layer4)
            self.indices=(1,2,3,4);channels=(64,128,256,512)
        self.coarse=block(channels[-1])
        self.up=nn.ModuleList([block(96+c) for c in reversed(channels[:-1])]);self.head=nn.Conv2d(96,1,1)

    def train(self,mode=True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module,nn.BatchNorm2d):module.eval()
        return self

    def forward(self,rgb):
        assert rgb.ndim==4 and rgb.shape[1]==3
        if self.family=='mobilenet_dense':return self.legacy(rgb)
        features=[];x=rgb
        for i,stage in enumerate(self.encoder):
            x=stage(x)
            if i in self.indices:features.append(x)
        assert len(features)==4
        x=self.coarse(features[-1])
        for decoder,skip in zip(self.up,reversed(features[:-1])):
            x=decoder(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
        return F.interpolate(self.head(x),size=rgb.shape[-2:],mode='bilinear',align_corners=False).squeeze(1)


def reviewed_loss(logits,target):
    """Equal image contribution; unknown pixels have zero influence on loss/gradient."""
    assert logits.shape==target.shape and torch.all((target==0)|(target==1)|(target==255))
    terms=[]
    for z,y in zip(logits,target):
        known=y!=255
        if not known.any():continue
        truth=y[known].float();prediction=z[known]
        bce=F.binary_cross_entropy_with_logits(prediction,truth)
        p=prediction.sigmoid();dice=1-(2*(p*truth).sum()+1)/(p.sum()+truth.sum()+1)
        terms.append(bce+.5*dice)
    assert terms,'Batch has no reviewed road pixels'
    return torch.stack(terms).mean()
