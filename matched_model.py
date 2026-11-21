"""RGB-only local road-flood decoder. Human masks never enter the forward pass."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights


class RoadPixels(nn.Module):
    def __init__(self,tuned=True,pretrained=True):
        super().__init__()
        self.encoder=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None).features
        for p in self.encoder.parameters():p.requires_grad=False
        if tuned:
            for b in self.encoder[-3:]:
                for p in b.parameters():p.requires_grad=True
        self.decoder=nn.Sequential(nn.Conv2d(24+48+576,96,1),nn.GroupNorm(8,96),nn.ReLU(),
                                   nn.Conv2d(96,48,3,padding=1),nn.GroupNorm(8,48),nn.ReLU(),nn.Conv2d(48,1,1))
    def train(self,mode=True):
        super().train(mode)
        for m in self.encoder.modules():
            if isinstance(m,nn.BatchNorm2d):m.eval()
        return self
    def forward(self,rgb):
        fine=self.encoder[:4](rgb);middle=self.encoder[4:9](fine);coarse=self.encoder[9:](middle)
        size=fine.shape[-2:]
        z=torch.cat([fine,F.interpolate(middle,size=size,mode='bilinear',align_corners=False),
                     F.interpolate(coarse,size=size,mode='bilinear',align_corners=False)],dim=1)
        return F.interpolate(self.decoder(z),size=rgb.shape[-2:],mode='bilinear',align_corners=False).squeeze(1)


def road_loss(logits,target):
    known=target!=255;assert known.any()
    y=target.clamp(0,1).float()
    bce=F.binary_cross_entropy_with_logits(logits[known],y[known])
    p=logits.sigmoid()[known];truth=y[known]
    dice=1-(2*(p*truth).sum()+1)/(p.sum()+truth.sum()+1)
    return bce+.5*dice
