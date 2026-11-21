"""CPU synthetic correctness checks; not scientific training or held-out inference."""
import torch
from torch import nn
from robust_model import ReviewedRoadPixels,FAMILIES,reviewed_loss
from robust_sources import SPEC,verify_history
from matched_common import save


def main():
    torch.set_num_threads(2);torch.manual_seed(19);checks=[]
    target=torch.full((2,64,96),255,dtype=torch.long);target[:,8:40,12:40]=0;target[:,20:35,18:30]=1
    for family in FAMILIES:
        model=ReviewedRoadPixels(family,pretrained=False).train()
        assert not any(m.training for m in model.modules() if isinstance(m,nn.BatchNorm2d))
        z=model(torch.randn(2,3,64,96));assert z.shape==target.shape and torch.isfinite(z).all()
        loss=reviewed_loss(z,target);loss.backward()
        encoder=model.legacy.encoder if family=='mobilenet_dense' else model.encoder
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in encoder.parameters())
        with torch.no_grad():
            alternative=z.detach().clone();alternative[target==255]+=100
            assert torch.allclose(loss.detach(),reviewed_loss(alternative,target))
        model.eval();rgb=torch.randn(1,3,64,96)
        with torch.no_grad():expected=model(rgb)
        other=ReviewedRoadPixels(family,pretrained=False).eval();other.load_state_dict(model.state_dict())
        with torch.no_grad():assert torch.allclose(expected,other(rgb))
        checks.append({'family':family,'parameters':sum(p.numel() for p in model.parameters()),
                       'output_size_checked':[64,96],'forward_backward_and_reload':'passed','loss':float(loss.detach())})
    logits=torch.zeros(1,8,8,requires_grad=True);y=torch.full((1,8,8),255,dtype=torch.long);y[:,:4,:4]=1
    reviewed_loss(logits,y).backward();assert (logits.grad[y==255]==0).all()
    result={'synthetic_checks':checks,'unknown_pixel_gradient_zero':True,'pretrained_weights_downloaded':False,
            'scientific_training_started':False,'test_inference_started':False,'historical_files_unchanged':verify_history()}
    save(SPEC/'model_implementation_verification.json',result);print(result)


if __name__=='__main__':main()
