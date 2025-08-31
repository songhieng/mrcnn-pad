import torch
from torchattacks import FGSM, DeepFool
from mrcnnpad.models.mrcnn import MRCNN

def make_attacker(name, net, eps=8/255, steps=1):
    """Create an attacker instance for adversarial evaluation"""
    if name.lower()=="fgsm":
        return FGSM(net, eps=eps)
    elif name.lower()=="deepfool":
        return DeepFool(net, steps=50)
    else:
        raise ValueError(name)

def logits_fn(model_name, net, x):
    """Get logits based on model type (MRCNN vs CNN)"""
    if model_name=="mrcnn":
        return MRCNN.spatial_sum_logits(net(x))
    return net(x)
