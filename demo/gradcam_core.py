import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.cm as cm
from PIL import Image, ImageOps
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

TF = transforms.Compose([
    transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC, antialias=True),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_model(num_classes, state=None):
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    if state is not None:
        m.load_state_dict(state)
    return m.eval()


class GradCAM:
    """Grad-CAM on the last convolutional block of EfficientNet-B0 (1280 x 7 x 7 feature map)."""
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out
        if out.requires_grad:                      # skipped during no-grad warm-up
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, class_idx=None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0].detach()
        c = int(probs.argmax()) if class_idx is None else class_idx
        logits[0, c].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)            # channel weights
        cam = F.relu((w * self.acts).sum(dim=1))[0].detach()     # 7 x 7
        cam = cam / (cam.max() + 1e-8)
        return probs.cpu(), c, cam.cpu().numpy()


def overlay(img, cam, alpha=0.45, max_side=512):
    img = img.copy(); img.thumbnail((max_side, max_side))
    heat = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BICUBIC)
    heat = cm.jet(np.asarray(heat) / 255.0)[..., :3]
    out = (1 - alpha) * np.asarray(img, dtype=np.float32) / 255.0 + alpha * heat
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255))


def explain(model, cam_engine, idx_to_class, img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    probs, c, cam = cam_engine(TF(img).unsqueeze(0))
    top = torch.topk(probs, 3)
    labels = {idx_to_class[int(i)]: float(p) for p, i in zip(top.values, top.indices)}
    return labels, overlay(img, cam), idx_to_class[c], float(probs[c])
