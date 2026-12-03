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


# ---------------------------------------------------------------- appearance (change the colours here)
# Presets: "indigo_teal", "forest", "sunset", "ocean"
COLOR_PRESET = "indigo_teal"
SHARE = False     # True = temporary public gradio.live link (often much faster than the in-Colab view)
PRESETS = {
    "indigo_teal": {"hue": "indigo", "grad": "linear-gradient(120deg, #4f46e5 0%, #0d9488 100%)", "accent": "#4f46e5", "accent2": "#0d9488"},
    "forest":      {"hue": "green",  "grad": "linear-gradient(120deg, #166534 0%, #65a30d 100%)", "accent": "#15803d", "accent2": "#65a30d"},
    "sunset":      {"hue": "orange", "grad": "linear-gradient(120deg, #c2410c 0%, #db2777 100%)", "accent": "#ea580c", "accent2": "#db2777"},
    "ocean":       {"hue": "blue",   "grad": "linear-gradient(120deg, #1e3a8a 0%, #0891b2 100%)", "accent": "#2563eb", "accent2": "#0891b2"},
}
PAL = PRESETS[COLOR_PRESET]

# ---------------------------------------------------------------- load the trained EfficientNet-B0
import os, io, time, base64, inspect
import pandas as pd
import gradio as gr

BASE = "/content/drive/MyDrive/VegNet-17/outputs"
ckpt = torch.load(f"{BASE}/models/efficientnet_b0/best.pt", map_location="cpu", weights_only=False)
IDX_TO_CLASS = {v: k.strip() for k, v in ckpt["class_to_idx"].items()}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, os.cpu_count() or 1))
MODEL = build_model(len(IDX_TO_CLASS), ckpt["model_state"]).to(DEVICE)
CAM = GradCAM(MODEL, MODEL.features[-1])
MAX_SIDE = 768                      # photos are shrunk to this size first (phone photos are 12 MP)


def prep(img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


with torch.no_grad():                # warm-up so the first click is not slow
    MODEL(torch.zeros(1, 3, 224, 224, device=DEVICE))
print("Model loaded:", len(IDX_TO_CLASS), "classes on", DEVICE)

# one test-set photo per class for the example buttons
EXAMPLE_CLASSES = [IDX_TO_CLASS[i] for i in sorted(IDX_TO_CLASS)]          # all 17 classes
EX_ICON = {"Bean": "🫘", "Bitter Gourd": "🥒", "Brinjal": "🍆", "Carrot": "🥕", "Cucumber": "🥒", "Garlic": "🧄",
           "Ginger": "🫚", "Lady's finger": "🌿", "Lemon": "🍋", "Onion": "🧅", "Papaya": "🍈", "Pointed Gourd": "🥒",
           "Potato": "🥔", "Ridge gourd": "🥒", "Snake gourd": "🥒", "Spiny gourd": "🟢", "Tomato": "🍅"}
import random
from collections import OrderedDict
EX_MAP = {}                         # class -> list of test-image paths
try:
    _test = pd.read_csv(f"{BASE}/dataset_splits/test_split.csv")
    _test["class_name"] = _test["class_name"].str.strip()
    for _c in EXAMPLE_CLASSES:
        _paths = [p for p in _test[_test.class_name == _c].path.tolist()]
        if _paths and os.path.exists(_paths[0]):
            EX_MAP[_c] = _paths
    print("Example test images:", {c: len(v) for c, v in EX_MAP.items()})
except Exception as e:
    print("Examples not available:", e)

_IMG_CACHE = OrderedDict()          # small in-memory cache of already loaded photos
_LAST_SHOWN = {}


def load_example(path):
    if path in _IMG_CACHE:
        _IMG_CACHE.move_to_end(path)
        return _IMG_CACHE[path]
    im = Image.open(path)
    im.draft("RGB", (MAX_SIDE, MAX_SIDE))      # decode the JPEG directly at reduced size (much faster for 12 MP photos)
    img = prep(im)
    _IMG_CACHE[path] = img
    if len(_IMG_CACHE) > 240:
        _IMG_CACHE.popitem(last=False)
    return img


import threading
PRELOAD_PER_CLASS = 8


def _preload():
    """Load photos in the background, one class after another in turns (round-robin),
    so that every class has a few photos ready within seconds."""
    queues = {n: random.sample(p, min(PRELOAD_PER_CLASS, len(p))) for n, p in EX_MAP.items()}
    while any(queues.values()):
        for n in list(queues):
            if queues[n]:
                try:
                    load_example(queues[n].pop())
                except Exception:
                    pass


threading.Thread(target=_preload, daemon=True).start()


def pick_example(name):
    """A random test photo of this class, never the same one twice in a row (already-loaded photos first)."""
    paths = EX_MAP[name]
    ready = [p for p in paths if p in _IMG_CACHE and p != _LAST_SHOWN.get(name)]
    choices = ready or [p for p in paths if p != _LAST_SHOWN.get(name)] or paths
    path = random.choice(choices)
    _LAST_SHOWN[name] = path
    return path, paths.index(path) + 1, len(paths)


# ---------------------------------------------------------------- helpers (images are embedded as base64,
# so everything also displays inside Colab without a public share link)
def to_html(pil_img, max_h=300):
    buf = io.BytesIO(); pil_img.save(buf, format="JPEG", quality=82)
    data = base64.b64encode(buf.getvalue()).decode()
    return (f"<div class='imgbox'><img src='data:image/jpeg;base64,{data}' "
            f"style='max-height:{max_h}px'/></div>")


EMPTY_CAM = "<div class='imgbox empty'>🔍<br>The heat-map will appear here</div>"
EMPTY_RESULT = ("<div class='result empty'><div class='res-cap'>Prediction</div>"
                "<div class='res-hint'>Upload a photo or pick an example below</div></div>")


def result_card(name, p, secs=None):
    level, cls = (("High confidence", "hi") if p >= 0.90 else
                  ("Medium confidence", "mid") if p >= 0.60 else
                  ("Low confidence – unusual photo or not one of the 17 classes?", "lo"))
    return (f"<div class='result'><div class='res-cap'>Prediction</div>"
            f"<div class='res-name'>{name}</div>"
            f"<div class='bar'><div class='fill {cls}' style='width:{max(p * 100, 2):.1f}%'></div></div>"
            f"<div class='res-conf'><b>{p:.1%}</b> · {level}</div>"
            + (f"<div class='res-time'>Model + Grad-CAM time: {secs:.2f} s</div>" if secs is not None else "")
            + "</div>")


def run(img, alpha):
    """Returns (top-3, heat-map html, result card html, cache). The cache lets the slider recolour without rerunning the model."""
    if img is None:
        return None, EMPTY_CAM, EMPTY_RESULT, None
    t0 = time.time()
    img = prep(img)
    probs, c, cam = CAM(TF(img).unsqueeze(0).to(DEVICE))
    top = torch.topk(probs, 3)
    labels = {IDX_TO_CLASS[int(i)]: float(p) for p, i in zip(top.values, top.indices)}
    cache = {"img": img, "cam": cam}
    heat = to_html(overlay(img, cam, alpha=alpha))
    return labels, heat, result_card(IDX_TO_CLASS[c], float(probs[c]), time.time() - t0), cache


def recolour(cache, alpha):
    """Slider moved: only redraw the overlay (no model call)."""
    if not cache:
        return gr.update()
    return to_html(overlay(cache["img"], cache["cam"], alpha=alpha))


def run_any(img, cache, alpha):
    if img is not None:
        return run(img, alpha)
    if cache:
        return run(cache["img"], alpha)
    return run(None, alpha)


def on_upload(img, alpha):
    if img is None:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    labels, cam_html, res, cache = run(img, alpha)
    return labels, cam_html, res, cache, ""


def make_example_fn(name):
    def fn(alpha):
        path, k, n = pick_example(name)
        img = load_example(path)
        labels, cam_html, res, cache = run(img, alpha)
        prev = img.copy(); prev.thumbnail((420, 420))
        cap = (f"<div class='ex-cap'>Test photo <b>{k}</b> of {n} · class <b>{name}</b> "
               f"<span style='opacity:.6'>({os.path.basename(path)})</span><br>"
               f"<span style='opacity:.7'>Click the button again for another {name.lower()}.</span></div>")
        return labels, cam_html, res, cache, cap + to_html(prev, 220)
    return fn


def reset():
    return None, None, "", EMPTY_RESULT, EMPTY_CAM, None


CSS = f"""
.gradio-container {{max-width: 1280px !important; margin: auto !important;}}
footer {{display: none !important;}}
#hero {{background: {PAL['grad']}; border-radius: 18px; padding: 26px 30px; color: white; text-align: center;
        box-shadow: 0 8px 24px rgba(0,0,0,.18);}}
#hero h1 {{color: white; margin: 0 0 6px 0; font-size: 2.0em;}}
#hero p {{color: rgba(255,255,255,.88); margin: 0; font-size: 1.02em;}}
.stats {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 18px;}}
.stat {{background: rgba(255,255,255,.16); border-radius: 12px; padding: 10px 6px;}}
.stat b {{display: block; font-size: 1.35em; color: white;}}
.stat span {{font-size: .85em; color: rgba(255,255,255,.85);}}
.card {{border-radius: 16px !important; padding: 14px !important; border: 1px solid var(--border-color-primary) !important;
        background: var(--block-background-fill) !important; box-shadow: 0 2px 10px rgba(0,0,0,.06);}}
.card {{justify-content: flex-start !important;}}
.card > * {{flex-grow: 0 !important;}}
.step {{display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.05em; margin-bottom: 8px;}}
.step .num {{background: {PAL['grad']}; color: white; width: 28px; height: 28px; border-radius: 50%;
             display: inline-flex; align-items: center; justify-content: center; font-size: .9em;}}
.imgbox {{display: flex; align-items: center; justify-content: center; min-height: 300px; border-radius: 12px;
          background: rgba(127,127,127,.08); overflow: hidden;}}
.imgbox img {{max-width: 100%; object-fit: contain; border-radius: 12px;}}
.imgbox.empty {{color: #9ca3af; text-align: center; font-size: .95em; line-height: 1.8;}}
.ex-cap {{margin: 8px 0 6px; font-size: .9em; opacity: .85;}}
.result {{border-radius: 14px; padding: 16px; text-align: center; background: rgba(127,127,127,.08); margin-bottom: 10px;}}
.res-cap {{text-transform: uppercase; letter-spacing: .08em; font-size: .75em; opacity: .7;}}
.res-name {{font-size: 2.0em; font-weight: 800; margin: 4px 0 10px; color: {PAL['accent']};}}
.res-hint {{margin-top: 8px; opacity: .7;}}
.bar {{height: 10px; border-radius: 6px; background: rgba(127,127,127,.25); overflow: hidden;}}
.fill {{height: 100%; border-radius: 6px;}}
.fill.hi {{background: {PAL['grad']};}} .fill.mid {{background: #f59e0b;}} .fill.lo {{background: #ef4444;}}
.res-conf {{margin-top: 8px; font-size: .95em;}}
.res-time {{margin-top: 4px; font-size: .78em; opacity: .6;}}
.hint {{font-size: .85em; opacity: .75; text-align: center; margin-top: 6px;}}
#examples {{flex-wrap: nowrap !important; overflow-x: auto !important; gap: 8px; padding: 6px 4px 12px;
            scroll-behavior: smooth; scrollbar-width: thin;}}
#examples::-webkit-scrollbar {{height: 8px;}}
#examples::-webkit-scrollbar-thumb {{background: {PAL['accent']}; border-radius: 8px;}}
#examples::-webkit-scrollbar-track {{background: rgba(127,127,127,.15); border-radius: 8px;}}
#examples > *, #examples button {{flex: 0 0 auto !important; min-width: 140px !important; width: auto !important;}}
#examples button {{border-radius: 999px !important; white-space: nowrap;}}
.section-title {{text-align: center; font-weight: 700; margin: 18px 0 6px;}}
"""
THEME = gr.themes.Soft(primary_hue=PAL["hue"], secondary_hue="teal", radius_size="lg",
                       font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "sans-serif"])

_blocks_kwargs = {"title": "VegNet-17 Vegetable Classifier"}
_launch_kwargs = {}
if "theme" in inspect.signature(gr.Blocks.__init__).parameters:      # older Gradio: theme/css on Blocks
    _blocks_kwargs.update(theme=THEME, css=CSS)
else:                                                                # Gradio 6+: theme/css on launch()
    _launch_kwargs.update(theme=THEME, css=CSS)

with gr.Blocks(**_blocks_kwargs) as demo:
    gr.HTML(
        "<div id='hero'><h1>🥕 VegNet-17 Vegetable Classifier</h1>"
        "<p>Upload a vegetable photo – the model names it, shows its top-3 guesses and highlights where it looked (Grad-CAM).</p>"
        "<div class='stats'>"
        "<div class='stat'><b>99.93 %</b><span>test accuracy</span></div>"
        "<div class='stat'><b>17</b><span>vegetable classes</span></div>"
        "<div class='stat'><b>4.0 M</b><span>parameters</span></div>"
        "<div class='stat'><b>EfficientNet-B0</b><span>model</span></div>"
        "</div></div>")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1, elem_classes="card"):
            gr.HTML("<div class='step'><span class='num'>1</span>Vegetable photo</div>")
            inp = gr.Image(type="pil", show_label=False, height=300)
            ex_preview = gr.HTML("")
            cur_example = gr.State(None)
            alpha = gr.Slider(0.0, 0.8, value=0.45, step=0.05, label="Heat-map opacity")
            with gr.Row():
                clear_btn = gr.Button("Clear", variant="secondary")
                btn = gr.Button("Classify", variant="primary")
        with gr.Column(scale=1, elem_classes="card"):
            gr.HTML("<div class='step'><span class='num'>2</span>Prediction</div>")
            out_res = gr.HTML(EMPTY_RESULT)
            _lbl_kw = {"show_heading": False} if "show_heading" in inspect.signature(gr.Label.__init__).parameters else {}
            out_label = gr.Label(num_top_classes=3, label="Top-3 classes", **_lbl_kw)
        with gr.Column(scale=1, elem_classes="card"):
            gr.HTML("<div class='step'><span class='num'>3</span>Where the model looked</div>")
            out_cam = gr.HTML(EMPTY_CAM)
            gr.HTML("<div class='hint'>Red and yellow areas influenced the decision the most.</div>")

    ex_buttons = []
    if EX_MAP:
        gr.HTML("<div class='section-title'>Try an example from the test set "
                "<span style='font-weight:400;opacity:.7'>(all 17 classes – scroll left/right; every click shows a different photo)</span></div>")
        with gr.Row(elem_id="examples"):
            for _name in EX_MAP:
                ex_buttons.append((_name, gr.Button(f"{EX_ICON.get(_name, '🥬')}  {_name}", size="sm")))

    with gr.Accordion("ℹ️  About the model", open=False):
        gr.Markdown(
            "| | |\n|---|---|\n"
            "| **Model** | EfficientNet-B0 fine-tuned from ImageNet (4.03 M parameters, 0.77 GFLOPs per image) |\n"
            "| **Data** | 8,961 smartphone photos of 17 vegetables, split 70/15/15 without near-duplicate leakage |\n"
            "| **Test result** | 99.93 % accuracy, macro-F1 0.9993 (1 error in 1,344 test images) |\n"
            "| **Explanation** | Grad-CAM on the last convolutional block (1280 × 7 × 7) |\n"
            "| **Limits** | Best on clear photos of one or a few vegetables; anything else is still forced into one of the 17 classes |\n\n"
            "**Classes:** " + ", ".join(IDX_TO_CLASS[i] for i in sorted(IDX_TO_CLASS)))

    outs = [out_label, out_cam, out_res, cur_example]
    clear_btn.click(reset, outputs=[inp, out_label, ex_preview, out_res, out_cam, cur_example])
    btn.click(run_any, inputs=[inp, cur_example, alpha], outputs=outs)
    alpha.release(recolour, inputs=[cur_example, alpha], outputs=out_cam)
    inp.upload(on_upload, inputs=[inp, alpha], outputs=outs + [ex_preview])
    for _name, _b in ex_buttons:
        _b.click(make_example_fn(_name), inputs=[alpha], outputs=outs + [ex_preview])

demo.queue().launch(share=SHARE, **_launch_kwargs)
