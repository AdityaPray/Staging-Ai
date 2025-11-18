import os
import io
import time
from PIL import Image
import numpy as np
import torch
import cv2
from flask import Flask, request, render_template, send_from_directory, redirect, url_for
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
import warnings

warnings.filterwarnings("ignore")

# Try to import controlnet_aux Midas wrapper (more robust than torch.hub MiDaS)
try:
    from controlnet_aux import MidasDetector
    HAS_MIDAS_AUX = True
except Exception:
    HAS_MIDAS_AUX = False

app = Flask(__name__)
OUTPUT_DIR = os.path.join("static", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- Config: model names ----------
CONTROLNET_MODEL_ID = "lllyasviel/sd-controlnet-depth"   # ControlNet depth model
SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"          # SD checkpoint (example)

# ---------- Global device ----------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# ---------- Lazy load heavy models (cache) ----------
midas_detector = None
sd_pipe = None

def get_midas_detector():
    """
    Return a MidasDetector instance (controlnet_aux). If not available, raise informative error.
    """
    global midas_detector
    if midas_detector is not None:
        return midas_detector

    if not HAS_MIDAS_AUX:
        raise RuntimeError(
            "controlnet_aux not available. Install it with: pip install controlnet-aux timm einops"
        )

    # Instantiate with device (controlnet_aux uses CPU/GPU internally)
    midas_detector = MidasDetector.from_pretrained("lllyasviel/Annotators")
    return midas_detector

def load_sd_controlnet():
    global sd_pipe
    if sd_pipe is not None:
        return sd_pipe

    # dtype selection
    torch_dtype = torch.float16 if device == "cuda" else torch.float32

    # Load ControlNet and Stable Diffusion pipeline
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_MODEL_ID, torch_dtype=torch_dtype)
    sd_pipe = StableDiffusionControlNetPipeline.from_pretrained(
        SD_MODEL_ID,
        controlnet=controlnet,
        safety_checker=None,
        torch_dtype=torch_dtype,
    )

    # scheduler
    sd_pipe.scheduler = UniPCMultistepScheduler.from_config(sd_pipe.scheduler.config)

    # move to device or enable offload if cpu
    if device == "cuda":
        sd_pipe.to(device)
        # optional: enable memory efficient attention if xformers installed
        try:
            sd_pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
    else:
        # keep in CPU (or enable model cpu offload if available)
        try:
            sd_pipe.enable_model_cpu_offload()
        except Exception:
            pass

    return sd_pipe

def predict_depth_pil(pil_image):
    """
    Use controlnet_aux.MidasDetector to predict a depth image (PIL RGB) and depth as numpy gray.
    Returns (depth_pil_rgb, depth_norm_uint8)
    """
    # Prefer MidasDetector (robust); fallback to torch.hub only if MidasDetector not installed
    if HAS_MIDAS_AUX:
        detector = get_midas_detector()
        # detector returns a single-channel depth array or PIL image depending on version
        depth = detector(pil_image)  # typically returns numpy HxW (uint8 or float)
        # Normalize to uint8 0..255
        if isinstance(depth, Image.Image):
            depth_pil = depth.convert("L")
            depth_np = np.array(depth_pil)
        else:
            depth_np = np.asarray(depth)
            # if float, normalize
            if depth_np.dtype.kind == "f":
                depth_np = (255 * (depth_np - depth_np.min()) / (depth_np.ptp() + 1e-8)).astype(np.uint8)
            else:
                depth_np = depth_np.astype(np.uint8)
            depth_pil = Image.fromarray(depth_np).convert("RGB")
        # ensure shape
        depth_norm = depth_np
        return depth_pil, depth_norm

    # Fallback: torch.hub MiDaS (less robust)
    try:
        midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
        midas.to(device)
        midas.eval()
        transforms_midas = torch.hub.load("intel-isl/MiDaS", "transforms")
        transform = transforms_midas.dpt_transform

        arr = np.array(pil_image)
        try:
            inp = transform(arr).to(device)
        except Exception:
            arr_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            inp = transform(arr_bgr).to(device)

        if inp.ndim == 3:
            inp = inp.unsqueeze(0)

        with torch.no_grad():
            pred = midas(inp)
            if pred.ndim == 4:
                pred = pred[0, 0]
            elif pred.ndim == 3:
                pred = pred[0]
            pred_np = pred.detach().cpu().numpy()
            pred_resized = cv2.resize(pred_np, pil_image.size, interpolation=cv2.INTER_CUBIC)
            depth_norm = cv2.normalize(pred_resized, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            depth_pil = Image.fromarray(depth_norm).convert("RGB")
            return depth_pil, depth_norm

    except Exception as e:
        raise RuntimeError("Failed to compute depth (torch.hub fallback): " + str(e))

# ---------- Prompt templates per style ----------
STYLE_PROMPTS = {
    "Modern": "a modern living room filled with sleek furniture: low-profile sofa, minimalist coffee table, modern TV setup, soft natural lighting, photorealistic, interior design, high detail",
    "Klasik": "a classic elegant bedroom with wooden wardrobe, ornate bed, vintage table, warm lighting, photorealistic, high detail",
    "Minimalis": "a minimalist room with functional furniture: simple bed, small table, compact TV shelf, airy space, photorealistic, high detail",
    "Retro": "a retro-style living room with vintage TV, patterned sofa, wooden furniture, warm tones, photorealistic, high detail",
}

# ---------- Main route: form ----------
@app.route("/")
def index():
    return render_template("index.html")

# ---------- Generate endpoint ----------
@app.route("/generate", methods=["POST"])
def generate():
    start_time = time.time()

    # validate upload
    if 'image' not in request.files:
        return "No image uploaded", 400
    file = request.files['image']
    if file.filename == "":
        return "Empty filename", 400

    # read params
    width_m = float(request.form.get("width", 4.0))
    length_m = float(request.form.get("length", 5.0))
    style = request.form.get("style", "Modern")

    # open PIL image
    pil = Image.open(file.stream).convert("RGB")
    W, H = pil.size

    # 1) get depth image (controlnet_aux or fallback)
    try:
        depth_pil, depth_norm = predict_depth_pil(pil)
    except Exception as e:
        return f"Error computing depth: {e}", 500

    # 2) load SD+ControlNet pipeline
    try:
        pipe = load_sd_controlnet()
    except Exception as e:
        return f"Error loading SD+ControlNet pipeline: {e}", 500

    # 3) build prompt
    base_prompt = STYLE_PROMPTS.get(style, STYLE_PROMPTS["Modern"])
    prompt = f"{base_prompt}. Fill the empty room realistically with furniture appropriate for the space. Scale furniture to room size width {width_m} m and length {length_m} m. Photorealistic, coherent perspective, no text."

    # 4) prepare control image (depth) resized to pipeline expected size
    control_image = depth_pil.resize((512, 512))

    # 5) run generation
    generator = None
    try:
        # create torch generator only if device available
        generator = torch.Generator(device=device).manual_seed(int(time.time()) % (2**32 - 1))
    except Exception:
        generator = None

    # use autocast on CUDA only
    if device == "cuda":
        autocast_ctx = torch.cuda.amp.autocast
    else:
        # no-op context manager
        class DummyCtx:
            def __enter__(self): return None
            def __exit__(self, exc_type, exc, tb): return False
        autocast_ctx = DummyCtx

    with autocast_ctx():
        try:
            result = pipe(
                prompt=prompt,
                negative_prompt="lowres, bad anatomy, blurry, watermark",
                image=control_image,
                num_inference_steps=28,
                guidance_scale=7.5,
                generator=generator,
                height=512,
                width=512,
            )
        except Exception as e:
            return f"Error during diffusion generation: {e}", 500

    gen_image = result.images[0]  # PIL image 512x512

    # 7) Postprocess: composite generated onto original
    gen_resized = gen_image.resize((W, H), Image.LANCZOS)

    # create alpha mask from depth (near -> higher alpha)
    depth_norm_float = (np.array(depth_norm) / 255.0).astype(np.float32)
    if depth_norm_float.ndim == 3:
        depth_norm_float = depth_norm_float.mean(axis=2)
    alpha_mask = (1.0 - depth_norm_float)  # invert so near = 1
    alpha = (np.clip(alpha_mask, 0.0, 1.0) * 255).astype(np.uint8)
    alpha_pil = Image.fromarray(alpha).convert("L").resize((W, H), Image.BILINEAR)

    final = Image.composite(gen_resized, pil, alpha_pil)

    # Save output
    fname = f"generated_{int(time.time())}.png"
    out_path = os.path.join(OUTPUT_DIR, fname)
    final.save(out_path)

    elapsed = time.time() - start_time
    print(f"Generated {fname} in {elapsed:.1f}s")
    return redirect(url_for('show_result', filename=fname))

@app.route("/outputs/<filename>")
def show_result(filename):
    return send_from_directory(OUTPUT_DIR, filename)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
