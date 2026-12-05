#!/usr/bin/env python3
"""Pilot batch for pen-trace input images: 8 categories, Krea 2 Turbo via a local ComfyUI.
Line discipline is the point: grouped masses, few strand lines, consistent occlusion.
Output directory: $GEN_OUTDIR (default: inputs/pilot-2026-12-01).
Usage: python3 gen_pilot.py [name ...]   (default: all)
"""
import json, urllib.request, time, uuid, sys, os, shutil

URL = "http://127.0.0.1:8188"
HEAD = ("Black-and-white monochrome manga illustration, ink linework, "
        "screentone shading, no colour anywhere. ")
DISCIPLINE = (" Clean, organized line art: shapes drawn as clear grouped masses, "
              "hair in chunky grouped locks with only a few strand lines, no excessive "
              "fine lines, no stray sketchy strokes, consistent occlusion, lines never "
              "break or contradict each other, bold clear contours.")

SCENES = [
    ("01_chara_full", "Full-body standing portrait of a young girl with long straight hair in a school uniform and loafers, hands at her sides, plain white background."),
    ("02_hair_close", "Close-up head-and-shoulders portrait of a girl with long hair flowing over her shoulders, gentle expression, plain white background. The hair is the main subject."),
    ("03_interior", "Interior of a small cozy room: a wooden desk with books and a lamp, a bookshelf, a window with curtains, a chair. No people."),
    ("04_street", "A quiet Japanese shopping street with small storefronts, signboards, utility poles and overhead wires, a vending machine. No people."),
    ("05_stilllife", "Still life on a wooden table: a stack of hardcover books, a teacup on a saucer, reading glasses and a leather bag."),
    ("06_bicycle", "A city bicycle with a front basket leaning against a brick wall, drawn in clear mechanical detail."),
    ("07_nature", "A large leafy tree in a park with a bench under it, foliage drawn in grouped leafy masses, a path in front. No people."),
    ("08_cat", "A sitting cat with smooth fur and a curled tail, looking at the viewer, plain white background."),
]

def krea_wf(pos, prefix, seed):
    return {
     "3": {"class_type": "KSampler", "inputs": {"seed": seed, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "model": ["10", 0], "positive": ["6", 0], "negative": ["13", 0], "latent_image": ["5", 0]}},
     "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
     "6": {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["11", 0]}},
     "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["12", 0]}},
     "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["8", 0]}},
     "10": {"class_type": "UNETLoader", "inputs": {"unet_name": "krea2_turbo_fp8_scaled.safetensors", "weight_dtype": "default"}},
     "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_fp8_scaled.safetensors", "type": "krea2", "device": "default"}},
     "12": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
     "13": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}}

def run_one(name, scene, seed):
    pos = HEAD + scene + DISCIPLINE
    wf = krea_wf(pos, f"penpilot/{name}", seed)
    t0 = time.time()
    data = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(URL + "/prompt", data=data, headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=60).read())
    pid = resp.get("prompt_id")
    if not pid:
        return {"run": name, "error": "no prompt_id: " + json.dumps(resp)[:400]}
    while time.time() < t0 + 600:
        time.sleep(2)
        h = json.loads(urllib.request.urlopen(URL + f"/history/{pid}", timeout=15).read())
        if pid in h:
            entry = h[pid]
            files = [im.get("filename") for node in entry.get("outputs", {}).values() for im in node.get("images", [])]
            return {"run": name, "seed": seed, "seconds": round(time.time() - t0, 1),
                    "status": entry.get("status", {}).get("status_str"), "files": files, "prompt": pos}
    return {"run": name, "error": "TIMEOUT"}

def main():
    wanted = sys.argv[1:]
    outdir = os.environ.get("GEN_OUTDIR", os.path.join("inputs", "pilot-2026-12-01"))
    os.makedirs(outdir, exist_ok=True)
    results = []
    for i, (name, scene) in enumerate(SCENES):
        if wanted and name not in wanted:
            continue
        print("RUNNING", name, flush=True)
        r = run_one(name, scene, 20261201 + i)
        results.append(r)
        print("RESULT", json.dumps(r, ensure_ascii=False), flush=True)
        for f in r.get("files", []):
            src = os.path.expanduser(f"~/ComfyUI/output/penpilot/{f}")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(outdir, f))
    with open(os.path.join(outdir, "prompts.json"), "a", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    print("ALL DONE")

if __name__ == "__main__":
    main()
