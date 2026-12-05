#!/usr/bin/env python3
"""Batch-50 input images for pen-trace production: Krea 2 Turbo via a local ComfyUI.
Output directory: $GEN_OUTDIR (default: inputs/batch50-2026-12-02).
Diversity axes: subject category, composition, and depicted inking density.
Usage: python3 gen_batch50.py [name ...]   (default: all)
"""
import json, urllib.request, time, uuid, sys, os, shutil

URL = "http://127.0.0.1:8188"
HEAD = ("Black-and-white monochrome manga illustration, ink linework, "
        "screentone shading, no colour anywhere. ")
DISCIPLINE = (" Clean, organized line art: shapes drawn as clear grouped masses, "
              "hair in chunky grouped locks with only a few strand lines, no excessive "
              "fine lines, no stray sketchy strokes, consistent occlusion, lines never "
              "break or contradict each other, bold clear contours.")
DENSE = " Fine, dense, detailed linework with rich interior detail."
BOLD = " Bold, simple lines with minimal interior detail, large clear shapes."

# (name, scene, density-variant or "")
SCENES = [
    ("b01", "Full-body standing portrait of a schoolboy in a gakuran uniform, one hand in his pocket, plain white background.", ""),
    ("b02", "A girl in a sailor uniform sitting on a wooden chair, legs crossed, holding a book on her lap, plain background.", ""),
    ("b03", "A young woman in a patterned kimono with an obi sash, standing, three-quarter view, plain background.", DENSE),
    ("b04", "Head-and-shoulders portrait of an elderly man with a flat cap, glasses and a wool coat, kind expression, plain background.", ""),
    ("b05", "Two schoolgirls talking face to face, upper bodies, one gesturing with her hand, plain background.", ""),
    ("b06", "A boy running at full speed, dynamic pose, full body, motion in his uniform and hair, plain background.", BOLD),
    ("b07", "Close-up face portrait of a girl with twin tails and ribbons, winking, plain white background.", ""),
    ("b08", "Head-and-shoulders portrait of a man in a business suit and tie, serious expression, plain background.", BOLD),
    ("b09", "Close-up head-and-shoulders portrait of a girl with a short bob haircut, the hair is the main subject, plain white background.", ""),
    ("b10", "Close-up of two hands holding a smartphone, fingers and nails in detail, a sleeve cuff visible, plain background.", DENSE),
    ("b11", "A girl with braided hair reading a hardcover book, seated, upper body, absorbed expression, plain background.", ""),
    ("b12", "Back view of a girl with very long hair and a large ribbon, hair flowing down her back, plain background.", ""),
    ("b13", "Interior of a classroom: rows of desks and chairs, a blackboard, windows with curtains. No people.", ""),
    ("b14", "Interior of a small kitchen: cabinets, a kettle on a stove, hanging utensils, a small table. No people.", DENSE),
    ("b15", "A library aisle between two tall bookshelves packed with books, a ladder leaning on one shelf. No people.", DENSE),
    ("b16", "Interior of a small cafe: a counter with stools, a coffee machine, cups on shelves, a menu board. No people.", ""),
    ("b17", "Interior of a commuter train: rows of seats, hanging straps, windows and doors. No people.", BOLD),
    ("b18", "A Japanese washitsu room: tatami mats, shoji screens, a low table and a tokonoma alcove with a scroll. No people.", ""),
    ("b19", "A workshop interior: a workbench with tools, tools hanging on a pegboard wall, boxes and a lamp. No people.", DENSE),
    ("b20", "A bathroom interior: a bathtub, a mirror, tiled walls, a sink with bottles. No people.", ""),
    ("b21", "A quiet residential street with houses, fences, a parked compact car and a bicycle. No people.", ""),
    ("b22", "Stone steps leading up to a shrine gate, with stone lanterns and a wooden shrine building at the top. No people.", ""),
    ("b23", "A river bridge with railings, seen from the bank, distant mountains and a small town behind. No people.", BOLD),
    ("b24", "The facade of a school building with an entrance, shoe lockers visible inside the doorway, a schoolyard in front. No people.", ""),
    ("b25", "A covered shopping arcade with market stalls, hanging signboards and goods on display. No people.", DENSE),
    ("b26", "A small harbor with fishing boats, crates, nets and a lighthouse in the distance. No people.", ""),
    ("b27", "A building rooftop with a water tank, chain-link fences, pipes and an access hut. No people.", ""),
    ("b28", "A narrow alley with stone stairs, potted plants, laundry poles and old house walls. No people.", DENSE),
    ("b29", "A study desk seen from above at an angle: a laptop, a mug, stacked notebooks, pens and a desk lamp.", ""),
    ("b30", "A violin leaning against a chair, sheet music on a stand beside it, plain background.", ""),
    ("b31", "Potted plants of several kinds on a windowsill, leaves in grouped masses, curtains at the sides.", ""),
    ("b32", "A tea set on a tray: a teapot, cups, stacked small plates and a folded cloth.", BOLD),
    ("b33", "A vintage film camera with lenses and film rolls arranged on a wooden table.", DENSE),
    ("b34", "An umbrella stand by a doorway with several umbrellas, rain boots beside it, a wet floor mat.", ""),
    ("b35", "Sewing items on a table: folded fabric, large scissors, spools of thread, a measuring tape and buttons.", ""),
    ("b36", "An open toolbox with a wrench, a hammer, a screwdriver and scattered screws on a workbench.", ""),
    ("b37", "A motorcycle in side view, drawn in clear mechanical detail, plain background.", DENSE),
    ("b38", "The front of a commuter train stopped at a platform, doors and windows, platform edge in front. No people.", BOLD),
    ("b39", "A delivery scooter with a large rear delivery box, side view, plain background.", ""),
    ("b40", "A retro electric fan and a radio on a wooden shelf, with books beside them.", ""),
    ("b41", "An excavator at a small construction site with cones and a fence, clear mechanical shapes. No people.", BOLD),
    ("b42", "A sitting shiba dog with a curled tail, looking at the viewer, plain white background.", ""),
    ("b43", "A small bird perched on a leafy branch, leaves in grouped masses, plain background.", ""),
    ("b44", "A round goldfish bowl with two goldfish and aquatic plants, on a table, plain background.", ""),
    ("b45", "A Japanese garden corner: a shaped pine tree, large rocks and a gravel area with raked lines. No people.", ""),
    ("b46", "A sunflower field with a wooden fence in front, tall sunflowers in grouped masses. No people.", BOLD),
    ("b47", "A cat sleeping curled up on a round cushion, tail wrapped around, plain background.", ""),
    ("b48", "Profile of a horse's head and neck, mane in grouped locks, plain background.", ""),
    ("b49", "A path through a bamboo grove, tall bamboo trunks in rows, stone lantern at the side. No people.", ""),
    ("b50", "A small waterfall over rocks with leafy foliage masses around it, a stream in front. No people.", DENSE),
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

def run_one(name, scene, variant, seed):
    pos = HEAD + scene + DISCIPLINE + variant
    wf = krea_wf(pos, f"penbatch50/{name}", seed)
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
    outdir = os.environ.get("GEN_OUTDIR", os.path.join("inputs", "batch50-2026-12-02"))
    os.makedirs(outdir, exist_ok=True)
    results = []
    for i, (name, scene, variant) in enumerate(SCENES):
        if wanted and name not in wanted:
            continue
        print("RUNNING", name, flush=True)
        r = run_one(name, scene, variant, 20261210 + i)
        results.append(r)
        print("RESULT", json.dumps(r, ensure_ascii=False), flush=True)
        for f in r.get("files", []):
            src = os.path.expanduser(f"~/ComfyUI/output/penbatch50/{f}")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(outdir, f))
    with open(os.path.join(outdir, "prompts.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    print("ALL DONE")

if __name__ == "__main__":
    main()
