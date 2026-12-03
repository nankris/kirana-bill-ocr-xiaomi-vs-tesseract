# Kaggle T4 driver for the GST invoice OCR experiment. Worker source is inlined as WORKER_SRC.
WORKER_SRC = '# Generic OCR worker: one model, one GPU, batch size 1, greedy.\n# Usage: python worker.py <model_key> <manifest.json> <out.jsonl> <tasks comma-sep>\n# manifest: [{"id":..., "path":...}, ...]. Appends one JSON line per (image, task).\nimport json, os, sys, time, traceback\nimport torch\nfrom PIL import Image\nfrom transformers import AutoModelForImageTextToText, AutoProcessor, StoppingCriteria, StoppingCriteriaList\nimport transformers\n\nMODEL_IDS = {\n    "xiaomi": "xiaomi-research/Xiaomi-OCR-0",\n    "minicpm": "openbmb/MiniCPM-OCR-1.0",\n    "granite": "ibm-granite/granite-docling-v2-500m",\n}\nXIAOMI_DOC = ("Extract all information from the main body of the document image and represent it "\n              "in markdown format, ignoring headers and footers. Tables should be expressed in OTSL "\n              "format, formulas in the document should be represented using LATEX format, and the "\n              "parsing should be organized according to the reading order.")\nKIE_KEYS = ["invoice_number", "invoice_date", "supplier_gstin", "buyer_gstin", "grand_total", "total_tax"]\nXIAOMI_KIE = ("Extract key information in the image\\n\\nPlease output the key information in JSON format "\n              "according to the following schema:\\n" + json.dumps({k: "" for k in KIE_KEYS}, indent=4))\nMINICPM_KIE = ("Extract the " + ", ".join(f\'"{k}"\' for k in KIE_KEYS) + ". Format the output as a JSON object with keys: "\n               + ", ".join(f\'"{k}"\' for k in KIE_KEYS) + \'. If an item is not in the image, use "###".\')\nPROMPTS = {\n    ("xiaomi", "doc"): XIAOMI_DOC, ("xiaomi", "kie"): XIAOMI_KIE,\n    ("minicpm", "doc"): "Text Recognition:", ("minicpm", "kie"): MINICPM_KIE,\n    ("granite", "doc"): "<doclang>",\n}\nMAX_NEW = {"doc": int(os.environ.get("VX_MAX_NEW", 4096)), "kie": 512}\nCAP_S = float(os.environ.get("VX_CAP_S", 120))\n\n\nCUDA = os.environ.get("VX_DEVICE", "cuda:0").startswith("cuda")\n\n\ndef _sync():\n    if CUDA:\n        torch.cuda.synchronize()\n\n\nclass TimeCap(StoppingCriteria):\n    def __init__(self, t0, cap):\n        self.t0, self.cap, self.hit = t0, cap, False\n    def __call__(self, input_ids, scores, **kw):\n        if time.time() - self.t0 > self.cap:\n            self.hit = True\n            return True\n        return False\n\n\ndef main():\n    key, manifest, out_path, tasks = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")\n    dev = os.environ.get("VX_DEVICE", "cuda:0")  # CUDA_VISIBLE_DEVICES selects the physical GPU\n    dtype = torch.float16 if dev.startswith("cuda") else torch.float32\n    mid = MODEL_IDS[key]\n    t_load = time.time()\n    processor = AutoProcessor.from_pretrained(mid)\n    model = AutoModelForImageTextToText.from_pretrained(mid, dtype=dtype).to(dev).eval()\n    load_s = time.time() - t_load\n    _sync()\n    print(f"[{key}] loaded {mid} in {load_s:.1f}s transformers={transformers.__version__} torch={torch.__version__} "\n          f"dev={dev} threads={torch.get_num_threads()}", flush=True)\n    items = json.load(open(manifest))\n    done = set()\n    if os.path.exists(out_path):\n        for l in open(out_path):\n            try:\n                r = json.loads(l); done.add((r["id"], r["task"]))\n            except Exception:\n                pass\n    # warm-up on first image (not recorded) so CUDA/kernels init does not pollute page 1 timing\n    warm = True\n    fout = open(out_path, "a")\n    for i, it in enumerate(items):\n        for task in tasks:\n            if (it["id"], task) in done:\n                continue\n            prompt = PROMPTS[(key, task)]\n            rec = {"model": key, "model_id": mid, "id": it["id"], "task": task, "prompt": prompt,\n                   "transformers": transformers.__version__, "dtype": str(dtype).replace("torch.", "")}\n            try:\n                if warm:\n                    _run(model, processor, key, it["path"], prompt, 16, dev, dtype, 60)\n                    warm = False\n                if CUDA:\n                    torch.cuda.reset_peak_memory_stats()\n                text, n_new, t_total, t_gen, timeout, extra = _run(model, processor, key, it["path"], prompt,\n                                                                  MAX_NEW[task], dev, dtype, CAP_S)\n                rec.update(text=text, new_tokens=n_new, sec_total=t_total, sec_generate=t_gen,\n                           tok_per_s=(n_new / t_gen if t_gen > 0 else None), timeout=timeout,\n                           hit_max_new=(n_new >= MAX_NEW[task]),\n                           peak_vram_gib=(torch.cuda.max_memory_allocated() / 2**30 if CUDA else None), device=dev, error=None, **extra)\n            except Exception as e:\n                traceback.print_exc()\n                rec.update(text="", error=repr(e)[:500])\n                if CUDA:\n                    torch.cuda.empty_cache()\n            rec["load_s"] = load_s\n            fout.write(json.dumps(rec, ensure_ascii=False) + "\\n"); fout.flush()\n            print(f"[{key}] {i+1}/{len(items)} {it[\'id\']} {task} tok={rec.get(\'new_tokens\')} "\n                  f"s={rec.get(\'sec_total\', 0):.2f} to={rec.get(\'timeout\')} err={rec[\'error\']}", flush=True)\n\n\ndef _run(model, processor, key, path, prompt, max_new, dev, dtype, cap):\n    _sync()\n    t0 = time.time()  # includes image load + preprocessing\n    image = Image.open(path).convert("RGB")\n    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]\n    extra = {}\n    if key == "granite":\n        def prep(fine):\n            return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,\n                                                 return_tensors="pt", processor_kwargs={"fine_route": fine}\n                                                 ).to(dev, dtype=dtype)\n        inputs = prep(False)\n        fine = bool(model.model.predict_fine_route(inputs["pixel_values"], inputs["pixel_attention_mask"])[0])\n        if fine:\n            inputs = prep(True)\n        extra["fine_route"] = fine\n    else:\n        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,\n                                               return_dict=True, return_tensors="pt").to(dev)\n        if "pixel_values" in inputs:\n            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)\n    extra["input_tokens"] = int(inputs["input_ids"].shape[1])\n    cap_c = TimeCap(t0, cap)\n    _sync()\n    tg = time.time()\n    with torch.inference_mode():\n        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,\n                             stopping_criteria=StoppingCriteriaList([cap_c]))\n    _sync()\n    t_gen = time.time() - tg\n    new = out[:, inputs["input_ids"].shape[1]:]\n    if key == "granite":\n        text = processor.decode(new[0], skip_special_tokens=False)\n        text = text.removesuffix(processor.tokenizer.eos_token)\n    else:\n        text = processor.batch_decode(new, skip_special_tokens=True)[0]\n    t_total = time.time() - t0\n    return text, int(new.shape[1]), t_total, t_gen, cap_c.hit, extra\n\n\nif __name__ == "__main__":\n    main()\n'
import json, os, random, subprocess, sys, time, collections
PILOT = False
MODELS = ["xiaomi"]          # e.g. ["xiaomi", "minicpm"]
W = "/kaggle/working"
TMP = "/kaggle/tmp"
os.makedirs(W, exist_ok=True); os.makedirs(TMP, exist_ok=True)
LOG = open(f"{W}/log.txt", "a")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def sh(c, timeout=1800):
    log("$", c)
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout)
    log(r.stdout[-2500:], r.stderr[-2500:])
    return r


T0 = time.time()
sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("python -V; pip list 2>/dev/null | grep -iE '^(torch|torchvision|transformers|huggingface.hub|tokenizers) '")
sh("pip install -q huggingface_hub 2>&1 | tail -2")
from huggingface_hub import hf_hub_download

REPO = "Divya52/indian-gst-invoices"
syn = [json.loads(l) for l in open(hf_hub_download(REPO, "synthetic/metadata.jsonl", repo_type="dataset"))]
reg = [json.loads(l) for l in open(hf_hub_download(REPO, "regional/metadata.jsonl", repo_type="dataset"))]
rng = random.Random(0)
cells = collections.defaultdict(list)
for x in syn:
    if x["split"] == "test":
        cells[(x["layout"], x["level"])].append(x)
per_cell = 1 if PILOT else 8
sample = []
for k in sorted(cells):
    xs = sorted(cells[k], key=lambda r: r["id"])
    rng.shuffle(xs)
    for x in xs[:per_cell]:
        sample.append(dict(x, config="synthetic"))
deva = sorted([x for x in reg if x.get("script") == "deva"], key=lambda r: r["id"])
deva = deva[:1] if PILOT else deva[:20]
sample += [dict(x, config="regional") for x in deva]
if PILOT:
    sample = [s for s in sample if s["layout"] in ("handwritten", "thermal") and s["level"] == "photo"][:2] + sample[-1:]
log("sample n =", len(sample))
for s in sample:
    s["path"] = hf_hub_download(REPO, f"{s['config']}/{s['file_name']}", repo_type="dataset")
json.dump([{k: v for k, v in s.items()} for s in sample], open(f"{W}/sample_meta.json", "w"), ensure_ascii=False)
manifest = f"{TMP}/manifest.json"
json.dump([{"id": s["id"], "path": s["path"]} for s in sample], open(manifest, "w"))

# ---- Tesseract baseline (CPU) ----
sh("apt-get -qq update >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get -qq install -y tesseract-ocr tesseract-ocr-hin >/dev/null 2>&1; tesseract --version | head -1; tesseract --list-langs", 900)
with open(f"{W}/raw_tesseract.jsonl", "w") as f:
    for s in sample:
        t = time.time()
        r = subprocess.run(["tesseract", s["path"], "stdout", "-l", "eng+hin", "--psm", "3"],
                           capture_output=True, text=True, timeout=300)
        f.write(json.dumps({"model": "tesseract", "id": s["id"], "task": "doc", "text": r.stdout,
                            "sec_total": time.time() - t, "error": (r.stderr[-300:] if r.returncode else None)},
                           ensure_ascii=False) + "\n")
log("tesseract done")

# ---- GPU models: one venv per transformers version, one process per model, one GPU per process ----
open(f"{TMP}/worker.py", "w").write(WORKER_SRC)
TF = {"xiaomi": "transformers==5.17.0", "minicpm": "transformers==5.25.1", "granite": "transformers==5.25.1"}
venvs = {}  # transformers version -> PYTHONPATH prefix (Kaggle python has no ensurepip, so no venv)
for m in MODELS:
    v = TF[m]
    d = f"{TMP}/tf_{v.split('==')[1].replace('.', '_')}"
    if v not in venvs:
        sh(f"pip install -q --no-deps --target {d} '{v}' 2>&1 | tail -3", 1200)
        r = sh(f"PYTHONPATH={d} python -c 'import transformers,torch,tokenizers,huggingface_hub as h;print(transformers.__version__,torch.__version__,tokenizers.__version__,h.__version__)'")
        if r.returncode != 0:
            log("no-deps import failed; installing deps into target too")
            sh(f"pip install -q --target {d} '{v}' 2>&1 | tail -3", 1200)
            sh(f"PYTHONPATH={d} python -c 'import transformers,torch;print(transformers.__version__,torch.__version__)'")
        venvs[v] = f"PYTHONPATH={d}"
import torch
ngpu = torch.cuda.device_count()
log("gpus:", ngpu)
procs = []
# Single model (xiaomi): shard the manifest across all visible GPUs so the 114-page run fits ~30 min.
mf = json.load(open(manifest))
shards = max(ngpu, 1)
for g in range(shards):
    json.dump(mf[g::shards], open(f"{TMP}/manifest_{g}.json", "w"))
for g in range(shards):
    m = MODELS[0]
    cmd = (f"{venvs[TF[m]]} python {TMP}/worker.py {m} {TMP}/manifest_{g}.json {W}/raw_{m}_g{g}.jsonl "
           f"{'doc,kie' if m != 'granite' else 'doc'} > {W}/worker_{m}_g{g}.log 2>&1")
    log(f"GPU{g}:", m, len(mf[g::shards]), "pages")
    procs.append(subprocess.Popen(f"CUDA_VISIBLE_DEVICES={g} bash -c \"{cmd}\"", shell=True))
for p in procs:
    p.wait()
for g in range(shards):
    sh(f"tail -3 {W}/worker_{MODELS[0]}_g{g}.log")
json.dump({"pilot": PILOT, "n": len(sample), "models": MODELS, "gpus": ngpu, "shards": shards,
           "wall_min": (time.time() - T0) / 60}, open(f"{W}/run_info.json", "w"))
log("ALL DONE in", (time.time() - T0) / 60, "min")
