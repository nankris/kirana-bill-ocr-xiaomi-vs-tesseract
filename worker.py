# Generic OCR worker: one model, one GPU, batch size 1, greedy.
# Usage: python worker.py <model_key> <manifest.json> <out.jsonl> <tasks comma-sep>
# manifest: [{"id":..., "path":...}, ...]. Appends one JSON line per (image, task).
import json, os, sys, time, traceback
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, StoppingCriteria, StoppingCriteriaList
import transformers

MODEL_IDS = {
    "xiaomi": "xiaomi-research/Xiaomi-OCR-0",
    "minicpm": "openbmb/MiniCPM-OCR-1.0",
    "granite": "ibm-granite/granite-docling-v2-500m",
}
XIAOMI_DOC = ("Extract all information from the main body of the document image and represent it "
              "in markdown format, ignoring headers and footers. Tables should be expressed in OTSL "
              "format, formulas in the document should be represented using LATEX format, and the "
              "parsing should be organized according to the reading order.")
KIE_KEYS = ["invoice_number", "invoice_date", "supplier_gstin", "buyer_gstin", "grand_total", "total_tax"]
XIAOMI_KIE = ("Extract key information in the image\n\nPlease output the key information in JSON format "
              "according to the following schema:\n" + json.dumps({k: "" for k in KIE_KEYS}, indent=4))
MINICPM_KIE = ("Extract the " + ", ".join(f'"{k}"' for k in KIE_KEYS) + ". Format the output as a JSON object with keys: "
               + ", ".join(f'"{k}"' for k in KIE_KEYS) + '. If an item is not in the image, use "###".')
PROMPTS = {
    ("xiaomi", "doc"): XIAOMI_DOC, ("xiaomi", "kie"): XIAOMI_KIE,
    ("minicpm", "doc"): "Text Recognition:", ("minicpm", "kie"): MINICPM_KIE,
    ("granite", "doc"): "<doclang>",
}
MAX_NEW = {"doc": int(os.environ.get("VX_MAX_NEW", 4096)), "kie": 512}
CAP_S = float(os.environ.get("VX_CAP_S", 120))


CUDA = os.environ.get("VX_DEVICE", "cuda:0").startswith("cuda")


def _sync():
    if CUDA:
        torch.cuda.synchronize()


class TimeCap(StoppingCriteria):
    def __init__(self, t0, cap):
        self.t0, self.cap, self.hit = t0, cap, False
    def __call__(self, input_ids, scores, **kw):
        if time.time() - self.t0 > self.cap:
            self.hit = True
            return True
        return False


def main():
    key, manifest, out_path, tasks = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
    dev = os.environ.get("VX_DEVICE", "cuda:0")  # CUDA_VISIBLE_DEVICES selects the physical GPU
    dtype = torch.float16 if dev.startswith("cuda") else torch.float32
    mid = MODEL_IDS[key]
    t_load = time.time()
    processor = AutoProcessor.from_pretrained(mid)
    model = AutoModelForImageTextToText.from_pretrained(mid, dtype=dtype).to(dev).eval()
    load_s = time.time() - t_load
    _sync()
    print(f"[{key}] loaded {mid} in {load_s:.1f}s transformers={transformers.__version__} torch={torch.__version__} "
          f"dev={dev} threads={torch.get_num_threads()}", flush=True)
    items = json.load(open(manifest))
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            try:
                r = json.loads(l); done.add((r["id"], r["task"]))
            except Exception:
                pass
    # warm-up on first image (not recorded) so CUDA/kernels init does not pollute page 1 timing
    warm = True
    fout = open(out_path, "a")
    for i, it in enumerate(items):
        for task in tasks:
            if (it["id"], task) in done:
                continue
            prompt = PROMPTS[(key, task)]
            rec = {"model": key, "model_id": mid, "id": it["id"], "task": task, "prompt": prompt,
                   "transformers": transformers.__version__, "dtype": str(dtype).replace("torch.", "")}
            try:
                if warm:
                    _run(model, processor, key, it["path"], prompt, 16, dev, dtype, 60)
                    warm = False
                if CUDA:
                    torch.cuda.reset_peak_memory_stats()
                text, n_new, t_total, t_gen, timeout, extra = _run(model, processor, key, it["path"], prompt,
                                                                  MAX_NEW[task], dev, dtype, CAP_S)
                rec.update(text=text, new_tokens=n_new, sec_total=t_total, sec_generate=t_gen,
                           tok_per_s=(n_new / t_gen if t_gen > 0 else None), timeout=timeout,
                           hit_max_new=(n_new >= MAX_NEW[task]),
                           peak_vram_gib=(torch.cuda.max_memory_allocated() / 2**30 if CUDA else None), device=dev, error=None, **extra)
            except Exception as e:
                traceback.print_exc()
                rec.update(text="", error=repr(e)[:500])
                if CUDA:
                    torch.cuda.empty_cache()
            rec["load_s"] = load_s
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
            print(f"[{key}] {i+1}/{len(items)} {it['id']} {task} tok={rec.get('new_tokens')} "
                  f"s={rec.get('sec_total', 0):.2f} to={rec.get('timeout')} err={rec['error']}", flush=True)


def _run(model, processor, key, path, prompt, max_new, dev, dtype, cap):
    _sync()
    t0 = time.time()  # includes image load + preprocessing
    image = Image.open(path).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    extra = {}
    if key == "granite":
        def prep(fine):
            return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                 return_tensors="pt", processor_kwargs={"fine_route": fine}
                                                 ).to(dev, dtype=dtype)
        inputs = prep(False)
        fine = bool(model.model.predict_fine_route(inputs["pixel_values"], inputs["pixel_attention_mask"])[0])
        if fine:
            inputs = prep(True)
        extra["fine_route"] = fine
    else:
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to(dev)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
    extra["input_tokens"] = int(inputs["input_ids"].shape[1])
    cap_c = TimeCap(t0, cap)
    _sync()
    tg = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                             stopping_criteria=StoppingCriteriaList([cap_c]))
    _sync()
    t_gen = time.time() - tg
    new = out[:, inputs["input_ids"].shape[1]:]
    if key == "granite":
        text = processor.decode(new[0], skip_special_tokens=False)
        text = text.removesuffix(processor.tokenizer.eos_token)
    else:
        text = processor.batch_decode(new, skip_special_tokens=True)[0]
    t_total = time.time() - t0
    return text, int(new.shape[1]), t_total, t_gen, cap_c.hit, extra


if __name__ == "__main__":
    main()
