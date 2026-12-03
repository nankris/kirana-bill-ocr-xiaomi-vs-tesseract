# Scores raw outputs downloaded from Kaggle. Usage: python score.py <kout_dir> <results_dir>
import json, re, sys, os, glob, unicodedata, collections, statistics as st

K, R = sys.argv[1], sys.argv[2]
os.makedirs(R, exist_ok=True)
meta = {m["id"]: m for m in json.load(open(f"{K}/sample_meta.json"))}
raw = []
for f in sorted(glob.glob(f"{K}/raw_*.jsonl")):
    raw += [json.loads(l) for l in open(f)]

GSTIN_RE = re.compile(r"\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]")
NUM_RE = re.compile(r"(?<![\d.])-?\d[\d,]*(?:\.\d+)?")
DATE_RES = [(re.compile(r"(?<!\d)(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{4})(?!\d)"), "dmy"),
            (re.compile(r"(?<!\d)(\d{4})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})(?!\d)"), "ymd")]


def nfc(s):
    return unicodedata.normalize("NFC", s or "")


def dates_in(text):
    out = set()
    for rx, kind in DATE_RES:
        for m in rx.finditer(text):
            a, b, c = m.groups()
            y, mo, d = (c, b, a) if kind == "dmy" else (a, b, c)
            out.add(f"{int(y):04d}-{int(mo):02d}-{int(d):02d}")
    return out


def nums_in(text):
    vals = set()
    for m in NUM_RE.finditer(text.replace("₹", " ")):
        s = m.group().replace(",", "")
        try:
            vals.add(round(float(s), 2))
        except ValueError:
            pass
    return vals


def has_num(vals, x):
    return any(abs(v - x) < 0.006 for v in vals)


def compact(s):
    return re.sub(r"\s+", "", nfc(s)).upper()


def inv_found(text, inv):
    t = re.sub(r"\s*([/\-])\s*", r"\1", text)
    return re.search(r"(?<![0-9A-Za-z])" + re.escape(inv) + r"(?![0-9A-Za-z])", t, re.I) is not None


def gt_fields(m):
    L = json.loads(m["label"])
    t = L.get("totals") or {}
    tax = round(sum((t.get(k) or 0) for k in ("cgst", "sgst", "igst")), 2)
    return {"invoice_number": L.get("invoice_number"), "invoice_date": L.get("invoice_date"),
            "supplier_gstin": (L.get("supplier") or {}).get("gstin"), "buyer_gstin": (L.get("buyer") or {}).get("gstin"),
            "grand_total": t.get("grand_total"), "total_tax": tax,
            "items": [i.get("taxable_value") for i in L.get("line_items") or [] if i.get("taxable_value") is not None],
            "deva_strings": [s for s in [(L.get("supplier") or {}).get("name")] + [i.get("description") for i in L.get("line_items") or []]
                             if s and re.search(r"[ऀ-ॿ]", s)]}


def score_text(text, g):
    up = compact(text)
    vals = nums_in(text)
    r = {"f_invoice_number": inv_found(text, g["invoice_number"]),
         "f_invoice_date": g["invoice_date"] in dates_in(text),
         "f_supplier_gstin": g["supplier_gstin"] in up,
         "f_buyer_gstin": (g["buyer_gstin"] in up) if g["buyer_gstin"] else None,
         "f_grand_total": has_num(vals, g["grand_total"]),
         "line_item_recall": (sum(has_num(vals, x) for x in g["items"]) / len(g["items"])) if g["items"] else None}
    if g["deva_strings"]:
        r["deva_string_recall"] = sum(compact(s) in up for s in g["deva_strings"]) / len(g["deva_strings"])
    gt_g = {x for x in (g["supplier_gstin"], g["buyer_gstin"]) if x}
    found = set(GSTIN_RE.findall(up))
    r["n_gstin_like"] = len(found)
    r["n_gstin_not_in_gt"] = len(found - gt_g)
    return r


def parse_json(text):
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < 0:
        return None
    try:
        return json.loads(t[i:j + 1])
    except Exception:
        return None


def to_float(v):
    if v is None:
        return None
    s = re.sub(r"[^\d.\-]", "", str(v).replace(",", ""))
    try:
        return round(float(s), 2)
    except ValueError:
        return None


def empty(v):
    return v is None or str(v).strip() in ("", "###", "null", "None", "N/A", "Unregistered", "UNREGISTERED")


def score_kie(text, g):
    j = parse_json(text)
    r = {"kie_json_ok": j is not None}
    j = j or {}
    for k in ("invoice_number", "supplier_gstin", "buyer_gstin"):
        p, gt = j.get(k), g[k]
        if gt is None:
            r["k_" + k] = None
            r["k_" + k + "_null_ok"] = empty(p)
        else:
            r["k_" + k] = (not empty(p)) and compact(str(p)) == compact(gt)
    p = j.get("invoice_date")
    r["k_invoice_date"] = (not empty(p)) and (g["invoice_date"] in dates_in(str(p)))
    for k in ("grand_total", "total_tax"):
        pv = to_float(j.get(k))
        r["k_" + k] = pv is not None and abs(pv - g[k]) < 0.006
    gt_g = {x for x in (g["supplier_gstin"], g["buyer_gstin"]) if x}
    pred_g = {compact(str(j.get(k))) for k in ("supplier_gstin", "buyer_gstin") if not empty(j.get(k))}
    r["kie_gstin_not_in_gt"] = len(pred_g - gt_g)
    return r


rows = []
for x in raw:
    m = meta[x["id"]]
    g = gt_fields(m)
    row = {"id": x["id"], "model": x["model"], "task": x["task"], "config": m["config"], "layout": m["layout"],
           "level": m["level"], "script": m.get("script", "latn"), "sec_total": x.get("sec_total"),
           "new_tokens": x.get("new_tokens"), "tok_per_s": x.get("tok_per_s"), "peak_vram_gib": x.get("peak_vram_gib"),
           "timeout": x.get("timeout"), "hit_max_new": x.get("hit_max_new"), "error": x.get("error")}
    row.update(score_kie(x.get("text") or "", g) if x["task"] == "kie" else score_text(x.get("text") or "", g))
    rows.append(row)

cols = []
for r in rows:
    for k in r:
        if k not in cols:
            cols.append(k)
import csv
with open(f"{R}/per_image.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return (round(sum(xs) / len(xs), 4), len(xs)) if xs else (None, 0)


def agg(rs):
    out = {"n": len(rs)}
    keys = [k for k in cols if k.startswith(("f_", "k_", "line_item", "deva", "kie_json"))]
    for k in keys:
        v, n = mean(r.get(k) for r in rs)
        if n:
            out[k] = v; out[k + "_n"] = n
    for k in ("n_gstin_not_in_gt", "kie_gstin_not_in_gt"):
        vs = [r[k] for r in rs if r.get(k) is not None]
        if vs:
            out[k + "_total"] = sum(vs); out[k + "_images_with_any"] = sum(v > 0 for v in vs)
    secs = [r["sec_total"] for r in rs if r.get("sec_total") is not None and not r.get("error")]
    if secs:
        out["sec_mean"] = round(st.mean(secs), 3); out["sec_median"] = round(st.median(secs), 3)
    vr = [r["peak_vram_gib"] for r in rs if r.get("peak_vram_gib")]
    if vr:
        out["peak_vram_gib_max"] = round(max(vr), 3)
    tps = [r["tok_per_s"] for r in rs if r.get("tok_per_s")]
    if tps:
        out["tok_per_s_mean"] = round(st.mean(tps), 2)
    out["errors"] = sum(1 for r in rs if r.get("error"))
    out["timeouts"] = sum(1 for r in rs if r.get("timeout"))
    out["hit_max_new"] = sum(1 for r in rs if r.get("hit_max_new"))
    return out


summary = collections.defaultdict(dict)
for (mod, task) in sorted({(r["model"], r["task"]) for r in rows}):
    rs = [r for r in rows if r["model"] == mod and r["task"] == task]
    key = f"{mod}:{task}"
    summary[key]["synthetic_all"] = agg([r for r in rs if r["config"] == "synthetic"])
    summary[key]["hindi_regional"] = agg([r for r in rs if r["config"] == "regional"])
    for lay in sorted({r["layout"] for r in rs}):
        summary[key][f"layout={lay}"] = agg([r for r in rs if r["config"] == "synthetic" and r["layout"] == lay])
    for lev in sorted({r["level"] for r in rs}):
        summary[key][f"level={lev}"] = agg([r for r in rs if r["config"] == "synthetic" and r["level"] == lev])
    for lay in sorted({r["layout"] for r in rs}):
        for lev in sorted({r["level"] for r in rs}):
            sub = [r for r in rs if r["config"] == "synthetic" and r["layout"] == lay and r["level"] == lev]
            if sub:
                summary[key][f"cell={lay}/{lev}"] = agg(sub)
info = {}
if os.path.exists(f"{K}/run_info.json"):
    info = json.load(open(f"{K}/run_info.json"))
json.dump({"run_info": info, "results": summary}, open(f"{R}/summary.json", "w"), indent=1)
print(json.dumps({k: v["synthetic_all"] for k, v in summary.items()}, indent=1))
