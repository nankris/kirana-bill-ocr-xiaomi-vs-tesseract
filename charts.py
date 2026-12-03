# Charts from results/summary.json + raw outputs. Usage: .venv/bin/python charts.py <kout_dir> <results_dir>
import json, sys, textwrap, os, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

K, R = sys.argv[1], sys.argv[2]
S = json.load(open(f"{R}/summary.json"))["results"]
LAYOUTS = ["classic", "minimal", "thermal", "handwritten"]
SYSTEMS = [("tesseract:doc", "Tesseract 5 (full text)", "f"), ("xiaomi:doc", "Xiaomi-OCR-0 (Document)", "f"),
           ("minicpm:doc", "MiniCPM-OCR 1.0 (page text)", "f"),
           ("xiaomi:kie", "Xiaomi-OCR-0 (KIE JSON)", "k"), ("minicpm:kie", "MiniCPM-OCR 1.0 (KIE JSON)", "k")]
SYSTEMS = [s for s in SYSTEMS if s[0] in S]
COLORS = ["#8c8c8c", "#e8710a", "#1a73e8", "#b04a00", "#0b3d91"]
FIELDS = ["invoice_number", "invoice_date", "supplier_gstin", "grand_total"]

def _caption_font(size):
    candidates = [
        "/usr/share/fonts/truetype/sand-box/google/Mukta/Mukta-Regular.ttf",
        "/usr/share/fonts/truetype/sand-box/google/Noto Sans Devanagari/NotoSansDevanagari-VariableFont_wdth,wght.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return font_manager.FontProperties(fname=path, size=size)
    return font_manager.FontProperties(family="DejaVu Sans", size=size)



def core(d, kind):
    # mean of the 4 core fields that every model/mode is scored on
    vals = [d.get(f"{kind}_{f}") for f in FIELDS]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else 0


fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axes[0]
w = 0.8 / len(SYSTEMS)
for i, (key, label, kind) in enumerate(SYSTEMS):
    ys = [core(S[key].get(f"layout={l}", {}), kind) * 100 for l in LAYOUTS]
    xs = [j + (i - (len(SYSTEMS) - 1) / 2) * w for j in range(len(LAYOUTS))]
    ax.bar(xs, ys, w, label=label, color=COLORS[i % len(COLORS)])
ax.set_xticks(range(len(LAYOUTS))); ax.set_xticklabels([f"{l}\n(n={S[SYSTEMS[0][0]][f'layout={l}']['n']})" for l in LAYOUTS])
ax.set_ylim(0, 105); ax.set_ylabel("% of key fields correct")
ax.set_title("Core fields (invoice no., date, supplier GSTIN, grand total) by layout")
ax.legend(fontsize=8, loc="lower left"); ax.grid(axis="y", alpha=.3)
ax = axes[1]
LEV = ["clean", "scan", "photo"]
for i, (key, label, kind) in enumerate(SYSTEMS):
    ax.plot(LEV, [core(S[key].get(f"level={l}", {}), kind) * 100 for l in LEV], marker="o", color=COLORS[i % len(COLORS)], label=label)
ax.set_ylim(0, 105); ax.set_title("Same, by capture level"); ax.grid(alpha=.3)
fig.text(0.01, 0.01, "Synthetic Indian GST invoices (Divya52/indian-gst-invoices, CC BY 4.0), test split. Text modes: field found anywhere in the "
         "output after normalisation. KIE: exact match of the JSON field.", fontsize=7, color="#555")
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig(f"{R}/field_accuracy_by_layout.png", dpi=150)
print("saved chart")

# ---- hard-example grid ----
meta = {m["id"]: m for m in json.load(open(f"{K}/sample_meta.json"))}
raw = {}
for path in sorted(glob.glob(f"{K}/raw_*.jsonl")):
    for l in open(path):
        x = json.loads(l)
        raw[(x["model"], x["id"], x["task"])] = x
picks = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None
if not picks:
    hard = [i for i, m in meta.items() if m["config"] == "synthetic" and m["layout"] in ("handwritten", "thermal") and m["level"] == "photo"]
    picks = sorted(hard)[:3] + [sorted(i for i, m in meta.items() if m["config"] == "regional")[0]]
fig, axes = plt.subplots(2, 4, figsize=(18, 11), gridspec_kw={"height_ratios": [1.3, 1]})
for c, pid in enumerate(picks[:4]):
    m = meta[pid]; L = json.loads(m["label"])
    path = f"{K}/imgs/{pid}.jpg"
    try:
        axes[0, c].imshow(Image.open(path))
    except Exception:
        axes[0, c].text(0.5, 0.5, "image not saved", ha="center")
    axes[0, c].set_title(f"{pid}: {m['layout']} / {m['level']}" + (" / Hindi" if m["config"] == "regional" else ""), fontsize=9)
    axes[0, c].axis("off")
    gt = f"GT: inv {L['invoice_number']} | {L['invoice_date']} | sup {L['supplier']['gstin']} | total {L['totals']['grand_total']}"
    lines = [gt, ""]
    k = raw.get(("xiaomi", pid, "kie"))
    if k:
        lines.append("Xiaomi KIE: " + k["text"].replace("\n", " ")[:260])
    k = raw.get(("minicpm", pid, "kie"))
    if k:
        lines.append("MiniCPM KIE: " + k["text"].replace("\n", " ")[:260])
    t = raw.get(("tesseract", pid, "doc"))
    if t:
        lines.append("Tesseract (first 200 chars): " + " ".join(t["text"].split())[:200])
    axes[1, c].axis("off")
    font = _caption_font(7.5)
    axes[1, c].text(0, 1, "\n".join(textwrap.fill(s, 52) for s in lines), va="top", fontproperties=font)
plt.tight_layout()
plt.savefig(f"{R}/hard_examples_grid.png", dpi=110)
print("saved grid", picks)


# ---- overall field accuracy: synthetic vs Hindi ----
FIELD_LABELS = [
    ("invoice_number", "Invoice no."),
    ("invoice_date", "Date"),
    ("supplier_gstin", "Supplier GSTIN"),
    ("buyer_gstin", "Buyer GSTIN"),
    ("grand_total", "Grand total"),
]
SUBSETS = [("synthetic_all", "Synthetic"), ("hindi_regional", "Hindi regional")]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
w = 0.8 / max(len(SYSTEMS), 1)
for ax, (skey, stitle) in zip(axes, SUBSETS):
    for i, (key, label, kind) in enumerate(SYSTEMS):
        d = S[key].get(skey, {})
        ys = []
        for f, _ in FIELD_LABELS:
            v = d.get(f"{kind}_{f}")
            ys.append((v * 100) if v is not None else 0)
        xs = [j + (i - (len(SYSTEMS) - 1) / 2) * w for j in range(len(FIELD_LABELS))]
        ax.bar(xs, ys, w, label=label, color=COLORS[i % len(COLORS)])
    n = S[SYSTEMS[0][0]][skey]["n"]
    ax.set_xticks(range(len(FIELD_LABELS)))
    ax.set_xticklabels([lab for _, lab in FIELD_LABELS], rotation=15, ha="right")
    ax.set_ylim(0, 105)
    ax.set_title(f"{stitle} (n={n})")
    ax.grid(axis="y", alpha=.3)
axes[0].set_ylabel("% of pages (official scorer)")
axes[0].legend(fontsize=8, loc="lower left")
fig.text(0.01, 0.01, "Official harness scores. Text modes: field found anywhere in the output after normalisation. "
         "KIE: exact match of the JSON field. Buyer GSTIN is scored only when the label has one. "
         "A 'Rs.' prefix on a numeric KIE total fails the official parser; see the write-up.",
         fontsize=7, color="#555")
plt.tight_layout(rect=(0, 0.05, 1, 1))
plt.savefig(f"{R}/field_accuracy_overview.png", dpi=150)
print("saved overview")
