# Can a 0.8B OCR model read an Indian GST invoice?

A field-extraction comparison of Xiaomi-OCR-0 and Tesseract on synthetic Indian GST invoices.

**Write-up:** *Can a 0.8B OCR model read an Indian GST invoice?* (draft, not yet published) on [Tech in General](https://nandigamharikrishna.substack.com). The [draft](draft.md) contains the detailed analysis.

## Question

How well do document transcription and structured key-information extraction recover useful invoice fields, and how does a conventional OCR baseline compare?

## Setup

The sample contains 94 synthetic test pages across classic, minimal, thermal and handwritten layouts and clean, scan and photo capture levels, plus 20 Hindi regional pages. The synthetic sample uses a fixed shuffle with seed 0; the Hindi pages are the first Devanagari items in sorted order. The source is [Divya52/indian-gst-invoices](https://huggingface.co/datasets/Divya52/indian-gst-invoices). These are generated invoices, not real shop bills. Sample identifiers and labels are in [results/sample_meta.json](results/sample_meta.json).

The recorded run used two Tesla T4 GPUs, Tesseract 5.3.4 with English and Hindi data, and Xiaomi-OCR-0 with Transformers 5.17.0, float16 and greedy decoding. Xiaomi used a document transcription prompt and a separate JSON extraction prompt, with respective caps of 4,096 and 512 new tokens and a 120-second generation cap. See [draft.md](draft.md) and [results/run_info.json](results/run_info.json) for run details.

## Results

The following counts are from [draft.md](draft.md); the underlying per-page scores and aggregate rates are in [results/per_image.csv](results/per_image.csv) and [results/summary.json](results/summary.json). Text scores indicate whether the value occurs anywhere in the transcription; KIE scores require the correct JSON field. Buyer GSTIN is scored only when present in the label.

| Subset | Method | Invoice number | Date | Supplier GSTIN | Buyer GSTIN | Grand total |
|---|---|---:|---:|---:|---:|---:|
| Synthetic | Tesseract text | 66/94 | 51/94 | 40/94 | 29/82 | 81/94 |
| Synthetic | Xiaomi text | 86/94 | 55/94 | 40/94 | 69/82 | 92/94 |
| Synthetic | Xiaomi KIE | 93/94 | 88/94 | 52/94 | 46/82 | 33/94 |
| Hindi | Tesseract text | 16/20 | 13/20 | 2/20 | 4/19 | 17/20 |
| Hindi | Xiaomi text | 17/20 | 14/20 | 11/20 | 10/19 | 18/20 |
| Hindi | Xiaomi KIE | 20/20 | 18/20 | 5/20 | 3/19 | 6/20 |

The grand-total KIE result is affected by a scorer defect: `Rs.` prefixes fail numeric parsing. The draft reports that inspecting the misses found the correct amounts after removing that prefix. Total tax and GSTIN still have substantive errors. The charts show the original scores.

![Field accuracy by subset](results/field_accuracy_overview.png)

## Reproduce

From a fresh clone, install Python dependencies in a virtual environment. The following CPU-only commands rebuild the tables and charts from the committed metadata and raw outputs into a separate directory, without inference, images, or a paid API:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install matplotlib pillow
python score.py results outputs/rebuilt
python charts.py results outputs/rebuilt
```

For inference, install the packages in [requirements.txt](requirements.txt), including a CUDA-compatible PyTorch build, and install the external Tesseract executable with `eng` and `hin` language data. Obtain the dataset separately and unpack it with its `synthetic/` and `regional/` directories under `DATASET_DIR`; model weights must also be available through Hugging Face or its local cache. This step needs CUDA GPUs and may require network access to obtain the dataset and model; no paid API is used. It uses the committed sample rather than resampling:

```bash
pip install -r requirements.txt
python run.py --dataset-dir "$DATASET_DIR" --output-dir outputs/run
python score.py outputs/run outputs/scored
python charts.py outputs/run outputs/scored
```

Set `DATASET_DIR` to the local dataset root before running. The output directory must be new or empty. Timings and potentially model outputs can differ across hardware and package versions. The original two-GPU run was not rerun during this review.

## Repository layout

- `run.py`, `worker.py`: inference driver and model worker.
- `score.py`, `charts.py`: historical scoring and chart generation.
- `results/`: sample metadata, raw outputs, scores and aggregate charts.
- `draft.md`: detailed write-up and analysis.

## Licences

The code is MIT licensed; see [LICENSE](LICENSE). The [Xiaomi-OCR-0 model card](https://huggingface.co/xiaomi-research/Xiaomi-OCR-0) and Tesseract state Apache-2.0; the [dataset card](https://huggingface.co/datasets/Divya52/indian-gst-invoices) states CC BY 4.0. Dataset labels are included in the sample metadata and retain their source licence. Invoice images and model weights are not redistributed. The dataset and model card licences are recorded from the existing write-up; verify the current cards before redistribution.

## Caveats

The pages are synthetic, from a single seeded sample, and the Hindi subset is small and selected in sorted order rather than stratified. Regional translations were not checked by a native speaker according to the dataset card. No other OCR model was evaluated. Text presence and correct field assignment are different metrics. The historical scorer rejects currency prefixes and some date formats, so the reported KIE totals and dates undercount correct values. GSTINs and tax arithmetic need validation before using extracted fields. Reproduction of inference depends on separately obtained data, weights, software and GPUs; the CPU rebuild only checks scoring of the recorded outputs.
