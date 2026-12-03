# Can a 0.8B OCR model read an Indian GST invoice?

*Xiaomi-OCR-0 versus Tesseract 5 on 114 synthetic bills, including 20 Hindi pages, measured on two Tesla T4s.*

## The post that started this

[Xiaomi's OCR-0 announcement](https://x.com/XiaomiTech_/status/2116154468358316380) (2,853 likes and 156,644 impressions when I checked the post on 3 December 2026) made me want a practical answer: can this 0.8B open model pull the fields I would actually need from an Indian GST invoice? A follow-up [CORD receipt bake-off](https://x.com/0xironyAditya/status/2116258747614167378) reported 23/23 lines; that is the author's number, not mine. I ran a field-extraction test of my own.

## Setup

I used [Xiaomi-OCR-0](https://huggingface.co/xiaomi-research/Xiaomi-OCR-0) (Apache 2.0) through Transformers 5.17.0, in float16, with greedy decoding. Each page was run twice: once with the model's document prompt (markdown transcription of the page body), and once with its key-information prompt and a JSON schema for `invoice_number`, `invoice_date`, `supplier_gstin`, `buyer_gstin`, `grand_total`, and `total_tax`. Document generation was capped at 4,096 new tokens and KIE at 512; a 120-second generation cap was in place and was never hit. The baseline was Tesseract 5.3.4 (Apache 2.0) with the `eng+hin` language data and page-segmentation mode 3, producing full-page text. MiniCPM-OCR was not run.

Hardware was a Kaggle session with two Tesla T4 GPUs (15,360 MiB each, driver 580.178.04), PyTorch 2.11.0+cu130, and Python 3.13.16. Tesseract ran on the CPU first. Xiaomi was then sharded across the two GPUs, 57 pages each. Xiaomi model load was 20.86 seconds per GPU; a short warm-up on the first image was not recorded as page time. Peak allocated VRAM was 2.18 GiB. The whole session took 35.6 minutes of wall-clock time (`wall_min` 35.623 in `results/run_info.json`). There were 0 errors, 0 timeouts, and 0 pages that hit the token cap.

The sample is from [Divya52/indian-gst-invoices](https://huggingface.co/datasets/Divya52/indian-gst-invoices), licensed CC BY 4.0. These invoices are synthetic, with invented but checksum-valid GSTINs; they are not real shop bills or phone photos I collected. I drew up to eight test-split pages per layout (classic, minimal, thermal, handwritten bill book) and capture level (clean, scan, photo), using a fixed shuffle with seed 0. The test split only has seven handwritten-clean and seven handwritten-scan pages, so the synthetic set is 94 pages, not 96. I added the first 20 regional pages with `script == "deva"` (Hindi / Devanagari), taken in sorted id order from the regional config. The dataset card notes that the regional translations have not yet been checked by a native speaker.

Two different metrics are in the tables, and they are not interchangeable. For Tesseract and for Xiaomi's document transcription, a field is counted as found if the ground-truth value appears anywhere in the output after the scorer's normalisation (whitespace, case, Indian grouping commas, and dates). For Xiaomi KIE, a field counts only when the JSON value is an exact match after the same normalisation. Buyer GSTIN is scored only when the label has one (82 of 94 synthetic pages, 19 of 20 Hindi pages). Line-item recall is the share of labelled taxable values found as numbers in the text, averaged per page. Total tax in the label is the sum of CGST, SGST, and IGST. Page times include image loading and inference, and exclude Xiaomi model load and warm-up.

## Results

Official harness scores:

| Subset | Method | Invoice number | Date | Supplier GSTIN | Buyer GSTIN | Grand total |
|---|---|---:|---:|---:|---:|---:|
| Synthetic (94) | Tesseract, found in text | 66/94 | 51/94 | 40/94 | 29/82 | 81/94 |
| Synthetic (94) | Xiaomi, document text | 86/94 | 55/94 | 40/94 | 69/82 | 92/94 |
| Synthetic (94) | Xiaomi, KIE exact | 93/94 | 88/94 | 52/94 | 46/82 | 33/94 |
| Hindi regional (20) | Tesseract, found in text | 16/20 | 13/20 | 2/20 | 4/19 | 17/20 |
| Hindi regional (20) | Xiaomi, document text | 17/20 | 14/20 | 11/20 | 10/19 | 18/20 |
| Hindi regional (20) | Xiaomi, KIE exact | 20/20 | 18/20 | 5/20 | 3/19 | 6/20 |

![Official field accuracy on synthetic and Hindi pages](results/field_accuracy_overview.png)

Xiaomi KIE JSON parsed on 114/114 pages. Official exact-match on `total_tax` was 18/94 synthetic and 2/20 Hindi. When the label had no buyer GSTIN, the KIE field was empty or a recognised null on 12/12 synthetic pages and 1/1 Hindi page.

The official KIE grand-total score is misleading on its own. I inspected all 61 official synthetic misses and all 14 official Hindi misses. Every one of them was a string such as `Rs. 1,22,905.00` whose amount matches the ground-truth total once the currency prefix is removed. The official parser strips non-numeric characters but keeps the period in `Rs.`, which produces an invalid number (for example `.122905.00`) and scores a miss. Thermal pages were the exception: all 24 synthetic thermal totals were emitted as bare numbers and scored 24/24. If those `Rs.` prefixes are accepted as the same amount, the KIE grand total is 94/94 synthetic and 20/20 Hindi. That is an inspection of the failed cases, not a second official metric. The tables and charts use the official scorer.

Total tax is a real error, not just a prefix issue. After the same currency-prefix check, only 12 further synthetic pages and 2 further Hindi pages would match. Of the remaining official misses, 51 synthetic pages and 14 Hindi pages returned exactly half of the labelled total tax, which is also the CGST and the SGST amount on those invoices; the model appears to have copied one tax component rather than the sum.

Date and invoice number are stronger. The only official KIE invoice-number miss was a one-digit typo on a handwritten photo page (`202629/01584` predicted, `202627/01584` in the label). Of the six official synthetic KIE date misses, five were the correct day written as `01 Sep 2025` or similar, which the date parser does not accept; one was a genuine wrong date (`2020-02-07` predicted, `2026-02-02` in the label). Xiaomi's document transcription missed the date on 39 synthetic pages, and on 34 of those the KIE field still matched. The transcription often writes the date in a form the text scorer does not parse, so the lower document-text date rate is partly a format issue.

GSTIN is the other weak field. Xiaomi KIE got the supplier GSTIN exact on 52/94 synthetic and 5/20 Hindi pages; all 42 synthetic misses were nonempty wrong values, not blanks. The scorer counted 21 GSTIN-field values that were not in the ground truth, across 16 synthetic pages, and 10 such values across 9 Hindi pages. This includes malformed or other nonempty strings, not only plausible GSTINs. In document text, Tesseract and Xiaomi both found the supplier GSTIN on 40/94 synthetic pages; on Hindi pages Xiaomi found it in the transcription on 11/20, Tesseract on 2/20. Tesseract produced a GSTIN-pattern string absent from the label on 9 synthetic pages and 1 Hindi page; Xiaomi document text did so on 1 synthetic page and 1 Hindi page.

Mean per-page recall of line-item taxable amounts in document text was 1.00 for Xiaomi on all 114 pages, and 0.7286 (synthetic) / 0.7333 (Hindi) for Tesseract. Mean per-page recall of Devanagari supplier names and line-item descriptions was 0.6067 for Tesseract and 0.2042 for Xiaomi document text; across those 20 pages that is 38/60 strings for Tesseract and 13/60 for Xiaomi. Tesseract is finding more of the Hindi words, even though it barely finds Hindi GSTINs.

![Core-field rates by layout and capture level](results/field_accuracy_by_layout.png)

The layout chart averages the official scores for invoice number, date, supplier GSTIN, and grand total. Xiaomi KIE looks unusually strong on thermal pages because those totals were emitted without a `Rs.` prefix and passed the official parser; the other layouts are pulled down by that official total miss. By capture level, Tesseract falls off on photo pages (invoice number 7/32, supplier GSTIN 7/32, line-item recall 0.2339). Xiaomi document text is more stable on photos (invoice number 30/32, grand total 32/32).

![Four example pages, with ground truth, Xiaomi KIE, and Tesseract](results/hard_examples_grid.png)

The grid shows a handwritten photo, a classic photo, a thermal photo, and a Hindi handwritten photo, all from the CC BY 4.0 dataset. On the first of these, Xiaomi KIE is one digit off the invoice number. On the classic photo it writes `Rs. 3,51,656.00` for a labelled total of 351656.0, which the official scorer rejects.

### Timings

| Method | Pages | Mean s/page | Median s/page | Min | Max | Sum (s) |
|---|---:|---:|---:|---:|---:|---:|
| Tesseract, all pages | 114 | 1.316 | 1.328 | 0.201 | 3.104 | 150.01 |
| Tesseract, synthetic | 94 | 1.315 | 1.323 | 0.201 | 3.104 | 123.615 |
| Tesseract, Hindi | 20 | 1.320 | 1.393 | 0.205 | 2.569 | 26.394 |
| Xiaomi document, all pages | 114 | 24.895 | 23.111 | 8.975 | 49.072 | 2838.001 |
| Xiaomi document, synthetic | 94 | 25.081 | 23.335 | 12.227 | 46.790 | 2357.645 |
| Xiaomi document, Hindi | 20 | 24.018 | 22.194 | 8.975 | 49.072 | 480.356 |
| Xiaomi KIE, all pages | 114 | 6.046 | 6.153 | 4.643 | 7.244 | 689.190 |
| Xiaomi KIE, synthetic | 94 | 6.049 | 6.165 | 4.643 | 7.244 | 568.601 |
| Xiaomi KIE, Hindi | 20 | 6.029 | 6.067 | 5.007 | 6.961 | 120.588 |

If both Xiaomi prompts are run on each page, the summed page time is a mean of 30.94 seconds and a median of 29.65 seconds (3,527.19 seconds across 114 pages). That is not a wall-clock number: the two GPUs ran 57 pages each in parallel, and the session as a whole finished in 35.6 minutes including setup, Tesseract, and model load. Xiaomi document transcription averaged 21.09 tokens/s (mean 524.1 new tokens per page); KIE averaged 19.56 tokens/s (mean 116.1 new tokens).

## Takeaways

- Xiaomi KIE is very good at invoice number and date on this sample (93/94 and 88/94 official exact matches on synthetic pages; 20/20 and 18/20 on Hindi), with only one genuine invoice-number typo and one genuine wrong date in the official misses I checked.
- The official KIE grand-total score of 33/94 (and 6/20 on Hindi) is almost entirely a `Rs.` prefix that the official parser does not accept. Every official miss still contained the correct amount. Thermal pages, which used bare numbers, scored 24/24.
- Total tax is not a prefix problem. Official exact-match was 18/94 and 2/20, and most of the remaining errors are a single GST component (half of the labelled tax) rather than the sum.
- GSTIN extraction remains weak, including nonempty wrong values in the KIE JSON. Finding a GSTIN-shaped string in page text is also unreliable, for Tesseract and for Xiaomi transcription, especially on Hindi pages.
- Tesseract is far cheaper on a T4-class box (median 1.328 s/page versus 6.153 s for KIE and 23.111 s for Xiaomi document text) and finds more of the Devanagari strings, but it collapses on the photo subset. Xiaomi's document text contained every labelled line-item amount (mean recall 1.00) and almost every synthetic grand total (92/94).

## Caveats & what I'd do next

These invoices are synthetic. Layout, typography, and the photo/scan filters are not a substitute for consented photos of real kirana bills, thermal tape, or handwriting. The Hindi subset is only 20 pages, taken as the first Devanagari items rather than a full stratification, and the dataset author has not had a native speaker check the regional text. I did not run MiniCPM-OCR or any other 2026 OCR model in this session.

The two metrics answer different questions. A value found somewhere in page text is not the same as a field correctly assigned in JSON, and an official JSON miss can still be the right amount with a currency prefix. I would tighten the numeric parser, add GSTIN checksum validation, and check tax arithmetic (CGST + SGST + IGST against `total_tax`, and taxable + tax against the grand total) before treating KIE output as an extracted record. I would also add real bills, and only then talk about whether a 0.8B model is enough to read a shop invoice end to end.

## Reproduce

The code, official scores, raw outputs, and charts are in this repository. `run.py` is the Kaggle script that produced the run (Tesseract, then Xiaomi-OCR-0 on two T4s). After downloading kernel outputs into a directory that contains `sample_meta.json` and the `raw_*.jsonl` files:

```bash
python score.py kout-full results
python charts.py kout-full results '["syn_0_00059","syn_0_01402","syn_0_00333","reg_000"]'
```

The four example images used in the grid can be fetched from the CC BY 4.0 dataset (`Divya52/indian-gst-invoices`) into `kout-full/imgs/<id>.jpg`. Measured numbers are in [`results/summary.json`](results/summary.json) and [`results/per_image.csv`](results/per_image.csv). Raw model outputs are in [`results/raw_tesseract.jsonl`](results/raw_tesseract.jsonl) and [`results/raw_xiaomi.jsonl`](results/raw_xiaomi.jsonl).


## Repository contents

- `run.py`, `worker.py`: the script used for the reported Kaggle T4 run, and the Xiaomi worker it inlines.
- `score.py`, `charts.py`: official scorer and the charts above.
- `results/`: official `summary.json`, `per_image.csv`, raw JSONL outputs, `run_info.json`, and charts.
- `results/sample_meta.json`: the 114-page sample (ids, layouts, labels). Image bytes are not included except the four CC BY 4.0 examples used in the grid, under `results/examples/`.
- `draft.md`: the same write-up as this README.

To rebuild charts from the published results:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python score.py results results
python charts.py results results '["syn_0_00059","syn_0_01402","syn_0_00333","reg_000"]'
```

`charts.py` looks for example images at `<kout_dir>/imgs/<id>.jpg`. Copy `results/examples/*.jpg` there if you want the grid regenerated.

A Kaggle GPU rerun needs Tesseract 5 with Hindi data, PyTorch with CUDA, and `transformers==5.17.0` for Xiaomi-OCR-0, as in `run.py`. Change the Kaggle kernel id in any metadata you add; this repository does not include a kernel slug.

## Licences

This repository's experiment code is released under the MIT License. Xiaomi-OCR-0 and Tesseract are Apache-2.0. The invoice images and labels come from [Divya52/indian-gst-invoices](https://huggingface.co/datasets/Divya52/indian-gst-invoices), CC BY 4.0; the four example photographs in `results/examples/` and in the grid are from that dataset.
