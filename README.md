# Fake Receipt Detector

A course project that combines image analysis and receipt arithmetic to flag receipts that may have been AI-generated or edited. The Gradio demo accepts a receipt photo and shows a verdict, both branch scores, and a short explanation.

- **Pixel branch.** A ConvNeXt-Tiny model scores 384 × 384 crops for visual signs of generation or editing.
- **Logic branch.** EasyOCR extracts text and recognition confidence from receipt images. The parser looks for item prices, subtotal, tax, and total when those fields are readable. A gradient-boosted classifier learns from arithmetic gaps, missing fields, and OCR confidence.
- **Fusion.** A weighted average combines the two scores. The fusion notebook selects the weight and decision threshold on validation receipts before evaluating on the test splits.

## Run the demo

1. Sign in to Google Drive with the same account you use in Colab. Add a shortcut to the team's shared `receipt-detector` folder directly under **My Drive**. The notebooks default to `/content/drive/MyDrive/receipt-detector`.
2. Check that the shared folder contains `logic.py` and that its `models/` subfolder contains `pixel.pt`, `logic.joblib`, and `fusion.json`. Use the team's matching model files and fusion settings. If `logic.py` is missing, ask the logic-branch owner for the copy used during training. Its source is also embedded in the third code cell of [logic.ipynb](logic.ipynb).
3. Open [demo.ipynb in Colab](https://colab.research.google.com/github/Damandeep02/receipt-detector/blob/main/demo.ipynb). Select a GPU runtime if available and run **Cells 1–3**, then **Cell 5** to launch Gradio. Cell 4 is a separate experiment for validating an optional arithmetic rule. Cell 3 loads that rule if `models/math_rule.json` is present.
4. Open the Gradio link and upload a sample receipt without personal details. The notebook launches with `share=True`, which creates a public link for the running session.

## Reproduce training and evaluation

| Order | Notebook | What it does |
| --- | --- | --- |
| 1 | [Data](data.ipynb) | Standardizes receipt images, keeps real/edited pairs in the same split, freezes `manifest.csv`, and creates simulated recaptures for validation and test. Reuse the frozen manifest if it already exists. |
| 2 | [Pixel](pixel.ipynb) | Trains the image model on a Colab GPU and exports `models/pixel.pt` and `scores_pixel.csv`. A later section covers optional fine-tuning on phone photos. |
| 2 | [Logic](logic.ipynb) | Caches OCR, trains on the manifest's `train` split, and exports `features_logic.csv`, `scores_logic.csv`, and `models/logic.joblib`. This branch can run alongside the pixel branch. |
| 3 | [Fusion](fusion_eval.ipynb) | Joins both branch scores by receipt ID, tunes the weighted average and threshold on validation data, and saves `models/fusion.json`, `scores_all.csv`, and `results_auc.csv`. |
| 4 | [Data, Parts 6–8](data.ipynb) | Scores the mini set when available, generates evaluation tables and figures, and records the detector's largest errors. |

The repository contains the notebooks. Images, trained weights, and generated reports live in the shared Drive. Rebuilding the data from scratch requires access to [GPT4o-Receipt](https://huggingface.co/datasets/Scam-AI/gpt4o-receipt) and [AIForge-Doc v1](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v1). The data notebook reads the Hugging Face token from the Colab secret `HF_TOKEN`.

Both score files use `id` and one score column, `p_pixel` or `p_logic`. Write access is needed to save artifacts directly to the team folder. On a read-only mount, the logic notebook saves to the Colab runtime and offers a `logic-results.zip` download. Download it before disconnecting.

## Interpret the results

Use `results.csv` in the shared Drive to compare the pixel, logic, and fused models on clean receipts, simulated recaptures, and different fake types. The evaluation also reports results on the phone-photo mini set when scores are available. See `fig_recapture.png`, `fig_faketype.png`, and `errors_top10.csv` for the plots and error analysis.

Faded or tilted text can create false arithmetic discrepancies, and an edited receipt can still add up correctly. The demo output is a screening signal for further review.
