### Use `masaq-eqra` inside `Eqratech_Hussein_Hiyassat_Project`

You can reuse this repo from the Eqratech project without copying files by installing it as a **local editable dependency**.

#### 1) From inside Eqratech project (recommended: activate its venv first)

```bash
cd /Users/husseinhiyassat/fractal/Eqratech_Hussein_Hiyassat_Project
python3 -m pip install -e /Users/husseinhiyassat/masaq-eqra
```

#### 2) Run the analyzer from Eqratech

Option A (console script):

```bash
masaq-eqra-analyze \
  /Users/husseinhiyassat/masaq-eqra/MASAQ.csv \
  /Users/husseinhiyassat/masaq-eqra/quran-simple-clean.txt \
  /Users/husseinhiyassat/masaq-eqra/pred_full.csv \
  /Users/husseinhiyassat/masaq-eqra/diff_full.csv \
  --scope full --tokenizer masaq_align --sync-window 2 --eval-mode union
```

Option B (module):

```bash
python3 -m analyze_quran_to_masaq \
  /Users/husseinhiyassat/masaq-eqra/MASAQ.csv \
  /Users/husseinhiyassat/masaq-eqra/quran-simple-clean.txt \
  /Users/husseinhiyassat/masaq-eqra/pred_full.csv \
  /Users/husseinhiyassat/masaq-eqra/diff_full.csv \
  --scope full --tokenizer masaq_align --sync-window 2 --eval-mode union
```

#### Notes
- `data/*.csv` paths are resolved relative to `analyze_quran_to_masaq.py`, so it works when run from any directory.
- `vendor.fvafk` is bundled as part of this repo for reproducibility.

