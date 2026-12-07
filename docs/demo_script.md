# Live demo script (Week 4 presentation)

**Public URL:** https://team22-airline-satisfaction.streamlit.app

**Offline backup reports** (one per preset, no internet needed):
- `reports/demo_backup/preset_1.html`
- `reports/demo_backup/preset_2.html`
- `reports/demo_backup/preset_3.html`

## Before the talk

- Day before: copy the three backup files to the presenting laptop's desktop and to a USB stick. With Wi-Fi off, open each file in a browser and confirm that the verdict, the waterfall image and the inputs table display.
- 15 minutes before: open the public URL and keep the tab open. Click Preset 1 once to warm up the explainer.

## Sequence

| # | Action | Speaker line |
|---|---|---|
| 1 | Click **Preset 3: Economy, Personal Trip (Dissatisfied)** | "A confident Neutral or Dissatisfied: the score is below 0.1%. A personal trip and low Wifi and Online Boarding ratings dominate the waterfall." |
| 2 | Click **Preset 1: Business Class (Satisfied)** | "The opposite case: a confident Satisfied at 99.8%. Business travel and Online Boarding drive it." |
| 3 | Click **Preset 2: Economy, Business Trip (Borderline / At-Risk)** | "A Borderline case at 48.9%, in the riskiest segment: a business trip in Economy. Being a first-time customer pushes down, Wifi and In-flight Service push up, and rule R2 treats this passenger as at-risk." |
| 4 | On Preset 2, set **In-flight Wifi Service** from 4 to 5 | "One rating step is enough here: Wifi from 4 to 5 moves the score to 99.5% and the verdict flips to Satisfied." |
| 5 | Open the expander **Not used by the final model (removed by feature selection)** | "The pipeline still needs these six inputs, but feature selection (CappedRFECV, 20 features kept) removed them, so changing them does not change the prediction." |
| 6 | Click **Download HTML Report (Backup)** | "Every prediction can be saved as a self-contained HTML report with the same verdict, waterfall and inputs." |

**Recorded live flip (Preset 2):** `In-flight Wifi Service` 4 → 5 gives P = 0.9947 (`99.5%`); the verdict becomes `Satisfied` and the band becomes High confidence.

## If the live app fails

Open the backup files in this order: `preset_3.html`, `preset_1.html`, `preset_2.html`. Say the same lines; skip steps 4 and 5.

## Access check from another device

Phone, Wi-Fi off (mobile data only), private browser window, signed out of Streamlit and GitHub. Open the URL, click Preset 2, confirm `48.9%`, the waterfall image and a working report download.

- Date of check: _not yet done (fill in after deployment)_
- Result: _pending_
