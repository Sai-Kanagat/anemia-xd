# Data access

No images are redistributed in this repository. Each dataset must be obtained from its official host under its own licence. Place files as shown, then run `python scripts/00_verify_data.py` (checks file counts and SHA-256 manifests).

| Code | Dataset | Official host | Licence (as stated on host, checked 2026-11-25) | Access route | Expected location |
|---|---|---|---|---|---|
| EDA | Eyes-defy-anemia (Dimauro et al., 2022) | https://doi.org/10.21227/t5s2-4j73 | Creative Commons Attribution | IEEE DataPort: log in with an IEEE account; needs an IEEE DataPort subscription ($40/month individual) or IEEE Society membership (free subscription) | `data/raw/eyes_defy_anemia/` |
| MR | Dataset for Non-Invasive Anemia Screening Using Conjunctiva, Palm, and Nail-Bed Images (Girija, Kaur, Sekhar, 2026) | https://doi.org/10.21227/n7km-nr64 | Creative Commons Attribution | IEEE DataPort, same as above; file `Dataset.7z` (1018.69 MB) | `data/raw/manav_rachna/` |
| GH | Application of Machine Learning in Detecting Iron Deficiency Anemia Using Conjunctiva image Dataset from Ghana (Appiahene, Asare, Donkoh, 2022) | https://doi.org/10.17632/nt7r8hv2pz.1 | CC BY 4.0 | Mendeley Data, open download (`https://data.mendeley.com/public-api/zip/nt7r8hv2pz/download/1`) | `data/raw/ghana_nt7r8hv2pz/` |
| CPA | CP-AnemiC (Asare, Appiahene, Donkoh) | https://doi.org/10.17632/m53vz6b7fx | none stated for the data | Withdrawn on Mendeley (versions 1 and 2 not available). **Not used.** | n/a |

## Step by step: IEEE DataPort

1. Go to https://ieee-dataport.org and click "Create Free Account" (or log in with an existing IEEE account).
2. If you are an IEEE Society member, logging in activates a free DataPort subscription. Otherwise go to https://ieee-dataport.org/subscribe and buy one month of the individual subscription.
3. Open each dataset page (links above), click the dataset file under "Dataset Files", and download.
4. Unzip into the locations above without renaming files.
5. Cite each dataset with its DOI. CC BY requires attribution and a note of any changes (we crop, colour-normalise and resize; this is stated in the paper).

## Alternative for EDA (unofficial, use with care)

A third-party Kaggle upload (`harshwardhanfartale/eyes-defy-anemia`) redistributes the data. CC BY allows redistribution, but the copy's integrity cannot be checked against the original. If it is used, we record its SHA-256 manifest and re-run the full analysis on the official copy before submission.
