# Pharmacy — daily ATC-group sales

Source: Milan Zdravković, *Pharma sales data* (Kaggle).  
Built from ~600,000 POS lines at one pharmacy, 2014–2019, resampled daily.  
Licence: CC BY-NC 4.0 (fine for a student project; not for commercial resale).

`salesdaily.csv` is the published daily file. Calendra scores six WHO ATC groups:

| Code | Display name | Role in the mix |
|------|----------------|-----------------|
| N02BE | Paracetamol-class | High volume, everyday |
| M01AB / M01AE / N02BA | NSAID / aspirin-class | Medium volume |
| N05B | Anxiolytics | Steady nervous-system demand |
| R06 | Antihistamines | Seasonal (hay-fever) |

Hypnotics (N05C) and asthma inhalers (R03) are **not** in the shop: they are mostly zero in a 28-day window.

Train: 11 Sep 2018 → 10 Sep 2019  
Test: 11 Sep 2019 → 8 Oct 2019  
`as_of`: 9 Oct 2019  

Winner: Ridge regression, volume-weighted test WAPE **39.74%**.
