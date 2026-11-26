# Trafficability forecasting - model comparison

Test period **2024-01-01 - 2025-12-24** (724 rolling forecast origins), never seen during training or model selection.


## Headline: test RMSE (kPa RCI)

| model                         | h=1   | h=3   | h=7   | skill@7 (%) |
|-------------------------------|------:|------:|------:|------------:|
| TCN                           |  5.77 | 12.90 | 19.89 |       23.50 |
| Ensemble(top3)                |  5.82 | 13.09 | 20.54 |       21.10 |
| N-BEATS                       |  6.15 | 13.50 | 20.68 |       20.50 |
| TFT                           |  6.05 | 12.83 | 21.18 |       18.60 |
| GRU                           |  6.14 | 13.98 | 21.85 |       16.00 |
| Ridge                         |  6.31 | 13.86 | 21.92 |       15.70 |
| ARIMAX-Fourier (DHR)          |  5.69 | 13.88 | 22.16 |       14.80 |
| BiGRU-Attn                    |  7.28 | 15.64 | 22.39 |       14.00 |
| LSTM                          |  7.05 | 15.46 | 22.58 |       13.20 |
| Transformer                   |  6.09 | 13.88 | 22.61 |       13.10 |
| LightGBM(linear)              |  6.23 | 14.48 | 23.87 |        8.20 |
| RandomForest                  |  6.55 | 14.93 | 23.89 |        8.20 |
| ExtraTrees                    |  6.84 | 15.54 | 24.03 |        7.60 |
| LightGBM                      |  6.33 | 14.51 | 24.84 |        4.50 |
| ARIMA                         |  5.78 | 14.53 | 24.89 |        4.30 |
| Persistence                   |  6.71 | 15.16 | 26.02 |        0.00 |
| TFT P10 (safe rule)           |  7.78 | 17.06 | 26.98 |       -3.70 |
| BiGRU-Attn(q)                 |  7.40 | 17.16 | 28.63 |      -10.00 |
| Climatology                   | 35.60 | 35.47 | 34.73 |      -33.50 |
| BiGRU-Attn(q) P10 (safe rule) | 13.25 | 30.28 | 46.59 |      -79.10 |
| SeasonalNaive365              | 54.22 | 54.08 | 53.62 |     -106.10 |


## Trafficability decision quality (tracked heavy / MBT)

| model                         | GO/SLOW-GO/NO-GO accuracy % | macro F1 % | NO-GO recall % |
|-------------------------------|----------------------------:|-----------:|---------------:|
| ExtraTrees                    |                        91.0 |       76.3 |           80.4 |
| Ensemble(top3)                |                        91.6 |       76.0 |           83.5 |
| RandomForest                  |                        91.2 |       75.6 |           81.7 |
| Transformer                   |                        91.3 |       75.5 |           82.6 |
| TFT                           |                        90.9 |       75.4 |           80.0 |
| LightGBM                      |                        90.7 |       75.0 |           80.9 |
| Ridge                         |                        91.0 |       75.0 |           79.6 |
| LSTM                          |                        90.2 |       74.8 |           78.7 |
| TCN                           |                        91.0 |       74.8 |           83.0 |
| GRU                           |                        91.3 |       74.7 |           83.9 |
| BiGRU-Attn                    |                        90.3 |       74.5 |           79.6 |
| BiGRU-Attn(q) P10 (safe rule) |                        90.5 |       74.3 |           93.0 |
| N-BEATS                       |                        90.6 |       74.2 |           79.6 |
| LightGBM(linear)              |                        90.5 |       74.1 |           80.4 |
| BiGRU-Attn(q)                 |                        89.2 |       72.3 |           76.1 |
| ARIMAX-Fourier (DHR)          |                        89.4 |       71.8 |           74.8 |
| ARIMA                         |                        87.0 |       67.8 |           73.5 |
| TFT P10 (safe rule)           |                        90.7 |       67.5 |           93.5 |
| Climatology                   |                        89.8 |       65.8 |           79.6 |
| SeasonalNaive365              |                        86.0 |       62.7 |           80.4 |
| Persistence                   |                        88.5 |       61.7 |           86.5 |


## Best model per horizon

- **h=1**: ARIMAX-Fourier (DHR) - RMSE 5.69 kPa, MAE 2.54, R2 0.9941, skill vs persistence +15.2%
- **h=3**: TFT - RMSE 12.83 kPa, MAE 5.90, R2 0.9702, skill vs persistence +15.4%
- **h=7**: TCN - RMSE 19.89 kPa, MAE 11.97, R2 0.9283, skill vs persistence +23.5%
