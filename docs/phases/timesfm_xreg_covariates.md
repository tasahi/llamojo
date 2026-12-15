# TimesFM 2.5 XReg Exogenous Covariate Wrapper (Gap 4)

## 1. Overview

Because the **TimesFM 2.5** transformer backbone is univariate, [`python/llamojo/timesfm.py`](../../python/llamojo/timesfm.py) implements an **XReg (External Regressor)** ridge-regression residual wrapper inside `TimesFM.forecast(...)`:

1. **Covariate Alignment**:
   - `known_covariates` of shape `(T+H,)`, `(K, T+H)`, or `(B, K, T+H)` are used directly across history and horizon.
   - `past_covariates` of shape `(T,)`, `(P, T)`, or `(B, P, T)` are forecast forward by `prediction_length` using univariate `TimesFM.forecast(...)` and concatenated with `known_covariates`.
2. **Standardized Ridge Fit (`_fit_predict_ridge`)**:
   - Standardizes each covariate feature on observed historical steps (`mean`, `std`) and solves $(X^T X + \alpha I) w = X^T (y - \bar{y})$ (`ridge_alpha = 1.0`).
3. **Residual Forecasting**:
   - Subtracts $\hat{y}_{\text{cov, hist}}$ from `context`, runs the native Mojo `TimesFMForecaster` on the residuals, and adds $\hat{y}_{\text{cov, fut}}$ back across `.data`, `.point`, `.median`, and `.quantile(q)`.

## 2. Usage

```python
from llamojo import load_lqm

with load_lqm("models/timesfm_2.5_200m_q8_0.gguf") as model:
    fc = model.forecast(context, prediction_length=24, known_covariates=x_cov)
```
