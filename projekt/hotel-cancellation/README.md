Csudai Máté, Gács Klaudia, Ráday Gábor
# Predicting hotel booking cancellations: two hotels, two models

When a booking comes in, can we tell whether it will be cancelled? This project answers the question separately for a **city hotel in Lisbon** and a **resort hotel in the Algarve**, and compares the two models. Everything is in one notebook, [`hotel_cancellation.ipynb`](hotel_cancellation.ipynb), which follows the full path:

**raw data → exploratory analysis → leakage audit and cleaning → time-ordered validation → linear model and model ladder → diagnostics → one feedback loop → drift check → tuning → final test (used once)**

## Data

*Hotel Booking Demand*: N. Antonio, A. de Almeida, L. Nunes (2019), [Hotel booking demand datasets](https://doi.org/10.1016/j.dib.2018.11.126), *Data in Brief* 22, 41–49. Licence: CC BY 4.0.
It contains 119,390 bookings (32 columns) with arrival dates from July 2015 to August 2017. The target `is_canceled` is 1 if the booking was cancelled or the guest did not show up.

A copy of the file is in `data/hotel_bookings.csv`. If it is missing, the notebook downloads the public [TidyTuesday mirror](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11).

## Repository

```
hotel_cancellation.ipynb   main notebook (executed, with all outputs and figures)
src/hotel.py               loading, cleaning, time folds, model pipelines, metrics, day-block bootstrap
src/plots.py               figure style (claim titles, units, source line)
figures/                   every figure of the notebook as PNG, numbered in order
data/hotel_bookings.csv    the raw data
requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute hotel_cancellation.ipynb   # about 10 minutes on 2 CPU cores
```

All random seeds are fixed, so the numbers are reproducible.

## Approach

* **Moment of prediction: when the booking is made.** Each column was checked with the question *"would we know this when the booking comes in?"*. The outcome columns are excluded, and so are four columns that are filled in at or after arrival: assigned room, parking spaces, booking changes and country.
* **Split by time.** Arrivals from May to August 2017 (22,177 bookings) were locked away before any exploration and used once at the end. Development uses an expanding window of four three-month validation blocks covering a full year.
* **Metrics chosen in advance.** The primary metric is PR-AUC. ROC-AUC, Brier score, log loss, balanced accuracy and confusion matrices are reported as well. Every comparison is paired over the same folds.
* **Pre-registered decision rules.** A change is kept only if its mean paired gain exceeds its fold-to-fold standard deviation. The final model is the logistic regression unless XGBoost beats it by more than that. The threshold maximises balanced accuracy on out-of-fold predictions.
* **Models per hotel:** dummy, lead time only, a fairly set-up logistic regression (spline on lead time, one-hot categories, cyclical calendar), decision tree, random forest and XGBoost. Separate models per hotel are compared with a pooled model and with cross-hotel transfer.
* **Diagnostics:** calibration (overall and over time), residuals by segment × lead time and by block size, confident errors, SHAP.
* **Feedback loop:** the hypothesis that rooms booked as identical blocks cancel together, tested with a new `block_size` feature on the same folds.
* **Drift:** online-agency cancellations keep rising, tested with recency weighting of the training data.
* **Robustness and business use** (added after the final test, decided on the development folds only):
  * sensitivity to special requests, the column whose timing is uncertain;
  * the cost of excluding the country;
  * a twelve-fold re-check of every decision;
  * a level recalibration;
  * cost-based thresholds;
  * a newsvendor overbooking simulation.

## Results

Final test (arrivals May–August 2017):

| | City Hotel | Resort Hotel |
|---|---|---|
| final model (chosen by the rule) | logistic regression + block size | XGBoost, recency-weighted, tuned |
| PR-AUC of the final model | **0.818** | **0.742** |
| PR-AUC of lead time alone / of the base rate | 0.496 / 0.426 | 0.413 / 0.362 |
| ROC-AUC | 0.826 | 0.816 |
| recall / precision at the pre-set threshold | 66% / 74% | 75% / 61% |
| expected / actual cancellations over the test months | 94% | 77% |

Main findings:

1. **Lead time is the clearest single pattern** (22% of last-minute City Hotel bookings cancel, 96% of those made over a year ahead), and it holds within months and segments. It is not the only driver, though. Given the other columns, **special requests, deposit type and agent** add at least as much, and lead time matters far more in the Resort than in the City Hotel.
2. **A fairly set-up logistic regression is as good as Random Forest and XGBoost.** On the final test, logistic regression and XGBoost are tied in both hotels (bootstrap intervals of the difference include 0).
3. **The hotels follow different rules.** A model trained on one hotel loses up to 0.21 PR-AUC on the other. Pooling the data with a hotel column is still about as accurate as separate models.
4. **Drift.** The cancellation rate of online-agency bookings rises year after year, so every model under-predicts. The Resort's rate jumped from 26% to 36% in the test months. The models track daily ups and downs (daily correlation 0.98 City, 0.88 Resort), but the level needs regular recalibration.
5. **Non Refund bookings** (99% cancelled) look like tour-operator room blocks rather than individual guests. Without them, the City Hotel model still reaches PR-AUC 0.61, against 0.38 for lead time alone.
6. **The results are robust.** Without special requests, PR-AUC drops by about 0.05 but stays far above the baselines. On twelve monthly folds the final model choice holds in both hotels.
7. **Business value.** Overbooking by the model's daily forecast cuts the cost of cancellations by 78% (City) and 68% (Resort) in validation, against 59% and 50% for a flat historical rate. This assumes that an empty room costs the median daily rate and a walked guest twice that.

| | |
|---|---|
| ![lead time](figures/06_cancel_rate_by_lead_time.png) | ![model ladder](figures/21_model_ladder.png) |
| ![transfer](figures/22_transfer_matrix.png) | ![calibration over time](figures/27_calibration_over_time.png) |
| ![drift](figures/32_drift_online_ta.png) | ![daily expected vs actual](figures/38_test_daily_expected.png) |
| ![special requests](figures/40_special_requests_sensitivity.png) | ![overbooking](figures/44_overbooking_simulation.png) |

## Limitations

* There is no booking id, so group blocks are inferred from identical booking details.
* `country` is excluded on a suspicion of leakage that could not be verified. Adding it back would raise PR-AUC by 0.01–0.06, unevenly across folds, which looks more like leakage than signal.
* Special requests, the most valuable column, may sometimes be added after the booking. Even in the worst case, test PR-AUC would stay at about 0.79 (City) and 0.69 (Resort).
* The overbooking simulation rests on assumed costs and simplifies the booking process.
* Only two hotels and two years are covered, during a period of strong drift.
