# ExoFind (1D CNN)

A 1D convolutional neural network that looks for planet transits (small, repeated dips in a star’s brightness) in NASA K2 light curves.

**Status: in progress.** The first model works within its dataset but transfers poorly to other campaigns. A rebuild is under way.

## Data

Kaggle “Kepler Labelled Time Series” dataset. Despite its name, the data comes from **K2 Campaign 3**. It is heavily imbalanced: 42 planet-host examples against 5,615 others.

## Method

* Robust preprocessing: MAD scaling, with values clipped to the range −20 to 4
* 1D CNN trained with data augmentation
* 5-fold stratified cross-validation, repeated 3 times
* Logistic regression and random forest as baselines

## Results (mean over cross-validation)

|Model|Precision|Recall|F1|PR-AUC|
|-|-|-|-|-|
|Logistic regression|0.61|0.25|0.35|0.33|
|Random forest|0.00|0.00|0.00|0.53|
|CNN without augmentation|0.83|0.48|0.58|0.67|
|**CNN with augmentation**|**0.60**|**0.77**|**0.61**|**0.70**|

Precision, recall and F1 use a 0.5 threshold, at which the random forest flags no planets.

The CNN’s scores vary considerably between folds (PR-AUC standard deviation about 0.19), as there are very few positive examples.

### Ablation: augmentation

Using pooled out-of-fold predictions, precision at 75% recall was **0.76 with augmentation** and **0.53 without**.

## Test on other campaigns

The final model was tested on 150 confirmed K2 host stars and 300 non-hosts from campaigns 1, 2 and 4–8, at a 0.5 threshold.

||Flagged|Not flagged|
|-|-|-|
|Hosts|32|118|
|Non-hosts|27|273|

Recall fell to **0.21**, the false-alarm rate was 0.09 and ROC-AUC was 0.56, close to chance. Diagnostics found no processing bug. **The cross-validation scores should not be read as performance on new campaigns.**

## Next steps

* Rebuild on K2 archive data, phase-folding each signal on its catalogued period, with global and local views
* Add wrong-epoch control signals from the same stars, to reduce confounding between campaign and label
* Evaluate with held-out campaigns

## Running the demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

