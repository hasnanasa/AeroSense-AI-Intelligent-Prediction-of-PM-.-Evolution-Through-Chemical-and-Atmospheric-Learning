# Predicting PM₂.₅ Evolution Through Chemical and Atmospheric Intelligence

### A Data-Driven Approach to Understanding and Predicting Short-Term Air Pollution Dynamics

**Project type:** Master's-level Artificial Intelligence and Data Science project  
**Domain:** Environmental AI · Air Quality Prediction · Machine Learning  
**Study area:** Tetouan, Morocco  
**Dataset period:** January 2020 – December 2025  
**Temporal resolution:** Hourly  
**Main objective:** Predict the next-hour variation of PM₂.₅ concentration.

---

## 1. Project Overview

Air pollution is a complex environmental phenomenon. Its concentration changes over time under the influence of multiple interacting factors, including chemical species, particulate components, atmospheric transport, and meteorological conditions.

Monitoring air pollution tells us what is happening at a given moment. However, understanding how pollution evolves is equally important.

This project investigates how artificial intelligence can use chemical and atmospheric information to predict the short-term evolution of fine particulate matter (PM₂.₅).

Rather than predicting only the next concentration value, the system focuses on the **variation in PM₂.₅ concentration from one hour to the next**.

It aims to answer a simple but important question:

> Given the current pollution conditions, chemical information, and atmospheric context, will PM₂.₅ concentration increase or decrease during the next hour, and by how much?

To investigate this question, we developed an hourly dataset, studied relationships between chemical components and PM₂.₅, engineered predictive features, trained machine-learning models, and evaluated their performance through several experiments.

The final system compares two approaches:

- **Ridge Regression:** a linear reference model.
- **HistGradientBoostingRegressor:** a nonlinear machine-learning model.

The results show that the nonlinear model provides better predictive performance on the available test dataset.

---

## 2. The Scientific Problem

### 2.1 What is PM₂.₅?

PM₂.₅ refers to fine particulate matter consisting of airborne particles with aerodynamic diameters of 2.5 micrometres or less.

These particles are important indicators of air quality because they can remain suspended in the atmosphere and penetrate deeply into the respiratory system.

PM₂.₅ is not a single chemical substance. It is a complex mixture that can contain:

- Organic particulate matter.
- Black carbon.
- Sulfates.
- Nitrates.
- Ammonium.
- Mineral dust.
- Sea salt.
- Other unidentified material.

Its concentration can change due to emissions, atmospheric transformations, transport, dispersion, and removal processes.

### 2.2 Why predict PM₂.₅ evolution?

A conventional monitoring system provides a measurement of current pollution.

A predictive system provides additional information about its possible near-future evolution.

For example:

- Is the concentration expected to increase?
- Is it expected to decrease?
- How large might the change be?

This project therefore focuses on short-term PM₂.₅ dynamics rather than treating pollution as a static quantity.

### 2.3 Main research question

**Can chemical information, previous PM₂.₅ behavior, and atmospheric information be combined to predict the next-hour variation in PM₂.₅ concentration?**

### 2.4 Research objectives

1. Construct a structured hourly dataset containing PM₂.₅, chemical species, and atmospheric information.
2. Investigate statistical relationships between chemical components and PM₂.₅.
3. Examine the contribution of atmospheric information, particularly wind speed.
4. Develop features that represent both chemical concentrations and their temporal variations.
5. Train and compare linear and nonlinear prediction models.
6. Evaluate prediction accuracy and directional performance.
7. Investigate whether model performance remains consistent across different time periods and pollution conditions.

---

## 3. Dataset and Data Organization

### 3.1 Study area

The dataset used for model development represents **Tetouan, Morocco**.

This distinction is important: although the working CSV file has historically been named `Casablanca_PM25_Complete_Dataset.csv`, the study area represented by the dataset used in this project is Tetouan.

The dataset contains hourly observations covering six calendar years.

### 3.2 Dataset dimensions

| Property | Description |
|---|---|
| Study area | Tetouan, Morocco |
| Start date | 2020-01-01 |
| End date | 2025-12-31 |
| Temporal resolution | Hourly |
| Total observations | 52,608 |
| Main target measurement | `PM25_RH35_GCC` |
| Chemical variables | 23 |
| Selected atmospheric variable | Wind speed |

The total number of observations corresponds to six complete years of hourly records, including the leap year 2024.

### 3.3 Data resources

The final dataset combines pollution-related information and atmospheric information.

The data organization contains:

**A. PM₂.₅ measurement**

The measured PM₂.₅ concentration is the main variable used to construct the prediction target.

**B. Chemical information**

Twenty-three chemical species or particulate-related variables provide information about the composition and chemical environment associated with PM₂.₅.

**C. Atmospheric information**

Wind speed is included to represent an important atmospheric influence on pollutant transport and dispersion.

**D. Temporal information**

Hourly timestamps establish the chronological order of observations and allow the construction of previous-hour and next-hour relationships.

The exact original provider names, product versions, download links, and retrieval dates should be documented from the original source records before the dataset is publicly redistributed. They should not be inferred from the CSV filename.

### 3.4 Dataset structure

Each observation represents an hourly record.

Conceptually, the dataset follows this structure:

| Variable group | Information |
|---|---|
| Timestamp | Date and hour |
| PM₂.₅ | Fine particulate concentration |
| Chemical species | Chemical and particulate-related measurements |
| Wind | Wind speed |

The resulting dataset is used as the common foundation for statistical analysis, feature engineering, training, and evaluation.

---

## 4. Why These Variables?

### 4.1 Why PM₂.₅ was selected as the target

PM₂.₅ was selected because it is an important air-quality indicator and represents a mixture of multiple particulate components.

Its concentration reflects the combined influence of different pollution sources and atmospheric processes.

The project investigates whether information from chemical species and atmospheric conditions can help anticipate changes in this concentration.

### 4.2 Why 23 chemical components?

The chemical variables were selected to provide a broader representation of the pollution environment rather than relying exclusively on the history of PM₂.₅.

The dataset contains:

| Category | Variables |
|---|---|
| Nitrogen-related species | NO, NO2, HNO3, N2O5 |
| Sulfur-related species | SO2 |
| Ammonia-related species | NH3 |
| Oxidants | O3, H2O2 |
| Organic compounds | ISOP, BENZ, TOLU, XYLE, ALK4, C2H6, C3H8 |
| Black-carbon-related variables | BCPI, BCPO |
| Mineral-dust-related variables | DST1, DST2, DST3, DST4 |
| Sea-salt-related variables | SALA, SALC |

These variables provide different types of information:

- Nitrogen- and sulfur-related species represent important chemical constituents or precursors associated with particulate pollution.
- Organic compounds provide information about organic pollution and possible secondary organic aerosol formation.
- Black-carbon-related variables represent carbonaceous particulate information.
- Dust-related variables represent mineral particulate information.
- Sea-salt-related variables represent marine particulate information.
- Oxidants and ammonia-related species provide additional information about the chemical environment.

These variables are predictive inputs. Their statistical relationships with PM₂.₅ should not automatically be interpreted as direct causal effects.

### 4.3 Why wind speed?

Wind speed is an important atmospheric variable because air movement influences the transport and dispersion of pollutants.

Depending on the atmospheric context, wind can:

- Disperse locally accumulated pollutants.
- Transport pollution from other locations.
- Change the concentration observed at a particular location.

Consequently, wind speed provides atmospheric information that is not contained in chemical concentration measurements alone.

The final model retained wind speed as its selected atmospheric input.

Rainfall and solar radiation were also investigated during the project, but they were not retained in the final predictive feature set.

This does not demonstrate that they are physically irrelevant. It means that they were not selected for the final model based on the experiments conducted.

---

## 5. Chemical Composition Reference

To organize the chemical information into broader particulate categories, the project used a published Tetouan 2022 composition study as a reference.

The reported reference composition was:

| Category | Reference percentage |
|---|---:|
| Organic particulate matter (POM) | 34% |
| Black carbon | 18% |
| Sulfate | 17% |
| Mineral dust | 9% |
| Sea salt | 6% |
| Nitrate | 6% |
| Ammonium | 6% |
| Unidentified material | 4% |

These percentages were used as approximate reference weights for organizing chemical information.

**Important scientific qualification:** These are reference composition percentages, not direct hourly measurements of the chemical mass contributions in every record of the prediction dataset. Some individual chemical species were used as proxies for broader particulate categories.

Therefore, the composition-based features are approximate indicators and must not be presented as a complete chemical reconstruction of PM₂.₅.

---

## 6. Exploratory Data Analysis

Before training the prediction models, we investigated the structure and statistical properties of the dataset.

The analysis included:

### 6.1 Descriptive statistics

We examined the distributions and basic statistics of the available variables.

### 6.2 Missing-value analysis

We checked the availability of chemical and atmospheric measurements and investigated missing values generated during temporal feature construction.

### 6.3 Correlation analysis

We used Pearson correlation to investigate linear relationships.

### 6.4 Rank correlation

We used Spearman correlation to investigate monotonic relationships, including relationships that may not be linear.

### 6.5 Mutual information

Mutual information was used to investigate statistical dependencies that correlation alone might not capture.

### 6.6 Main observations

Several chemical variables exhibited strong statistical associations with PM₂.₅.

Examples included:

| Variable | Pearson correlation | Spearman correlation | Mutual information |
|---|---:|---:|---:|
| BCPI | 0.854 | 0.936 | 1.078 |
| BENZ | 0.808 | 0.826 | 0.655 |
| BCPO | 0.780 | 0.806 | 0.690 |
| TOLU | 0.788 | 0.800 | 0.585 |
| XYLE | 0.745 | 0.761 | 0.511 |
| NO2 | 0.689 | 0.704 | 0.484 |
| SO2 | 0.682 | 0.666 | 0.383 |

These results indicate statistical associations and predictive potential. They do not prove that the corresponding variables independently cause changes in PM₂.₅.

---

## 7. Feature Engineering

Raw measurements do not necessarily contain all the temporal information needed for prediction.

We therefore transformed the dataset into predictive features.

### 7.1 Chemical concentrations

The original chemical measurements were retained as inputs.

They describe the chemical state of the atmosphere at the observation time.

### 7.2 Chemical variations

For each chemical variable, we calculated its hourly variation:

\[
\Delta X_j(t)=X_j(t)-X_j(t-1)
\]

This provides information about whether the chemical measurement has increased or decreased compared with the previous hour.

### 7.3 Previous PM₂.₅ information

Historical PM₂.₅ behavior was incorporated to represent the temporal evolution of the target variable.

Previous-hour PM₂.₅ information can be useful because atmospheric concentrations are temporally dependent.

However, its contribution must be evaluated carefully because it can make a model rely heavily on persistence.

### 7.4 Atmospheric feature

Wind speed was retained as an atmospheric input.

### 7.5 Final feature representation

The final prediction experiment used 200 engineered features.

These features combined chemical measurements, chemical variations, PM₂.₅ history, atmospheric information, and additional derived representations used in the implementation.

---

## 8. Prediction Target

The central prediction target is the next-hour PM₂.₅ variation.

\[
\Delta PM_{2.5}(t+1)
=
PM_{2.5}(t+1)-PM_{2.5}(t)
\]

The model predicts a continuous numerical value.

For example, suppose the current concentration is:

\[
PM_{2.5}(t)=20
\]

If the predicted variation is:

\[
\widehat{\Delta PM}_{2.5}(t+1)=+1.5
\]

the predicted next-hour concentration is:

\[
\widehat{PM}_{2.5}(t+1)=21.5
\]

The sign of the predicted variation provides the directional interpretation:

- Positive: predicted increase.
- Negative: predicted decrease.
- Zero: predicted no change.

This distinction is important: the project performs continuous regression and derives the direction from the predicted numerical variation. It is not simply a classifier trained to choose between two labels.

---

## 9. Machine-Learning Models

We compared two regression approaches.

### 9.1 Ridge Regression

Ridge Regression is a regularized linear model.

It provides a reference for evaluating how much can be explained through linear relationships between the engineered features and the target.

### 9.2 HistGradientBoostingRegressor

HistGradientBoosting is a nonlinear ensemble learning method based on gradient boosting.

It builds successive decision trees to learn patterns in the data and can capture nonlinear relationships and feature interactions.

### 9.3 Why compare them?

The comparison helps answer whether a nonlinear model can improve prediction over a regularized linear baseline.

Both models were evaluated using the same chronological split and prediction target.

---

## 10. Experimental Design

### 10.1 Chronological data split

The dataset was divided chronologically:

| Partition | Raw observations |
|---|---:|
| Training | 42,086 |
| Testing | 10,522 |
| Total | 52,608 |

The training data precedes the test data in time.

The final prediction file contains 10,521 usable test predictions because the final dataset observation does not have a subsequent hour available to construct the next-hour target.

### 10.2 Leakage prevention

The experiment was designed to preserve the chronological order of observations.

The main precautions included:

- Splitting the data chronologically.
- Avoiding targets that cross the training/testing boundary.
- Calculating statistical feature-selection information from training data only.
- Avoiding future PM₂.₅ information when constructing prediction inputs.
- Using previous observations as historical context where appropriate.

Previous PM₂.₅ variation is valid historical information, but its contribution was also examined through ablation experiments.

### 10.3 Evaluation metrics

We used two groups of metrics.

**Regression metrics**

- Mean Absolute Error (MAE): average absolute prediction error.
- Root Mean Squared Error (RMSE): penalizes larger errors more strongly.
- Coefficient of determination (R²): measures the proportion of target variance explained relative to a mean-prediction baseline.

**Directional metrics**

- Direction accuracy.
- Balanced accuracy.
- Macro F1-score.

Directional metrics are computed by comparing the signs of actual and predicted variations. Exact-zero actual variations are excluded from directional evaluation.

---

## 11. Main Results

The main test-set results were:

| Metric | Ridge | HistGradientBoosting |
|---|---:|---:|
| MAE | 0.97845 | 0.82461 |
| RMSE | 1.64840 | 1.45445 |
| R² | 0.69773 | 0.76468 |
| Direction accuracy | 82.76% | 85.56% |
| Balanced accuracy | 82.46% | 85.44% |
| Macro F1 | 82.56% | 85.45% |

HistGradientBoosting outperformed Ridge on all the reported main metrics.

Compared with Ridge, HistGradientBoosting achieved approximately:

- 15.7% lower MAE.
- 11.8% lower RMSE.
- 0.067 higher R².
- 2.80 percentage points higher direction accuracy.

These results indicate that the nonlinear model captured useful predictive patterns beyond the linear reference model.

### 11.1 Directional performance

For HistGradientBoosting:

- Decrease precision: approximately 0.84.
- Decrease recall: approximately 0.84.
- Increase precision: approximately 0.87.
- Increase recall: approximately 0.87.
- Overall direction accuracy: approximately 85.56%.

The model therefore demonstrated useful performance in identifying both increasing and decreasing PM₂.₅ variations on the held-out test data.

---

## 12. Feature Ablation Experiments

Ablation experiments were conducted to investigate the contribution of different feature groups.

The idea is to compare the full model with versions in which one feature group is removed.

HistGradientBoosting results:

| Excluded feature group | MAE | RMSE | R² | Direction accuracy |
|---|---:|---:|---:|---:|
| Concentrations | 0.83063 | 1.45888 | 0.76324 | 85.13% |
| Chemical variations | 0.85347 | 1.48700 | 0.75403 | 84.74% |
| PM₂.₅ history | 0.89336 | 1.53609 | 0.73752 | 84.04% |
| Atmosphere | 0.82613 | 1.45610 | 0.76414 | 85.44% |
| Composition | 0.82283 | 1.45183 | 0.76552 | 85.63% |
| Correlation features | 0.82168 | 1.44107 | 0.76899 | 85.18% |

### Interpretation

The largest performance deterioration occurred when PM₂.₅ history was excluded.

Chemical variations also contributed useful predictive information.

Removing atmospheric information produced a small deterioration in some metrics.

Removing composition and correlation features slightly improved some results.

This means that not every engineered feature group demonstrated a positive contribution in the final model.

Ablation measures predictive usefulness within the chosen experimental setup. It does not establish chemical or physical causality.

---

## 13. Temporal Robustness Evaluation

To investigate whether performance remained consistent over time, we evaluated the existing held-out predictions across five chronological quarters.

HistGradientBoosting directional accuracy:

| Period | Direction accuracy |
|---|---:|
| 2024 Q4 | 85.81% |
| 2025 Q1 | 87.08% |
| 2025 Q2 | 84.02% |
| 2025 Q3 | 84.92% |
| 2025 Q4 | 86.04% |

The mean directional accuracy was approximately 85.58%, with a standard deviation of approximately 1.04 percentage points.

The model outperformed Ridge in every evaluated quarter.

The lowest R² occurred in 2025 Q2, showing that prediction of numerical variation magnitude was not equally consistent across all periods.

These results provide evidence of temporal consistency within the held-out test period.

They do not constitute independent validation on a new dataset.

---

## 14. Pollution-Condition Robustness Evaluation

We also investigated performance under different PM₂.₅ concentration conditions.

Four groups were defined using quartiles calculated from the training period.

| Condition | Training-derived range |
|---|---|
| Low | PM₂.₅ ≤ 8.9107 |
| Moderate | 8.9107 < PM₂.₅ ≤ 14.6300 |
| High | 14.6300 < PM₂.₅ ≤ 26.7383 |
| Very high | PM₂.₅ > 26.7383 |

HistGradientBoosting results:

| Condition | MAE | RMSE | R² | Direction accuracy |
|---|---:|---:|---:|---:|
| Low | 0.34836 | 0.56385 | 0.60155 | 83.74% |
| Moderate | 0.50729 | 0.75854 | 0.70565 | 84.72% |
| High | 0.76502 | 1.18526 | 0.77362 | 86.63% |
| Very high | 1.69109 | 2.51463 | 0.76970 | 86.93% |

The model outperformed Ridge in all four concentration groups.

### Interpretation

Directional accuracy remained relatively stable across the pollution conditions.

However, absolute prediction errors increased with PM₂.₅ concentration.

This distinction shows that predicting whether pollution increases or decreases is not the same as predicting the exact magnitude of its variation.

The four-condition evaluation used the same held-out observations as the temporal robustness experiment. It is therefore a complementary analysis, not an independent test.

---

## 15. Challenges and Solutions

Several methodological and technical challenges were encountered.

| Challenge | Approach |
|---|---|
| Complex chemical information | Organized the variables into meaningful chemical and particulate-related categories |
| Understanding relationships between variables | Used Pearson, Spearman, and mutual information |
| Capturing temporal behavior | Engineered hourly chemical variations and previous PM₂.₅ features |
| Selecting a prediction target | Defined next-hour PM₂.₅ variation rather than predicting only its current level |
| Linear relationships may be insufficient | Compared Ridge with nonlinear HistGradientBoosting |
| Uncertain feature contribution | Conducted feature-group ablation experiments |
| Risk of temporal leakage | Used chronological splitting and training-only statistical calculations |
| Overall performance may hide weaknesses | Evaluated results by quarter and pollution condition |
| Missing engineered values | Tested numerical zero replacement and inspected the resulting missing-value counts |

### Missing-value qualification

In the latest main dataset experiment, raw chemical and wind inputs had no missing values.

The numerical zero-replacement strategy mainly addressed undefined temporal features, such as the first available difference.

Consequently, this experiment did not establish how the model would perform when actual chemical measurements or wind observations are missing.

---

## 16. Limitations

The results must be interpreted within the boundaries of the available data and experiments.

### 16.1 Dataset limitations

- The dataset represents Tetouan, not multiple independently evaluated cities.
- The observation period is limited to January 2020–December 2025.
- Not every chemical species or atmospheric process is represented.

### 16.2 Chemical composition limitations

- Composition percentages are taken from a reference study.
- They are not direct hourly chemical mass measurements for every observation.
- Some variables are used as proxies for broader chemical or particulate categories.
- Statistical relationships do not prove causality.

### 16.3 Atmospheric limitations

- Wind speed is the only atmospheric variable retained in the final predictive feature set.
- Wind speed alone cannot fully describe transport, atmospheric stability, or dispersion.
- Rainfall and solar radiation were investigated but not retained in the final model.

### 16.4 Modeling limitations

- The models learn predictive statistical relationships rather than explicitly reconstructing atmospheric chemistry.
- The main objective is one-hour-ahead prediction.
- Performance at longer prediction horizons has not been established.
- Historical PM₂.₅ information contributes substantially to the model's performance.

### 16.5 Validation limitations

- The temporal and pollution-condition robustness analyses reuse the same test observations.
- Independent external validation remains necessary.
- Results on this test period do not guarantee identical performance under unobserved conditions.

---

## 17. Main Contributions

The project provides several contributions:

1. A structured hourly dataset combining PM₂.₅, chemical information, and wind speed.
2. A statistical investigation of chemical relationships with PM₂.₅ using multiple association measures.
3. A feature-engineering approach incorporating chemical concentrations, temporal chemical variations, and PM₂.₅ history.
4. A continuous next-hour PM₂.₅ variation prediction system.
5. A comparative evaluation of linear and nonlinear regression models.
6. Feature ablation experiments investigating the contribution of different input groups.
7. Temporal and pollution-condition robustness analyses.

The central contribution is the development and evaluation of a data-driven system that predicts both the direction and magnitude of next-hour PM₂.₅ variation.

---

## 18. Future Research Directions

Several extensions could strengthen the scientific and technical scope of the project:

- Evaluate the model using an independent air-quality dataset.
- Investigate additional atmospheric variables, including rainfall and solar radiation.
- Incorporate wind direction and other meteorological information.
- Improve the representation of chemical composition using direct measurements where available.
- Investigate longer prediction horizons.
- Evaluate prediction uncertainty and confidence.
- Explore models that combine physical knowledge with machine learning.
- Examine performance under unusual pollution events and changing atmospheric conditions.

These are possible future research directions, not capabilities already demonstrated by the current system.

---

## 19. Conclusion

This project investigated the use of chemical and atmospheric information to predict the short-term evolution of PM₂.₅ concentration.

Starting from an hourly dataset representing Tetouan, we conducted exploratory analysis, investigated statistical relationships, engineered temporal features, and compared two machine-learning models.

HistGradientBoosting achieved the strongest overall performance, with:

- 0.82461 MAE.
- 1.45445 RMSE.
- 0.76468 R².
- 85.56% directional accuracy.

Further experiments showed relatively consistent directional performance across five chronological quarters and four PM₂.₅ concentration conditions.

The results demonstrate that chemical information, previous PM₂.₅ behavior, and atmospheric information can be combined to produce useful short-term predictive estimates.

The system is not a complete physical atmospheric simulator, and its performance has not yet been independently established outside the available Tetouan dataset.

Nevertheless, it provides a strong foundation for further research into data-driven air-pollution evolution prediction.

---

## 20. Project at a Glance

| Item | Result |
|---|---|
| Study area | Tetouan, Morocco |
| Dataset size | 52,608 hourly observations |
| Dataset period | 2020–2025 |
| Chemical variables | 23 |
| Selected atmospheric variable | Wind speed |
| Engineered features | 200 |
| Prediction horizon | One hour |
| Target | Next-hour PM₂.₅ variation |
| Models | Ridge, HistGradientBoosting |
| Best model | HistGradientBoosting |
| Best direction accuracy | 85.56% |
| Best R² | 0.76468 |

**The objective is not simply to estimate an air-quality value. It is to use the information contained in chemical measurements, historical pollution behavior, and atmospheric conditions to anticipate how PM₂.₅ evolves over time.**

the scripts that we are using are : 
-prediction.py
-prediction_continue_@.py
-prediction_continous_3.py
------------------------------------------------------------------------------------------------------
1. Where exactly is the intelligence in your architecture?
Your system has several stages, but they do not all have the same role.
Stage 1 — Data
Environmental observations

PM₂.₅, 23 chemical variables, wind speed
Provides information. It does not learn.

Stage 2 — Feature engineering
Transformation of information

Chemical variations, historical PM₂.₅, derived features
Prepares information for learning.

Stage 3 — Main intelligence
HistGradientBoosting
The learned predictive model

Learns nonlinear decision patterns from examples and combines them into an ensemble of trees.
Its fitted parameters and tree structures encode what it learned from the training data.

Stage 4 — Inference
Prediction
\(\widehat{\Delta PM_{2.5}(t+1)}\)Applies the learned model to previously unseen inputs.

Stage 5 — Evaluation
Validation of learned behavior

MAE, RMSE, R², direction accuracy, ablation and robustness
Tests the quality of the intelligence; it is not itself the learning mechanism.

What does HistGradientBoosting actually learn?
Imagine the model encounters thousands of examples.

It learns decision boundaries and patterns such as:
- Under certain chemical conditions, PM₂.₅ variation tends to be positive.
- Under another combination of chemical conditions and wind speed, variation tends to be negative.
- The influence of one variable may depend on the values of other variables.
It constructs an ensemble of decision trees, where successive trees improve the predictions made by the existing ensemble.

The final model can be represented conceptually as:
\[
\hat{y}=f_\theta(X)
\]

Where:
- \(X\) represents your engineered input features.
- \(f_\theta\) is the learned predictive function.
- \(\theta\) represents the fitted model structure and values.
- \(\hat y\) is the predicted next-hour PM₂.₅ variation.
The intelligence is therefore not a single formula that you manually wrote. It is the predictive function learned from the examples.
2. Is your project genuinely an AI system?
Yes — it is an AI / Machine Learning system.
But let's distinguish the different levels of intelligence.
Category	What it means	Your project
Statistical analysis	Measures relationships in data	Yes
Machine learning	Learns predictive patterns from examples	Yes
Nonlinear learning	Learns complex, nonlinear relationships	Yes
Predictive inference	Uses learned patterns on new observations	Yes
Physical reasoning	Explicitly reasons using atmospheric laws	Not demonstrated
Autonomous adaptation	Continuously learns from new conditions	Not implemented

Your system is more than a collection of statistical correlations because you trained a model to learn a predictive function and evaluated its predictions on a chronological holdout.

However, it is not an autonomous or self-adapting atmospheric intelligence system.
3. What makes your project interesting as research?
I see three important aspects.

A. You did not predict PM₂.₅ using only its previous concentration.

You introduced chemical information and atmospheric information. Your ablation experiments showed that chemical variations and PM₂.₅ history contributed to predictive performance.

B. You tested whether the intelligence was useful beyond one overall score.

You examined performance across five quarters and four pollution conditions. That is important because a model can obtain a good overall score while performing poorly under particular conditions.

C. You compared different forms of learning.

Ridge provides a linear reference, while HistGradientBoosting captures nonlinear patterns. The latter achieved better results in your experiments.
4. My scientific verdict
I would describe your project as:
A supervised machine-learning system for short-term PM₂.₅ evolution prediction, which learns nonlinear relationships from chemical measurements, historical pollution behavior, and atmospheric information to estimate the magnitude and direction of next-hour concentration variations.

That is a legitimate AI research project.

But I want to leave you with one distinction that matters for your defense:

Your model learns how pollution behaved in the observations. It has not yet demonstrated that it understands why pollution behaves that way physically.
