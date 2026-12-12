# Linear Regression from Scratch: House Price Prediction

I built linear regression with gradient descent from the ground up, using only NumPy and Pandas, to understand every step of how a model learns. This README walks through what I did, what I measured, and where the model is still weak.

**Final result on the test set:** the model's average error is about **43% lower** than simply predicting the mean price (R² ≈ 0.6).

![Test error vs. mean baseline](images/error_vs_baseline.png)

## 1. Goal

The goal of this project was to implement linear regression from scratch, without any machine learning library, so I could go through the whole learning process myself and understand it from start to finish.

Libraries do this very well today, and most people use them directly without touching the details. But I'm still learning this field, and I wanted to run into the real challenges myself, things like feature scaling, overfitting and generalization, and to check that my own implementation was correct. I used NumPy and Pandas for computation and Matplotlib for plots, nothing else.

## 2. Data

The data is a publicly available house price dataset ([House Price](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)). It has 545 rows and 13 columns: the target `price` and 12 features:

`area`, `bedrooms`, `bathrooms`, `stories`, `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `parking`, `prefarea`, `furnishingstatus`

Preprocessing:

- The yes/no columns were converted to 0 and 1.
- `furnishingstatus` was one-hot encoded into separate columns.
- The rows were shuffled with a fixed seed (42).
- The data was split into **Train (380 rows)**, **Validation (82 rows)** and **Test (83 rows)**. I kept the test set untouched until the very end and used it only once, for the final numbers.

## 3. Method

The model is a linear regression, and I found its coefficients with gradient descent (learning rate 0.01, 10,000 iterations):

$$\hat{y} = Xw + b, \qquad J(w,b) = \frac{1}{2n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2$$

$$w \leftarrow w - \alpha\,\frac{1}{n}X^\top(\hat{y} - y), \qquad b \leftarrow b - \alpha\,\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)$$

A few decisions I made along the way:

- **Normalization:** I used Z-score standardization. The mean and standard deviation come from the Train set only and are then applied to Validation and Test, so no information from those two sets leaks into the model.
- **Cost function:** mean squared error.
- **Checking my implementation:** I compared the coefficients from gradient descent with the exact closed-form solution, $w = (X^\top X)^{-1} X^\top y$. If the two agree, gradient descent has converged and the code is correct.
- **Checking each feature:** every time I added or removed a feature, I compared R² on Train and Validation to see what it did.
- **Final evaluation on Test:** mean absolute error (MAE), the error relative to the mean price, and a comparison with a *mean baseline*, a model that always predicts the mean Train price.

## 4. Experiments

At first, a scatter plot of area against price made a cubic model (`area`, `area²`, `area³`) look like a good choice. But comparing the gradient descent coefficients with the closed-form ones showed that gradient descent doesn't converge well for this model, probably because those three features are strongly correlated with each other and my learning rate was not suitable.

So I switched to a degree-one model with several features. I started with `area` and `bedrooms`, then added or removed other features one at a time. My criterion was: R² on Validation should go up, and the gap between Train and Validation R² should not grow (a balance between underfitting and overfitting).

| Step | Change | Train R² | Val R² |
|---|---|---|---|
| 0 | `area`, `area²`, `area³` (one feature with its powers; GD did not fully converge) | 0.301 | 0.368 |
| 1 | `area`, `bedrooms` | 0.353 | 0.410 |
| 2 | + `bathrooms` | 0.486 | 0.479 |
| 3 | + `stories` | 0.551 | 0.482 |
| 4 | + `parking` | 0.574 | 0.514 |
| 5 | + `mainroad` | 0.586 | 0.532 |
| 6 | + `guestroom` | 0.598 | 0.563 |
| 7 | + `basement` | 0.611 | 0.585 |
| 8 | + `hotwaterheating` | 0.614 | 0.590 |
| 9 | + `airconditioning` | 0.668 | 0.598 |
| 10 | + `prefarea` | 0.699 | 0.587 |
| 11 | + `furnishingstatus_semi-furnished` | 0.702 | 0.588 |
| 12 | + `furnishingstatus_unfurnished` | 0.705 | 0.600 |
| 13 | − `prefarea` | 0.676 | 0.609 |
| 14 | − `furnishingstatus_semi-furnished` | 0.676 | 0.609 |
| 15 | − `airconditioning` (final list, 10 features) | 0.623 | 0.602 |

![R² by experiment step](images/r2_progress.png)

This table was produced with an earlier split of 400 Train rows and 145 Validation rows. Because the Validation set is small, differences below about 0.01 in R² are within noise. I picked the final 10-feature list because it is simpler and has a smaller gap between Train and Validation, **not** because its Validation R² was the highest of all combinations.

The final features are: `area`, `bedrooms`, `bathrooms`, `stories`, `parking`, `mainroad`, `guestroom`, `basement`, `hotwaterheating` and `furnishingstatus_unfurnished`.

## 5. Results

With the final split (380 / 82 / 83) and the 10-feature list, I trained the model again:

| Set | R² |
|---|---|
| Train | 0.618 |
| Validation | 0.575 |
| Test | 0.660 |

R² on Test is higher than on Validation. Since both sets are small, that difference is expected, and it's more honest to read the result as "about 0.6".

To see whether the model is actually useful, I compared its error on the Test set with a **mean baseline**, a model that always predicts the mean Train price:

| Metric (Test set) | Value |
|---|---|
| Model MAE (mean absolute error) | 814,599 |
| Relative error (MAE / mean test price) | 17.2% |
| Mean baseline MAE | 1,435,978 |
| Improvement over the baseline | 43.3% |

The model reduces the average error by about 43% compared to always predicting the mean price.

## 6. Limitations

- **The model is linear.** It only sees linear relationships between features and price. It can't learn nonlinear effects or interactions between features (for example, how the effect of area changes with the number of stories).
- **The dataset is small.** There are only 545 rows, and Validation and Test have 82 and 83. That's why the numbers fluctuate: R² was 0.660 on Test and 0.575 on Validation. The exact value isn't certain, so I'd call the result "about 0.6".
- **Feature selection used one fixed split.** All the experiments in the table above ran on a single Validation set (145 rows). Since I tried many combinations on the same set, the Validation numbers are a little optimistic, and differences below about 0.01 shouldn't be taken seriously.
- **The dataset is missing information.** Things like the exact location or the age of the building aren't in the data, although they affect price. Part of the model's error (about 17% of the mean price) probably comes from that.
- **No regularization or cross-validation.** I hadn't learned these yet, so I deliberately left them out instead of adding something I didn't understand.

## 7. Next steps

- **Next project:** implement logistic regression from scratch for a classification problem, with the same approach (no machine learning libraries, an untouched test set, and a comparison with a simple baseline).
- **Improve this project once I've learned the topics:** add L2 regularization and use K-fold cross-validation for feature selection and parameter tuning, so the results become more stable.
- **A stronger model:** build a nonlinear model (for example, a simple neural network) from scratch on the same data and compare it carefully with the linear model, to see how much of the error comes from the limits of a linear model.
- **Plots:** draw predicted vs. actual prices and the residuals on the Test set, to see in which price range the model makes the biggest mistakes.

## Project structure

```
.
├── README.md
├── Calculation.py          # cost function, gradient descent, matrix builder
├── [main-notebook].ipynb   # data preparation, training and evaluation
└── images/
    ├── r2_progress.png
    └── error_vs_baseline.png
```

## How to run

1. Install the requirements: `pip install numpy pandas matplotlib`
2. Download the dataset from the link in the Data section and put `Housing.csv` next to the code.
3. Open `[main-notebook].ipynb` and run all cells.
