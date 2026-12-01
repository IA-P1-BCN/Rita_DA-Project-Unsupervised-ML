# 🧠 Unsupervised Machine Learning Workshop

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat&logo=python&logoColor=white&labelColor=333)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-f7931e?style=flat&logo=scikitlearn&logoColor=white&labelColor=333)
![Status](https://img.shields.io/badge/Status-In%20progress-e6b800?style=flat&labelColor=333)
![Progress](https://img.shields.io/badge/Progress-Part%201%20done%2C%20Part%202%20next-e63946?style=flat&labelColor=333)

## 📋 Project Context

Hands-on workshop on **unsupervised learning** from the AI Bootcamp at Factoría F5. It covers dimensionality reduction (PCA, t-SNE), clustering (K-Means, Agglomerative, GMM, DBSCAN) and anomaly detection (Isolation Forest).

The workshop is split into two notebooks with two very different datasets. The point is the **contrast**: the same techniques behave differently depending on the type of data and on whether a reference label exists.

| Notebook | Dataset | Data type | Label? | Status |
| --- | --- | --- | --- | --- |
| [`workshop-clustering-Mushrooms.ipynb`](workshop-clustering-Mushrooms.ipynb) | [Mushroom Classification](https://www.kaggle.com/uciml/mushroom-classification) | Categorical | Yes, used **only to validate** | ✅ Done |
| [`workshop-clustering-creditcard.ipynb`](workshop-clustering-creditcard.ipynb) | [Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) | Numerical | No | ⚪ Not started |

## ✨ Part 1: Mushrooms

8,124 mushrooms described by 22 categorical features. The `class` label (edible / poisonous) is set aside and only used at the end to check how much real structure the clustering recovered without seeing it.

1. **EDA and cleaning:** found a hidden missing value (`'?'` in `stalk-root`, 2,480 rows, ~30%) that `isnull()` does not detect, imputed it with the mode (computed without the `'?'`), and dropped the constant column `veil-type`.
2. **Encoding:** One-Hot Encoding with `pd.get_dummies`, from 21 text columns to 115 binary columns.
3. **PCA in 2D:** visual separation between classes, but only ~30% of the variance is kept, so the centre looks mixed.
4. **Supervised baseline:** Random Forest reaches 100% test accuracy, so the information is in the data. A loop over PCA components shows that **10 of 115** components are enough to keep that accuracy.
5. **t-SNE:** clearer "islands", mostly of a single class, which confirms real group structure.
6. **K-Means:** elbow and silhouette curves (no clear elbow, silhouette peaks at k=9). Final model with **k=2**.
7. **Algorithm comparison:** K-Means, Agglomerative, GMM and DBSCAN with internal and external metrics.
8. **Dendrogram:** two large families, each with two sub-groups.
9. **DBSCAN distance comparison:** Euclidean on the PCA components vs. **Jaccard** on the binary one-hot data, sweeping several `eps` values. Jaccard recovers the structure better.
10. **Final plot:** K-Means clusters and true label side by side on the same PCA projection.
11. **Anomaly detection:** Isolation Forest flags the 5% most unusual mushrooms.
12. **Written interpretation:** a Markdown cell after every block and a final conclusions section.

## 📊 Key Results

| Algorithm | Clusters | Silhouette | Davies-Bouldin | ARI |
| --- | --- | --- | --- | --- |
| K-Means | 2 | 0.261 | 1.69 | **0.617** |
| Agglomerative (ward) | 2 | 0.259 | 1.70 | 0.609 |
| GMM | 2 | 0.258 | 1.70 | 0.599 |
| DBSCAN (eps=1.5) | 6 | **0.358** | **1.07** | 0.374 |

K-Means also gives **NMI = 0.566**. One cluster is almost purely poisonous (3,100 poisonous, 55 edible), while the other is mostly edible but still contains 816 poisonous mushrooms.

**DBSCAN: Euclidean vs. Jaccard distance** (best `eps` for each)

| Distance | Data | Best eps | Clusters | Noise | ARI |
| --- | --- | --- | --- | --- | --- |
| Euclidean | 10 PCA components | 1.5 | 6 | 0 | 0.374 |
| Jaccard | Binary one-hot | 0.4 | 5 | 8 | **0.443** |

**Isolation Forest** (`contamination=0.05`): 407 anomalies, of which 324 are edible and 83 poisonous. Unusual mushrooms are not more dangerous.

## 💡 Lessons Learned

- **Missing values are not always `NaN`.** A `'?'`, `'-'` or `'N/A'` is a string for pandas. Listing the unique values per column is how you catch them.
- **Look vs. save.** `df.describe()` only shows a summary; `df = df.describe()` replaces your data with it. Assign only when you want to keep the change.
- **Don't invent an order.** Encoding categories as 1, 2, 3 tells the model that "2" sits between "1" and "3". One-Hot avoids that.
- **Data leakage:** `fit` only on train, `transform` on test. Otherwise the model has seen the exam. In clustering there is no test set, so fitting PCA on all the data is fine.
- **A 2D plot is a summary, not the full picture.** Always check the explained variance.
- **t-SNE is for looking, not for modelling.** Its axes and distances have no meaning.
- **Metrics help, they don't decide.** Silhouette preferred k=9 because of sub-groups, but the problem has two classes, so k=2. Domain knowledge wins.
- **ARI and NMI compare groupings, not names.** Swapping cluster 0 and 1 doesn't change them, and they can only be used when a true label exists.
- **A high internal metric does not mean useful clusters.** DBSCAN had the best silhouette and the worst ARI: six compact groups that don't match edible vs. poisonous.
- **Clustering finds structure but is not a decision tool on its own.** Eating "the edible cluster" would mean about 1 in 6 mushrooms is poisonous.
- **With categorical data, the distance matters.** Euclidean distance counts shared zeros as similarity; Jaccard ignores them and only compares what two mushrooms actually have.
- **DBSCAN is very sensitive to `eps`.** Too small gives hundreds of tiny groups and lots of noise; too large chains different classes together and the ARI drops to almost 0.
- **Unusual is not the same as dangerous.** Isolation Forest finds rare mushrooms, and 80% of them are edible. The contamination rate is my decision, not the algorithm's.
- **Consistency builds confidence.** t-SNE, the silhouette curve, DBSCAN and the dendrogram all tell the same story: two families with sub-groups.

## 🛠️ Technical Decisions

- **Mode imputation instead of dropping rows:** dropping the `'?'` rows would lose ~30% of the data, while those rows have the other 21 features complete.
- **Clustering on 10 PCA components (`X_red`) instead of 115 one-hot columns:** the Random Forest experiment showed that 10 components keep all the useful information. It also removes noise, speeds up the algorithms and makes Euclidean distance more meaningful.
- **`n_init=10` in K-Means and a fixed `RANDOM_STATE = 42`:** results are stable and reproducible.
- **Reusable `evaluate()` function:** returns one table row per algorithm. Ground-truth metrics are optional, so the same function works in Part 2 where there is no label.

## 🏗️ Tech Stack

- **Python 3.11**, managed with a conda environment
- **pandas**, **NumPy**: data handling
- **Matplotlib**, **Seaborn**: visualisation
- **scikit-learn**: PCA, t-SNE, clustering, Random Forest, Isolation Forest and metrics
- **SciPy**: `linkage` and `dendrogram`

## 📁 Project Structure

```text
IA-Project-Unsupervised-ML/
├── data/
│   ├── mushrooms.csv
│   └── credit_card.csv
├── workshop-clustering-Mushrooms.ipynb     # Part 1: categorical data, with label
├── workshop-clustering-creditcard.ipynb    # Part 2: numerical data, no label
└── README.md
```

## 🚀 Run Locally

```bash
git clone https://github.com/IA-P1-BCN/Rita_DA-Project-Unsupervised-ML.git
cd Rita_DA-Project-Unsupervised-ML
conda create -n unsupervised python=3.11 pandas numpy matplotlib seaborn scikit-learn scipy jupyter -y
conda activate unsupervised
jupyter notebook
```

Open the notebooks in order: Part 1 (mushrooms) first, then Part 2 (credit cards). The data is read from the `data/` folder with relative paths.

## 🗺️ Next Steps

**Part 2 (credit cards):**

- Median imputation, scaling and a PCA scree plot
- Customer segmentation validated only with internal metrics
- Business interpretation of each segment (cluster profile heatmap)

## 👩‍💻 Authors

**Rita Pereira**, Data Analyst, AI Bootcamp at Factoría F5.

Workshop brief and datasets provided by Factoría F5. Data sources: [UCI Mushroom](https://archive.ics.uci.edu/ml/datasets/Mushroom) and [Kaggle CC General](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata).
