\# Student & Customer Analytics

\## Supervised Learning and Unsupervised Learning



\### 1. Project Overview



This project implements Supervised Learning and Unsupervised Learning techniques using Python and Scikit-learn.



The project consists of two main parts:



\- \*\*Supervised Learning:\*\* Predicting student graduation status using Perceptron and k-Nearest Neighbors (KNN).

\- \*\*Unsupervised Learning:\*\* Grouping customers based on age and monthly spending using the K-Means clustering algorithm.



A web-based interface is developed using Gradio to allow users to interact with the trained models and view their evaluation results.



\### 2. Technologies Used



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Matplotlib

\- Seaborn

\- Joblib

\- Gradio



\### 3. Dataset Description



The supervised dataset comes from the lecturer. The unsupervised experiment uses 900 unchanged lecturer records plus 100 transparently generated synthetic records.



\#### 3.1 Supervised Learning Dataset



File: `dataset\_supervised.csv`



The dataset contains 1,000 records with the following attributes:



| Attribute | Description |

|---|---|

| JamBelajar | Number of study hours |

| Kehadiran | Student attendance percentage |

| TugasSelesai | Number of completed assignments |

| Status | Graduation status (Lulus or Tidak) |



The target variable is `Status`, which is used to predict whether a student graduates or does not graduate.



The dataset contains 83 duplicate records. The original data is preserved, and duplicate records are not removed.



\#### 3.2 Unsupervised Learning Dataset



File: `dataset\_unsupervised.csv`



The active unsupervised dataset contains 1,000 records (900 original + 100 synthetic) with the following attributes:



| Attribute | Description |

|---|---|

| Umur | Customer age |

| Pembelian\_per\_bulan | Monthly customer spending |



\*\*Dataset Note:\*\* The assignment requests 1,000 samples, while the lecturer's supplied file contains 900. With the lecturer's approval, 100 synthetic records were added. They are not represented as original lecturer observations. The first 900 rows of `datasets/dataset_unsupervised.csv` are the unchanged original rows; `baseline_900/datasets/lecturer_original.csv` preserves the original file, and the source in `C:\AI\dataset_unsupervised.csv` was not modified. The original SHA-256 is `49cafaa05855051717af18ca8be35328c8f9b0a0a2a78f6eac410c621df8995e`.

The 100 additional rows are in `datasets/dataset_unsupervised_synthetic.csv`; `datasets/dataset_unsupervised_provenance.csv` identifies the origin of each of the 1,000 rows by one-based row number. Provenance is **not** a K-Means input feature. `datasets/dataset_unsupervised_manifest.json` records the generation method, seed, group allocations, and checksums.



\### 4. Project Structure



```text

Student & Customer Analytics/

│

├── app.py

├── README.md

├── requirements.txt

│

├── baseline_900/ (archived original dataset, README, 4 K-Means artifacts, and 10 unsupervised outputs)

│

├── baseline_before_group_split/ (old supervised code, models, metrics, charts, and SHA-256 manifest)

│

├── datasets/

│   ├── dataset\_supervised.csv

│   ├── dataset\_unsupervised.csv (active: 1,000 rows)

│   ├── dataset\_unsupervised_synthetic.csv (100 rows)

│   ├── dataset\_unsupervised_provenance.csv

│   └── dataset\_unsupervised_manifest.json

│

├── models/

│   ├── perceptron\_model.pkl

│   ├── knn\_model.pkl

│   ├── supervised_split.json (verified feature-group membership)

│   ├── kmeans\_scaler.pkl

│   ├── kmeans\_k3.pkl

│   ├── kmeans\_k4.pkl

│   └── kmeans\_k5.pkl

│

├── outputs/

│   ├── supervised/

│   └── unsupervised/

│

└── src/

&#x20;   ├── preprocessing.py

&#x20;   ├── supervised\_learning.py

&#x20;   ├── supervised_split.py

&#x20;   ├── unsupervised\_learning.py

&#x20;   ├── synthetic_data.py

&#x20;   ├── cluster_comparison.py

&#x20;   ├── evaluation.py

&#x20;   └── visualization.py

```



\### 5. Supervised Learning Implementation



Two classification algorithms are implemented:



\#### 5.1 Perceptron



Perceptron is a linear classification algorithm used to predict student graduation status.



\#### 5.2 k-Nearest Neighbors (KNN)



KNN classifies data based on the nearest neighboring samples. This project uses 5 neighbors (`n\_neighbors=5`).



\#### 5.3 Data Preprocessing and Training



The supervised dataset is divided into:



\- 80% training data (800 records).

\- 20% testing data (200 records).



The previous row-level stratified random split allowed identical feature combinations in both training and testing (27 test rows also had identical feature-and-label pairs in training, plus 3 with the same features but a different label). The current split uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` with **fold 5 as testing**. Group keys are the three features `(JamBelajar, Kehadiran, TugasSelesai)`; they are assigned stable IDs in sorted order. All 1,000 lecturer-provided supervised rows remain, including 9 feature groups with conflicting labels. No feature group appears on both sides. The resulting training/test distributions are respectively **Tidak 512 / Lulus 288** and **Tidak 128 / Lulus 72**.

Training creates `models/supervised_split.json` containing the dataset SHA-256, an order-independent row-content fingerprint, Scikit-learn version, split settings, group-to-train/test mapping, class counts, and checksums of both saved models. Evaluation **reads this same mapping**; it never chooses a separate fold and stops if the dataset or model files do not match. The dataset SHA-256 for this experiment is `4760f2f8f7da59c2807f620b50dc7dfe07cdce3b27b743de0a6c351ac8a667d7`. Reordering the CSV requires verification before reuse; an in-memory reorder of the same rows leaves the group mapping unchanged. The original row-level results and models remain in `baseline_before_group_split/`.



Within each unchanged model pipeline, StandardScaler is fit **only on the 800 training rows**, and testing uses that fitted scaler's transformation.



\#### 5.4 Evaluation Results



The models are evaluated using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.



| Metric | Perceptron | KNN |

|---|---:|---:|

| Accuracy | 0.8850 | 0.9000 |

| Precision | 0.8451 | 0.8939 |

| Recall | 0.8333 | 0.8194 |

| F1-Score | 0.8392 | 0.8551 |



\#### 5.5 Confusion Matrix



\*\*Perceptron\*\*



```text

\[\[117, 11],

&#x20;\[ 12, 60]]

```



\*\*KNN\*\*



```text

\[\[121,  7],

&#x20;\[ 13, 59]]

```



Rows represent actual classes, while columns represent predicted classes. The class order is `Tidak` followed by `Lulus`.



\#### 5.6 Supervised Learning Analysis



On the new held-out feature groups, KNN has higher accuracy, precision, and F1-score. Perceptron has slightly higher recall for `Lulus`.



KNN achieves 90.00% accuracy, while Perceptron achieves 88.50%. The previous row-level split produced 90.50% and 84.00%, respectively; those older results are archived rather than being reused as the new test results.



The metric differences cannot be attributed solely to removing duplicate overlap: training and testing membership changed. The three-feature input also has conflicting labels for nine feature groups, so no deterministic classifier can resolve those groups perfectly without additional information.



\### 6. Unsupervised Learning Implementation



The K-Means algorithm is used to group customers based on their age and monthly spending.

\*\*Synthetic data generation:\*\* `src/synthetic_data.py` uses seed `2026`. The source has three age strata, each with 300 rows: ages 18–29 (monthly purchases Rp102,368–299,569), 30–44 (Rp701,062–1,499,666), and 45–64 (Rp302,050–799,883). It generates 34, 33, and 33 additional records respectively. Ages follow the original age frequencies within each stratum; new integer purchase values are obtained by interpolation of the stratum's empirical spending quantiles. Age and spending are drawn within the same stratum; duplicate pairs are rejected. No original row is replaced or removed.

Validation checks exactly 100 new rows, integer columns, no missing values or duplicate pairs, original stratum ranges, within-stratum variation and mean, and overall age–spending correlation. The combined data has 334/333/333 records across the three age strata, zero duplicate pairs, and overall Pearson correlation 0.2636 versus 0.2661 for the original 900. The synthetic rows are illustrative observations inferred from the original sample, **not** 100 additional lecturer-provided customers.



Three clustering configurations are tested:



\- K = 3

\- K = 4

\- K = 5



StandardScaler is applied before clustering to standardize the feature values.



Each K-Means model uses `random\_state=42` and `n\_init=10`.



\#### 6.1 Clustering Evaluation Results



The models are evaluated using Silhouette Score and Inertia.



| Number of Clusters | Silhouette Score | Inertia |

|---|---:|---:|

| K = 3 | 0.6719 | 277.1694 |

| K = 4 | 0.5952 | 197.8386 |

| K = 5 | 0.5444 | 150.6049 |



\#### 6.2 Cluster Interpretation



The clustering results show different customer groups based on age and monthly spending.



For K = 3, the customer groups can be interpreted as:



\- \*\*Cluster 0 (325 customers: 293 original, 32 synthetic):\*\* Primarily adults with high monthly spending; mean age 36.77, mean purchases Rp1,119,592, ages 30–44, purchases Rp701,062–1,499,666.

\- \*\*Cluster 1 (341 customers: 307 original, 34 synthetic):\*\* Primarily older customers with medium monthly spending; mean age 54.02, mean purchases Rp552,702, ages 42–64, purchases Rp302,050–799,883.

\- \*\*Cluster 2 (334 customers: 300 original, 34 synthetic):\*\* Younger customers with low monthly spending; mean age 23.72, mean purchases Rp201,805, ages 18–29, purchases Rp102,368–299,569.



Cluster labels are assigned by the algorithm and do not represent fixed customer categories.



\#### 6.3 Unsupervised Learning Analysis



Based on the combined 1,000-row dataset, K = 3 achieves the highest Silhouette Score of 0.6719. The original 900-row baseline had 0.6676 for K = 3. This small increase does not, by itself, demonstrate better clustering on new real customer data.



This indicates better cluster separation compared to K = 4 and K = 5 in this experiment.



Inertia decreases as the number of clusters increases. However, a lower Inertia alone does not mean that the clustering result is better.



Therefore, K = 3 is considered the best configuration based on the Silhouette Score.

\#### 6.4 Baseline (900) Versus Combined (1,000)

The old dataset, scaler, K-Means models, evaluation CSV, cluster result CSVs, summaries, and visualizations are preserved in `baseline_900/`. The active `models/kmeans_*.pkl` and `outputs/unsupervised/` describe the combined 1,000-row dataset. The exact old/new metrics, per-cluster original/synthetic counts and ranges, and membership cross-tabs are in `outputs/unsupervised/baseline_vs_combined.csv`, `cluster_detail_k*.csv`, and `original_membership_k*.csv`.

| K | Silhouette 900 | Silhouette 1,000 | Inertia 900 | Inertia 1,000 | ARI on the same original 900 | Original rows changing cluster after aligning labels |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 0.6676 | 0.6719 | 253.3414 | 277.1694 | 1.0000 | 0 |
| 4 | 0.5938 | 0.5952 | 179.8830 | 197.8386 | 0.9972 | 1 |
| 5 | 0.5437 | 0.5444 | 136.9453 | 150.6049 | 0.9748 | 12 |

K=3 membership for all 900 original records is unchanged; its cluster **numbers** changed, but the customer groups did not. Raw inertia is not directly comparable across 900 and 1,000 observations or different fitted scalers. On a common original-data scaler, silhouette on the original 900 is 0.6676 both before and after K=3 retraining. For K=4 and K=5 the matched-original silhouette is 0.5938 versus 0.5935 and 0.5437 versus 0.5448, respectively. These are sensitivity checks, not proof that synthetic observations improve performance on real customers.



\### 7. Application Interface



The project provides a Gradio-based dashboard with two main sections.



\#### 7.1 Supervised Learning



The interface allows users to:



\- Enter study hours.

\- Enter attendance percentage.

\- Enter completed assignments.

\- Select Perceptron or KNN.

\- Predict student graduation status.

\- View model performance comparison.

\- View confusion matrices.



\#### 7.2 Unsupervised Learning



The interface allows users to:



\- Enter customer age.

\- Enter monthly spending.

\- Select the number of clusters (K = 3, 4, or 5).

\- Predict the customer's cluster.

\- View clustering evaluation results.

\- View cluster summaries.

\- View clustering visualizations.



The application also includes input validation to prevent invalid negative values and attendance percentages outside the range of 0 to 100.



\### 8. Installation and Execution



\#### 8.1 Install Dependencies



Open a terminal in the project directory and run:



```bash

py -m pip install -r requirements.txt

```



\#### 8.2 Run the Application



Run the following command:



```bash

py app.py

```



After the application starts, open the local Gradio URL displayed in the terminal.



\#### 8.3 Run Individual Scripts



To execute the project components individually:



```bash

py src/preprocessing.py

py src/supervised\_learning.py

py src/unsupervised\_learning.py

py src/evaluation.py

py src/visualization.py

```

\#### 8.4 Reproducing the Unsupervised Experiment

`py -m src.synthetic_data` creates the combined dataset only while the active dataset is still the unchanged 900-row source. It refuses to overwrite existing synthetic/provenance records. The seed, original checksum, method, and output checksums are recorded in `datasets/dataset_unsupervised_manifest.json`. Tests of deterministic generation can be run without replacing the active dataset:

```bash
py -B -m unittest discover -s tests -v
```

If explicitly rebuilding approved artifacts, first retain `baseline_900/` and the current results, then regenerate the dataset from the verified 900-row source and run only the unsupervised operations in this order: `py -m src.unsupervised_learning`, `py -B -c "from src.evaluation import evaluate_kmeans_models; evaluate_kmeans_models()"`, `py -B -c "from src.visualization import generate_unsupervised_visualizations; generate_unsupervised_visualizations()"`, and `py -m src.cluster_comparison`. Running the entire `src/evaluation.py` or `src/visualization.py` also rewrites supervised outputs, which is unnecessary for this dataset change.



\### 9. Conclusion



This project demonstrates the implementation of Supervised Learning and Unsupervised Learning using Scikit-learn.



For Supervised Learning, KNN has higher accuracy, precision, and F1-score on the new feature-group holdout, while Perceptron has higher recall for the `Lulus` class.



For Unsupervised Learning, K-Means with K = 3 achieves the highest Silhouette Score on the approved 900-original + 100-synthetic dataset. All 900 original customers retain the same K=3 group membership after label alignment, but synthetic observations must not be presented as independently collected customers.



The Gradio dashboard provides an interactive way to test the models, view predictions, and understand the experimental results.



Overall, the project demonstrates how machine learning algorithms can be applied to classification and customer segmentation problems.



\---



\*\*End of Project Documentation\*\*
