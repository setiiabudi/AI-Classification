# Weather Prediction Using Neural Network



## 1. Project Overview



This project implements a Neural Network model to predict weather classes based on environmental measurements.



The project uses Python and Scikit-learn to build, train, evaluate, and compare different Neural Network configurations. A Gradio web interface lets visitors explore how the trained model classifies seven weather measurements. It is an educational classification tool, not a location-based or future weather forecast.



## 2. Technologies Used



- Python

- Pandas

- NumPy

- Scikit-learn

- Matplotlib

- Seaborn

- Joblib

- Gradio



## 3. Dataset



The project uses `weather.csv` as its dataset.



The dataset contains 533,312 records with seven input features and one target variable.



### Input Features



1\. Pressure

2\. Global Radiation

3\. Mean Temperature

4\. Minimum Temperature

5\. Maximum Temperature

6\. Wind Speed

7\. Wind Bearing



### Target Variable



- `normalized\_label`



The target variable contains four numerical classes: 0, 1, 2, and 3. The dataset does not define the weather conditions represented by those labels; the app therefore presents them as numeric class IDs, not names such as "sunny" or "rainy".



## 4. Neural Network Implementation



This project uses the `MLPClassifier` algorithm from Scikit-learn.



The experiments compare 12 Neural Network configurations based on:



- Number of hidden layers: 1, 2, and 3.

- Number of neurons per hidden layer: 32, 64, 128, and 256.



### Model Parameters



- Activation Function: ReLU

- Optimizer: Adam

- Batch Size: 2048

- Learning Rate: 0.001

- Maximum Iterations: 50

- Early Stopping: True

- Validation Fraction: 0.1

- Number of Iterations Without Improvement: 5

- Random State: 42



## 5. Best Model Results



The best-performing configuration obtained from the experiments is:



| Metric | Result |

|---|---:|

| Configuration | 3 Hidden Layers - 256 Neurons |

| Architecture | (256, 256, 256) |

| Accuracy | 96.78% |

| Precision | 96.16% |

| Recall | 95.50% |

| F1-Score | 95.81% |

| Training Time | 887.84 seconds |



## 6. Project Structure



```text

Weather Classification/

|

|-- app.py

|-- README.md

|-- requirements.txt

|

|-- datasets/

|   |-- weather.csv

|

|-- models/

|   |-- best\_model.pkl

|   |-- scaler.pkl

|   |-- 12 experiment model files

|

|-- outputs/

|   |-- evaluation/

|   |   |-- classification\_report.csv

|   |   |-- confusion\_matrix.csv

|   |   |-- confusion\_matrix.png

|   |

|   |-- visualizations/

|       |-- best\_model\_summary.txt

|       |-- f1\_score\_comparison.png

|       |-- model\_performance\_comparison.png

|       |-- training\_time\_comparison.png

|

|-- src/

&#x20;   |-- evaluation.py

&#x20;   |-- experiment.py

&#x20;   |-- neural\_network.py

&#x20;   |-- preprocessing.py

&#x20;   |-- visualization.py

```



## 7. Installation



Make sure Python is installed on your computer.



Install the required libraries by running:



```bash

pip install -r requirements.txt

```



## 8. How to Run the Project



Run the following commands from the project root directory. If `models/best_model.pkl` and `models/scaler.pkl` are already present, you can skip the training and evaluation steps and launch the app directly.



### Step 1: Run Neural Network Experiments



```bash

py -m src.experiment

```



This command trains and compares the 12 Neural Network configurations.



### Step 2: Evaluate the Best Model



```bash

py -m src.evaluation

```



This command evaluates the best model and generates the classification report and confusion matrix.



### Step 3: Generate Visualizations



```bash

py -m src.visualization

```



This command generates charts to compare model performance, F1-scores, and training times.



### Step 4: Launch the Application



```bash

py app.py

```



Open the local Gradio URL displayed in the terminal to access the application.



## 9. Application Features



The Gradio application provides a simple form for seven measurements. Enter your own numbers or select **Isi contoh data** to fill the form with one verified dataset row, then select **Klasifikasikan**. The result shows the selected class (0–3) and explains that its model score is the highest among the available classes. The class IDs have no supplied weather-condition definitions.

Inputs must be finite numbers: pressure must be positive, radiation and wind speed cannot be negative, wind bearing must be 0–359°, and minimum temperature must not exceed mean or maximum temperature. Changing a value clears an outdated result. The range hints are based on the dataset, not hard limits.

The generated experiment reports and charts remain available under `outputs/`. The recorded accuracy should not be treated as a guarantee for new locations or time periods: the current experiment selects the best model using the test split, so independent validation is needed before making performance claims to the public.



## 10. Conclusion



This project demonstrates the implementation and evaluation of Neural Network models for weather classification.



By comparing different network architectures, the project identifies the best-performing configuration based on its evaluation metrics. The Gradio interface makes the trained model accessible through an interactive educational application without assigning unsupported meanings to class labels.
