import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATASET_PATH = "datasets/weather.csv"

FEATURE_COLUMNS = [
    "Pressure",
    "global_radiation",
    "temp_mean(c)",
    "temp_min(c)",
    "temp_max(c)",
    "Wind_Speed",
    "Wind_Bearing"
]

TARGET_COLUMN = "normalized_label"


def load_dataset():
    """
    Load weather dataset.
    """

    df = pd.read_csv(DATASET_PATH)

    print("Dataset successfully loaded!")
    print(f"Total data: {len(df)}")
    print(f"Total features: {len(FEATURE_COLUMNS)}")
    print(f"Target classes: {sorted(df[TARGET_COLUMN].unique())}")

    return df


def prepare_data():
    """
    Prepare dataset for neural network experiments.
    """

    df = load_dataset()

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Split dataset into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n=== DATA PREPROCESSING ===")
    print(f"Training data: {len(X_train_scaled)}")
    print(f"Testing data : {len(X_test_scaled)}")
    print("Feature scaling completed!")

    print("\n=== CLASS DISTRIBUTION ===")
    print(y.value_counts().sort_index())

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler
    )