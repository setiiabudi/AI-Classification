
from sklearn.neural_network import MLPClassifier


# Neural Network configurations
CONFIGURATIONS = {
    "1 Hidden Layer - 32 Neurons": (32,),
    "1 Hidden Layer - 64 Neurons": (64,),
    "1 Hidden Layer - 128 Neurons": (128,),
    "1 Hidden Layer - 256 Neurons": (256,),

    "2 Hidden Layers - 32 Neurons": (32, 32),
    "2 Hidden Layers - 64 Neurons": (64, 64),
    "2 Hidden Layers - 128 Neurons": (128, 128),
    "2 Hidden Layers - 256 Neurons": (256, 256),

    "3 Hidden Layers - 32 Neurons": (32, 32, 32),
    "3 Hidden Layers - 64 Neurons": (64, 64, 64),
    "3 Hidden Layers - 128 Neurons": (128, 128, 128),
    "3 Hidden Layers - 256 Neurons": (256, 256, 256)
}


def create_model(hidden_layers):
    """
    Create a Neural Network model.
    """

    model = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        batch_size=2048,
        learning_rate_init=0.001,
        max_iter=50,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=42,
        tol=0.001
    )

    return model
