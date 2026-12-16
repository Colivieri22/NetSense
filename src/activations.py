"""Legge cosa fanno i neuroni di NetSenseMLP per ogni connessione."""
import joblib
import numpy as np
import torch

from data import CLASSES, ROOT, encode_labels, load_split
from model import NetSenseMLP

MODELS_DIR = ROOT / "models"


def load_model_and_test():
    """Carica il modello addestrato e KDDTest+ gia' trasformato in numeri."""
    df = load_split("Test")
    y = encode_labels(df["family"])
    prep = joblib.load(MODELS_DIR / "preprocessor.joblib")
    X = torch.from_numpy(prep.transform(df).astype(np.float32))

    model = NetSenseMLP(n_features=X.shape[1], n_classes=len(CLASSES))
    model.load_state_dict(torch.load(MODELS_DIR / "netsense_mlp.pt"))
    model.eval()  # dropout spento: stessa connessione, stessa risposta
    return model, X, y, df


def get_activations(model, X):
    """Restituisce i valori di ogni strato per le connessioni in X."""
    captured = {}

    def save(name):
        def hook(module, args, output):
            captured[name] = torch.relu(output)  # come nel forward: Linear poi ReLU
        return hook

    handles = [
        model.hidden1.register_forward_hook(save("hidden1")),
        model.hidden2.register_forward_hook(save("hidden2")),
    ]
    with torch.no_grad():
        logits = model(X)
    for h in handles:
        h.remove()  # stacca le sonde, cosi' non restano attaccate al modello

    return {
        "input": X.numpy(),
        "hidden1": captured["hidden1"].numpy(),
        "hidden2": captured["hidden2"].numpy(),
        "output": torch.softmax(logits, dim=1).numpy(),
    }


if __name__ == "__main__":
    model, X, y, df = load_model_and_test()
    acts = get_activations(model, X[:5])
    for name, values in acts.items():
        print(f"{name:8s} forma {values.shape}  max {values.max():.2f}")
    print("Classi vere:", [CLASSES[i] for i in y[:5]])
    print("Previste:   ", [CLASSES[i] for i in acts["output"].argmax(axis=1)])