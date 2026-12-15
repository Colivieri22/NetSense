"""Valuta il modello salvato su KDDTest+."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from data import CLASSES, ROOT, encode_labels, load_split
from model import NetSenseMLP

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

df = load_split("Test")
y_true = encode_labels(df["family"])

prep = joblib.load(MODELS_DIR / "preprocessor.joblib")
X = torch.from_numpy(prep.transform(df).astype(np.float32))

model = NetSenseMLP(n_features=X.shape[1], n_classes=len(CLASSES))
model.load_state_dict(torch.load(MODELS_DIR / "netsense_mlp.pt"))
model.eval()

with torch.no_grad():
    y_pred = model(X).argmax(dim=1).numpy()

print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3))

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
disp.plot(cmap="Blues", values_format="d")
plt.title("NetSense - matrice di confusione su KDDTest+")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
print("Immagine salvata in reports/confusion_matrix.png")

# Bonus: quanto bene distingue solo "normale" da "attacco"?
binary_true = y_true != 0
binary_pred = y_pred != 0
print(f"Normale vs attacco - accuracy: {(binary_true == binary_pred).mean():.3%}")