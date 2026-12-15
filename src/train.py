"""Addestra NetSenseMLP su KDDTrain+ e salva il modello migliore."""
import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import CLASSES, ROOT, build_preprocessor, encode_labels, load_split
from model import NetSenseMLP

SEED = 42
EPOCHS = 20
BATCH_SIZE = 256
LR = 1e-3

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

# 1. Dati: train e validation (10% messo da parte per controllarci)
df = load_split("Train")
y_all = encode_labels(df["family"])
df_train, df_val, y_train, y_val = train_test_split(
    df, y_all, test_size=0.1, stratify=y_all, random_state=SEED
)

# 2. Preprocessing: la ricetta impara SOLO dal train
prep = build_preprocessor()
X_train = prep.fit_transform(df_train).astype(np.float32)
X_val = prep.transform(df_val).astype(np.float32)
print("Feature dopo il preprocessing:", X_train.shape[1])

train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=1024)

# 3. Modello, funzione di errore, ottimizzatore
model = NetSenseMLP(n_features=X_train.shape[1], n_classes=len(CLASSES))

counts = np.bincount(y_train, minlength=len(CLASSES))
weights = (counts.sum() / counts) ** 0.5   # classi rare pesano di piu'
weights = weights / weights.mean()
print("Pesi per classe:", {c: round(float(w), 2) for c, w in zip(CLASSES, weights)})
loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# 4. Ciclo di training
best_val_loss = float("inf")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total = 0.0
    for xb, yb in train_dl:
        optimizer.zero_grad()          # azzera i gradienti del giro prima
        logits = model(xb)             # forward: la rete prova a indovinare
        loss = loss_fn(logits, yb)     # quanto ha sbagliato
        loss.backward()                # backward: di chi e' la colpa?
        optimizer.step()               # correggi un poco i pesi
        total += loss.item() * len(xb)
    train_loss = total / len(train_ds)

    model.eval()
    val_total, correct = 0.0, 0
    with torch.no_grad():
        for xb, yb in val_dl:
            logits = model(xb)
            val_total += loss_fn(logits, yb).item() * len(xb)
            correct += (logits.argmax(dim=1) == yb).sum().item()
    val_loss = val_total / len(val_ds)
    val_acc = correct / len(val_ds)

    mark = ""
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), MODELS_DIR / "netsense_mlp.pt")
        mark = "  <- salvato"
    print(f"epoca {epoch:2d}  train_loss {train_loss:.4f}  "
          f"val_loss {val_loss:.4f}  val_acc {val_acc:.3%}{mark}")

joblib.dump(prep, MODELS_DIR / "preprocessor.joblib")
print("Fatto. Modello e preprocessor in models/")