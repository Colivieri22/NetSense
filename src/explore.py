"""Primo sguardo a NSL-KDD: forma, classi, protocolli, servizi, flag."""
import pandas as pd

from data import load_split

train = load_split("Train")
test = load_split("Test")

print("Righe e colonne  train:", train.shape, " test:", test.shape)
print()
print("Una connessione d'esempio:")
print(train.iloc[0][["duration", "protocol_type", "service", "flag",
                     "src_bytes", "dst_bytes", "label", "family"]])
print()
print("Famiglie nel train:")
print(train["family"].value_counts())
print()
print("Famiglie nel test:")
print(test["family"].value_counts())
print()
print("Protocolli (livello 4 del modello OSI):")
print(pd.crosstab(train["protocol_type"], train["family"]))
print()
print("I 10 servizi piu' frequenti:")
print(train["service"].value_counts().head(10))
print()
print("Stato della connessione TCP (flag) per famiglia:")
print(pd.crosstab(train["flag"], train["family"]))
print()
new_attacks = sorted(set(test["label"]) - set(train["label"]))
print(f"Attacchi che compaiono SOLO nel test ({len(new_attacks)}):", new_attacks)