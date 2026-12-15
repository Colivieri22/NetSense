"""Scarica i file di NSL-KDD nella cartella data/raw."""
from pathlib import Path
from urllib.request import urlretrieve

BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = ["KDDTrain+.txt", "KDDTest+.txt"]

raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)

for name in FILES:
    dest = raw_dir / name
    if dest.exists():
        print(f"{name} c'e' gia', salto")
        continue
    print(f"Scarico {name}...")
    urlretrieve(BASE_URL + name, dest)
    print(f"  salvato in {dest}")