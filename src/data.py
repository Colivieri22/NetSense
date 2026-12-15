"""Caricamento e preprocessing di NSL-KDD."""
from pathlib import Path

import pandas as pd

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

# I 41 campi di ogni connessione, poi l'etichetta e la "difficolta'"
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

CATEGORICAL = ["protocol_type", "service", "flag"]
# Campi con valori enormi (byte, secondi): li "schiacciamo" con un logaritmo
HEAVY = ["duration", "src_bytes", "dst_bytes"]

# Ogni attacco specifico finisce in una delle 4 famiglie (piu' "normal")
ATTACK_FAMILY = {
    "normal": "normal",
    # DoS: saturare un servizio
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "mailbomb": "DoS",
    # Probe: ricognizione, scansioni
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L: da remoto a utente locale (es. indovinare password)
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L", "worm": "R2L",
    # U2R: da utente normale a root
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R",
    "perl": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}

CLASSES = ["normal", "DoS", "Probe", "R2L", "U2R"]


def load_split(name):
    """Legge KDDTrain+ o KDDTest+ e aggiunge la colonna 'family'."""
    df = pd.read_csv(RAW_DIR / f"KDD{name}+.txt", names=COLUMNS)
    df["family"] = df["label"].map(ATTACK_FAMILY)
    if df["family"].isna().any():
        unknown = sorted(df.loc[df["family"].isna(), "label"].unique())
        raise ValueError(f"Etichette senza famiglia: {unknown}")
    return df


def build_preprocessor():
    """Ricetta che trasforma una tabella di connessioni in numeri per la rete."""
    numeric = [c for c in COLUMNS[:41] if c not in CATEGORICAL]
    heavy = [c for c in numeric if c in HEAVY]
    light = [c for c in numeric if c not in HEAVY]

    log_then_scale = Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("heavy", log_then_scale, heavy),
        ("num", StandardScaler(), light),
    ])


def encode_labels(families):
    """'normal' -> 0, 'DoS' -> 1, 'Probe' -> 2, ... nell'ordine di CLASSES."""
    return families.map({name: i for i, name in enumerate(CLASSES)}).to_numpy()