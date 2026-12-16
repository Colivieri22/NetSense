"""Scena 3D animata: le connessioni di KDDTest+ attraversano NetSense."""
import numpy as np
import plotly.graph_objects as go
import torch

from activations import get_activations, load_model_and_test
from data import CLASSES, ROOT
from layout3d import LAYER_GAP, grid_positions, strongest_edges

REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)
SEED = 42
PER_CLASS = 8  # connessioni per classe nell'animazione
LAYERS = ["input", "hidden1", "hidden2", "output"]
LAYER_NAMES = ["Ingresso", "hidden1", "hidden2", "Uscita"]

# 1. Scegli le connessioni: qualcuna per ogni classe, poi mescolate
model, X, y, df = load_model_and_test()
rng = np.random.default_rng(SEED)
chosen = []
for c in range(len(CLASSES)):
    idx = np.flatnonzero(y == c)
    chosen.extend(rng.choice(idx, size=min(PER_CLASS, len(idx)), replace=False))
chosen = rng.permutation(np.array(chosen))
acts = get_activations(model, X[torch.from_numpy(chosen)])

# 2. Posizioni dei neuroni, strato per strato
positions = [grid_positions(acts[name].shape[1], i) for i, name in enumerate(LAYERS)]
all_pos = np.vstack(positions)

# 3. Collegamenti piu' forti, tutti in una sola traccia di linee
weights = [model.hidden1.weight, model.hidden2.weight, model.output.weight]
ex, ey, ez = [], [], []
for i, (w, k) in enumerate(zip(weights, [2, 2, 4])):
    for src, dst in strongest_edges(w.detach().numpy(), k):
        a, b = positions[i][src], positions[i + 1][dst]
        ex += [a[0], b[0], None]  # None stacca una linea dalla successiva
        ey += [a[1], b[1], None]
        ez += [a[2], b[2], None]
edges = go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", hoverinfo="skip",
                     line=dict(color="rgba(160,160,160,0.25)", width=1),
                     showlegend=False)

# 4. Etichette: nome di ogni strato e nome di ogni classe in uscita
out_pos = positions[3]
labels = go.Scatter3d(
    x=[i * LAYER_GAP for i in range(4)] + list(out_pos[:, 0]),
    y=[0] * 4 + list(out_pos[:, 1] + 1.0),
    z=[4.0] * 4 + list(out_pos[:, 2]),
    mode="text", text=LAYER_NAMES + CLASSES, hoverinfo="skip",
    textfont=dict(color="white"), showlegend=False)

# 5. Ogni strato portato tra 0 e 1, cosi' i colori si confrontano
layer_values = [np.abs(acts["input"])] + [acts[n] for n in LAYERS[1:]]
tops = [v.max() or 1.0 for v in layer_values]
names = [f"{LAYER_NAMES[i]} · {CLASSES[n] if i == 3 else n}"
         for i, p in enumerate(positions) for n in range(len(p))]


def neurons(j):
    """I neuroni colorati per la connessione numero j."""
    level = np.concatenate([v[j] / t for v, t in zip(layer_values, tops)])
    return go.Scatter3d(
        x=all_pos[:, 0], y=all_pos[:, 1], z=all_pos[:, 2], mode="markers",
        marker=dict(size=3 + 9 * level, color=level, colorscale="Inferno",
                    cmin=0, cmax=1, colorbar=dict(title="Attivazione")),
        text=[f"{n}<br>valore {v:.2f}" for n, v in zip(names, level)],
        hoverinfo="text", showlegend=False)


def title(j):
    row = chosen[j]
    probs = acts["output"][j]
    true_c, pred_c = CLASSES[y[row]], CLASSES[probs.argmax()]
    esito = "corretto" if true_c == pred_c else "SBAGLIATO"
    return (f"Connessione {j + 1}/{len(chosen)} · "
            f"{df['protocol_type'].iloc[row]}/{df['service'].iloc[row]} · "
            f"vera: {true_c} · prevista: {pred_c} ({probs.max():.0%}) · {esito}")


# 6. Un fotogramma per connessione: cambia solo la traccia dei neuroni (la numero 1)
frames = [go.Frame(data=[neurons(j)], traces=[1], name=str(j),
                   layout=go.Layout(title_text=title(j)))
          for j in range(len(chosen))]

fig = go.Figure(data=[edges, neurons(0), labels], frames=frames)
fig.update_layout(
    title_text=title(0),
    template="plotly_dark",
    scene=dict(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
               aspectmode="data", camera=dict(eye=dict(x=-1.4, y=1.6, z=0.8))),
    updatemenus=[dict(type="buttons", x=0.02, y=0.08, buttons=[
        dict(label="Play", method="animate",
             args=[None, dict(frame=dict(duration=1500, redraw=True),
                              fromcurrent=True, transition=dict(duration=0))]),
        dict(label="Pausa", method="animate",
             args=[[None], dict(frame=dict(duration=0, redraw=False),
                                mode="immediate")]),
    ])],
    sliders=[dict(x=0.12, len=0.85, y=0.02,
                  currentvalue=dict(prefix="Connessione "),
                  steps=[dict(label=str(j + 1), method="animate",
                              args=[[str(j)], dict(mode="immediate",
                                    frame=dict(duration=0, redraw=True))])
                         for j in range(len(chosen))])],
)

out = REPORTS_DIR / "netsense_3d.html"
fig.write_html(out, include_plotlyjs="cdn", auto_play=False)
print(f"Scena salvata in {out}")