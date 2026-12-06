"""Matrices de confusión y métricas por clase, compartidas por los notebooks 02 y 03.

Convención: filas = valor verdadero, columnas = valor extraído del texto. La columna `OMITTED` (∅) junta
las respuestas en que el extractor no encontró el atributo, que cuentan como error (exactitud estricta,
`vlmfid.eval.attributes`). Las columnas son primero las clases verdaderas (en el orden de `labels`, para
que la diagonal sea el acierto), luego los valores predichos que no son clases verdaderas y al final ∅.
"""

from __future__ import annotations

import math

import numpy as np

OMITTED = "∅"


def _isna(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def position_labels(xs, ys) -> list:
    """Posición combinada "<vertical>-<horizontal>" (formato del caption de M3DI, p. ej. "bottom-left").
    None si falta x o y: en la matriz 3 × 3 cuenta como omitida."""
    return [None if (_isna(x) or _isna(y)) else f"{y}-{x}" for x, y in zip(xs, ys)]


def confusion_table(true, pred, labels=None, normalize: bool = False):
    """Matriz de confusión como DataFrame (conteos, o fracción por fila con normalize=True).

    `labels` fija las filas y su orden; los valores verdaderos fuera de `labels` se ignoran.
    """
    import pandas as pd

    t = [None if _isna(v) else v for v in true]
    p = [OMITTED if _isna(v) else v for v in pred]
    if len(t) != len(p):
        raise ValueError(f"{len(t)} valores verdaderos para {len(p)} predichos")
    rows = list(labels) if labels is not None else sorted({v for v in t if v is not None}, key=str)
    extra = sorted({v for v in p if v not in rows and v != OMITTED}, key=str)
    cols = rows + extra + [OMITTED]
    ri, ci = {v: i for i, v in enumerate(rows)}, {v: j for j, v in enumerate(cols)}
    m = np.zeros((len(rows), len(cols)), dtype=float)
    for a, b in zip(t, p):
        if a in ri:
            m[ri[a], ci[b]] += 1
    if normalize:
        s = m.sum(axis=1, keepdims=True)
        m = np.divide(m, s, out=np.zeros_like(m), where=s > 0)
    return pd.DataFrame(m, index=pd.Index(rows, name="verdad"), columns=pd.Index(cols, name="predicho"))


def per_class_report(true, pred, labels=None):
    """Por clase verdadera: n, exactitud (recall), precisión, F1, fracción omitida y el error más
    frecuente ("confundida con"). Última fila "macro": promedio simple sobre clases (exactitud, precisión
    y F1) y el total de n. La precisión de una clase que nunca se predice es nan."""
    import pandas as pd

    ct = confusion_table(true, pred, labels)
    rows = []
    for c in ct.index:
        n = ct.loc[c].sum()
        tp = ct.at[c, c] if c in ct.columns else 0.0
        pred_c = ct[c].sum() if c in ct.columns else 0.0
        rec = tp / n if n else float("nan")
        prec = tp / pred_c if pred_c else float("nan")
        if math.isnan(prec) or math.isnan(rec):
            f1 = float("nan")
        else:
            f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        wrong = ct.loc[c].drop([c, OMITTED], errors="ignore")
        top = wrong.idxmax() if len(wrong) and wrong.max() > 0 else None
        rows.append({"clase": c, "n": int(n), "exactitud": rec, "precisión": prec, "F1": f1,
                     "omitida": ct.at[c, OMITTED] / n if n else float("nan"),
                     "confundida con": top, "frac. confusión": (wrong.max() / n) if (top is not None and n) else 0.0})
    out = pd.DataFrame(rows).set_index("clase")
    macro = {"n": int(out["n"].sum()), "exactitud": out["exactitud"].mean(),
             "precisión": out["precisión"].mean(), "F1": out["F1"].mean(),
             "omitida": (out["omitida"] * out["n"]).sum() / max(out["n"].sum(), 1),
             "confundida con": None, "frac. confusión": float("nan")}
    out.loc["macro"] = pd.Series(macro)
    return out


def plot_confusion(ax, ct_counts, title: str = "", min_annot: float = 0.05, fontsize: int = 6,
                   row_n: bool = True, cmap: str = "Blues"):
    """Dibuja una matriz de confusión normalizada por fila a partir de los CONTEOS.

    Anota las celdas con fracción ≥ `min_annot` y, con `row_n`, agrega el n de cada fila a su etiqueta.
    Devuelve el objeto de imagen (para una barra de color común).
    """
    m = ct_counts.to_numpy(dtype=float)
    s = m.sum(axis=1, keepdims=True)
    frac = np.divide(m, s, out=np.zeros_like(m), where=s > 0)
    im = ax.imshow(frac, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set_xticks(range(frac.shape[1]), [str(c) for c in ct_counts.columns], rotation=45, ha="right",
                  fontsize=fontsize + 1)
    ylabels = [f"{r} (n={int(n)})" if row_n else str(r) for r, n in zip(ct_counts.index, s[:, 0])]
    ax.set_yticks(range(frac.shape[0]), ylabels, fontsize=fontsize + 1)
    for i in range(frac.shape[0]):
        for j in range(frac.shape[1]):
            if frac[i, j] >= min_annot:
                ax.text(j, i, f"{frac[i, j]:.2f}", ha="center", va="center", fontsize=fontsize,
                        color="w" if frac[i, j] > 0.5 else "k")
    ax.set_xlabel("predicho (∅ = omitido)", fontsize=fontsize + 1)
    ax.set_ylabel("verdadero", fontsize=fontsize + 1)
    ax.set_title(title, fontsize=fontsize + 3)
    ax.grid(False)
    return im
