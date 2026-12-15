"""Comparaciones pareadas entre dos condiciones evaluadas sobre las MISMAS imágenes.

Misma lógica que el notebook 03 (§5, §7, §7b), extraída aquí para que el análisis de test
(`vlmfid.eval.final_analysis`) use una sola implementación.

  * paired_bootstrap: diferencia media a − b e IC 95 % por bootstrap pareado (remuestreo de imágenes).
  * mcnemar: prueba de McNemar con corrección de continuidad sobre aciertos 0/1 pareados.
"""

from __future__ import annotations

import math

import numpy as np


def paired_bootstrap(a, b, n_boot: int = 2000, seed: int = 0, rng=None):
    """Diferencia media a − b sobre las mismas imágenes e IC 95 % (percentiles 2.5 y 97.5).

    `a` y `b` son vectores alineados (un valor por imagen). Con `rng` se usa ese generador; si no,
    uno nuevo con `seed` (resultado determinista por llamada).
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if d.ndim != 1 or len(d) == 0:
        raise ValueError("a y b deben ser vectores no vacíos del mismo largo")
    rng = rng if rng is not None else np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mcnemar(ok_a, ok_b):
    """McNemar con corrección de continuidad. Devuelve (b, c, chi2, p).

    b = imágenes donde solo `a` acierta; c = solo `b` acierta. Con b + c = 0 no hay discordancias: p = 1.
    p = P(χ²₁ ≥ chi2) = erfc(√(chi2 / 2)).
    """
    a, b_ = np.asarray(ok_a, dtype=float), np.asarray(ok_b, dtype=float)
    if a.shape != b_.shape:
        raise ValueError(f"largos distintos: {a.shape} y {b_.shape}")
    b = int(((a == 1) & (b_ == 0)).sum())
    c = int(((a == 0) & (b_ == 1)).sum())
    if b + c == 0:
        return b, c, 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, float(chi2), float(math.erfc(math.sqrt(chi2 / 2)))
