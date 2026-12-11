"""Análisis del color: separa el error de **percepción** (matiz equivocado) del error de **nombre**
(matiz correcto, nombre de otra paleta). Solo análisis descriptivo: la métrica del protocolo sigue
siendo el nombre exacto sin prefijo (`vlmfid.eval.attributes`, decisión D1), que no cambia.

Por qué hace falta. En M3DI el nombre del color sale del matiz del objeto (`object_color`, matiz HSV
en [0, 1), verificado en el EDA, notebook 01 §6.2) **y** de una paleta (Tableau, CSS4 o XKCD) elegida
al azar por muestra, que la imagen no muestra (Daunhawer et al., 2023, §5.2). Un modelo puede ver bien
el matiz y aun así fallar el nombre exacto. Aquí cada nombre predicho se convierte en un matiz y se
compara con el matiz verdadero de la imagen.

Definiciones (todas en el círculo de matiz, 1 unidad = 360°):

* **Matiz de un nombre predicho.** El nombre del modelo no trae prefijo de paleta, y un mismo nombre
  puede existir en varias paletas con RGB distintos ("blue": CSS #0000ff, Tableau #1f77b4, XKCD #0343df).
  Se toma la lectura **más favorable**: el homónimo cuyo matiz queda más cerca del verdadero. Es
  coherente con D1, que trata a los homónimos como la misma clase.
* **Nombres acromáticos** (saturación < 0.15, el umbral del EDA: "white", "gray", "black"...): no tienen
  matiz. Su error de matiz se fija en 0.5 (el máximo): ningún color de M3DI es acromático (EDA: S ≥ 0.46
  en todos los nombres de referencia).
* **Tolerancia de matiz** (`hue_tolerance`): un cuantil de la distancia entre el matiz latente y el matiz
  del propio nombre de referencia, medido en los datos. Con q = 0.95, "matiz compatible" significa que
  el nombre predicho queda tan cerca del matiz verdadero como el 95 % de los nombres que el dataset
  mismo asigna. No es un hiperparámetro elegido a mano: sale de train.
* **Categorías de una respuesta** (`CATEGORIES`): correcto (nombre exacto) · matiz compatible (otro
  nombre, matiz dentro de la tolerancia: error de nombre o de paleta) · matiz incompatible (error de
  percepción o de vocabulario) · omitido (el extractor no encontró color).
* **Términos básicos** (`BASIC_TERMS`): 12 prototipos en CIELAB, los mismos del EDA (notebook 01 §6.3);
  cada color va al prototipo más cercano (ΔE76). Sirven para una matriz de confusión de color legible
  (12 clases en vez de ~100 nombres). Es una agregación de análisis, no una métrica del protocolo.

**Regla del generador** (sección final del módulo). Replica cómo el generador de M3DI nombra el color
(HSV(h,1,1), paleta al azar, vecino más cercano en RGB dentro de esa paleta). Con ella, cada imagen
tiene exactamente tres nombres válidos, uno por paleta, y una respuesta se clasifica en exacto · otra
paleta (válida, distinta paleta) · vecino (error de matiz dentro del ruido del render) · error ·
omitido (`GEN_CATEGORIES`). También es descriptivo: no cambia la métrica del protocolo ni la selección
de checkpoints. Antes de interpretarlo, `generator_check` debe reproducir los nombres del dataset.

Requiere matplotlib (tablas de nombres de color).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .attributes import normalize_color_name

PALETTES = ("tab", "css", "xkcd")
ACHROMATIC_S = 0.15                      # umbral de saturación del EDA (notebook 01 §6.1)
CATEGORIES = ("correcto", "matiz compatible", "matiz incompatible", "omitido")

# Prototipos de términos básicos (sRGB en [0, 1]); copiados del EDA, notebook 01 §6.3
BASIC_TERMS = {
    "red": (0.85, 0.10, 0.10),
    "orange": (1.00, 0.55, 0.00),
    "yellow": (1.00, 0.90, 0.10),
    "green": (0.10, 0.65, 0.15),
    "cyan": (0.00, 0.80, 0.85),
    "blue": (0.10, 0.25, 0.90),
    "purple": (0.50, 0.15, 0.65),
    "magenta": (0.90, 0.10, 0.80),
    "pink": (1.00, 0.60, 0.75),
    "white": (1.00, 1.00, 1.00),
    "gray": (0.50, 0.50, 0.50),
    "black": (0.00, 0.00, 0.00),
}


def _isna(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


# ── Paletas ─────────────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def _tables() -> dict[str, dict[str, tuple[float, float, float]]]:
    """Nombre normalizado -> RGB, por paleta (las tres de matplotlib que usa M3DI)."""
    import matplotlib.colors as mcolors

    src = {"tab": mcolors.TABLEAU_COLORS, "css": mcolors.CSS4_COLORS, "xkcd": mcolors.XKCD_COLORS}
    out: dict[str, dict] = {}
    for pal, table in src.items():
        out[pal] = {}
        for k, v in table.items():
            n = normalize_color_name(k)
            if n:
                out[pal][n] = tuple(float(c) for c in mcolors.to_rgb(v))
    return out


def reference_palette(raw_name: str) -> str:
    """Paleta del nombre de referencia CRUDO del caption: `tab:` -> tab, `xkcd:` -> xkcd, sin prefijo -> css."""
    s = str(raw_name).strip().lower()
    if s.startswith("tab:"):
        return "tab"
    if s.startswith("xkcd:"):
        return "xkcd"
    return "css"


def reference_rgb(raw_name: str) -> tuple[float, float, float] | None:
    """RGB exacto del nombre de referencia crudo (su paleta se conoce por el prefijo)."""
    return _tables()[reference_palette(raw_name)].get(normalize_color_name(raw_name))


@lru_cache(maxsize=4096)
def candidates(name: str) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    """Homónimos de un nombre sin prefijo: ((paleta, RGB), ...) en el orden de PALETTES."""
    n = normalize_color_name(name)
    return tuple((p, t[n]) for p, t in _tables().items() if n in t)


def palettes_of(name: str) -> tuple[str, ...]:
    """Paletas en que existe un nombre (normalizado)."""
    return tuple(p for p, _ in candidates(name))


# ── Matiz ───────────────────────────────────────────────────────────────────────────────────────
def hsv(rgb) -> np.ndarray:
    import matplotlib.colors as mcolors

    return mcolors.rgb_to_hsv(np.asarray(rgb, dtype=float))


def circ_dist(a, b):
    """Distancia en el círculo de matiz, en [0, 0.5]."""
    d = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) % 1.0
    return np.minimum(d, 1.0 - d)


@lru_cache(maxsize=4096)
def _candidate_hues(name: str) -> tuple[tuple[float, bool, tuple[float, float, float]], ...]:
    """(matiz, acromático, RGB) de cada homónimo."""
    out = []
    for _, rgb in candidates(name):
        h, s, _v = hsv(rgb)
        out.append((float(h), bool(s < ACHROMATIC_S), rgb))
    return tuple(out)


def _best_candidate(name, true_hue: float):
    """Homónimo más favorable: (error de matiz, RGB), o (nan, None) si el nombre no es de las paletas."""
    if _isna(name):
        return float("nan"), None
    best_e, best_rgb = float("nan"), None
    for h, achromatic, rgb in _candidate_hues(str(name)):
        e = 0.5 if achromatic else float(circ_dist(h, true_hue))
        if math.isnan(best_e) or e < best_e:
            best_e, best_rgb = e, rgb
    return best_e, best_rgb


def hue_error(name, true_hue: float) -> float:
    """Error de matiz de un nombre predicho frente al matiz verdadero (lectura más favorable entre
    homónimos). 0.5 si el nombre es acromático; nan si no hay nombre o no es de las paletas."""
    return _best_candidate(name, true_hue)[0]


def hue_tolerance(records: list[dict], q: float = 0.95) -> float:
    """Cuantil q de |matiz(nombre de referencia) − matiz latente| en `records` (registros del manifiesto).

    Mide cuánto se aleja el dataset mismo del matiz al nombrar el color: es la tolerancia natural para
    decir que un nombre es "compatible" con el matiz de la imagen.
    """
    d = []
    for r in records:
        rgb = reference_rgb(r["latents_text"]["object_color_name"])
        if rgb is not None:
            d.append(float(circ_dist(hsv(rgb)[0], float(r["latents_image"]["object_color"]))))
    if not d:
        raise ValueError("ningún registro con nombre de color resoluble")
    return float(np.quantile(d, q))


# ── Términos básicos ────────────────────────────────────────────────────────────────────────────
def srgb_to_lab(rgb) -> np.ndarray:
    """sRGB en [0, 1] -> CIELAB (D65), igual que el EDA."""
    rgb = np.asarray(rgb, dtype=float)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    e = (6 / 29) ** 3
    f = np.where(xyz > e, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


@lru_cache(maxsize=1)
def _basic_lab() -> tuple[tuple[str, ...], np.ndarray]:
    return tuple(BASIC_TERMS), srgb_to_lab(np.array(list(BASIC_TERMS.values())))


def basic_term(rgb) -> str | None:
    """Término básico más cercano en CIELAB (ΔE76) a un RGB; None si rgb es None."""
    if rgb is None:
        return None
    names, labs = _basic_lab()
    lab = srgb_to_lab(np.asarray(rgb, dtype=float))
    return names[int(np.argmin(((labs - lab) ** 2).sum(-1)))]


# ── Por respuesta ───────────────────────────────────────────────────────────────────────────────
def color_category(pred, ref_raw: str, true_hue: float, tol: float) -> str:
    """Categoría de una respuesta (ver CATEGORIES). `pred` es el nombre extraído (normalizado o None)."""
    if _isna(pred):
        return "omitido"
    if normalize_color_name(pred) == normalize_color_name(ref_raw):
        return "correcto"
    e = hue_error(pred, true_hue)
    return "matiz compatible" if (not math.isnan(e) and e <= tol) else "matiz incompatible"


def annotate_color(pred_names, ref_raw_names, true_hues, tol: float) -> dict[str, list]:
    """Columnas de análisis de color, una entrada por respuesta.

        ref_palette  paleta del nombre de referencia (tab | css | xkcd)
        hue_err      error de matiz del nombre predicho (nan si omitido)
        category     una de CATEGORIES
        true_basic   término básico del nombre de referencia (su RGB exacto)
        pred_basic   término básico del nombre predicho (homónimo más favorable; None si omitido)
    """
    n = len(pred_names)
    if not (len(ref_raw_names) == len(true_hues) == n):
        raise ValueError("pred_names, ref_raw_names y true_hues deben tener el mismo largo")
    out = {k: [] for k in ("ref_palette", "hue_err", "category", "true_basic", "pred_basic")}
    for p, ref, h in zip(pred_names, ref_raw_names, true_hues):
        h = float(h)
        e, rgb = _best_candidate(p, h)
        out["ref_palette"].append(reference_palette(ref))
        out["hue_err"].append(e)
        out["category"].append(color_category(p, ref, h, tol))
        out["true_basic"].append(basic_term(reference_rgb(ref)))
        out["pred_basic"].append(basic_term(rgb))
    return out


# ── Tablas por run (pandas) ─────────────────────────────────────────────────────────────────────
CEILING_LABEL = "lector del techo"


def color_reference(train_records: list[dict], eval_records: list[dict], q: float = 0.95, n_bins: int = 360):
    """Referencia de color por imagen evaluada y tolerancia de matiz.

    Devuelve (ref, tol). `ref` es un DataFrame indexado por id con:
        true_hue      matiz latente del objeto (object_color)
        ref_raw       nombre de referencia crudo, con prefijo de paleta
        ref_hue_err   |matiz(nombre de referencia) − matiz latente|: cuánto se aleja el dataset mismo
        ceiling_pred  nombre que daría el lector del techo (`color_ceiling_reader`, ajustado en train)
    `tol` = `hue_tolerance(train_records, q)`.
    """
    import pandas as pd

    from .attributes import color_ceiling_predict, color_ceiling_reader

    hues = [float(r["latents_image"]["object_color"]) for r in eval_records]
    raws = [str(r["latents_text"]["object_color_name"]) for r in eval_records]
    err = []
    for raw, h in zip(raws, hues):
        rgb = reference_rgb(raw)
        err.append(float(circ_dist(hsv(rgb)[0], h)) if rgb is not None else float("nan"))
    ref = pd.DataFrame({"true_hue": hues, "ref_raw": raws, "ref_hue_err": err},
                       index=pd.Index([str(r["id"]) for r in eval_records], name="id"))
    ref["ceiling_pred"] = color_ceiling_predict(color_ceiling_reader(train_records, n_bins), eval_records, n_bins)
    return ref, hue_tolerance(train_records, q)


def add_color_columns(df, ref, tol: float):
    """Agrega a un run cargado (una fila por imagen, índice = id, columna `pred_color`) las columnas
    `c_*` de `annotate_color`, `true_hue`, `ceiling_pred` y `c_as_ceiling` (el nombre predicho es el
    que elegiría el lector del techo)."""
    r = ref.reindex(df.index)
    if r["true_hue"].isna().any():
        raise ValueError(f"{int(r['true_hue'].isna().sum())} ids del run sin referencia de color")
    ann = annotate_color(df["pred_color"].tolist(), r["ref_raw"].tolist(), r["true_hue"].tolist(), tol)
    out = df.copy()
    for k, v in ann.items():
        out[f"c_{k}"] = v
    out["true_hue"] = r["true_hue"].to_numpy()
    out["ceiling_pred"] = r["ceiling_pred"].to_numpy()
    out["c_as_ceiling"] = [(not _isna(p)) and (not _isna(c)) and normalize_color_name(p) == c
                           for p, c in zip(out["pred_color"], out["ceiling_pred"])]
    return out


def ceiling_run(ref, tol: float):
    """El lector del techo como si fuera un run más (para ponerlo al lado de los modelos)."""
    import pandas as pd

    df = pd.DataFrame({"pred_color": ref["ceiling_pred"].tolist()}, index=ref.index)
    df["true_color"] = [normalize_color_name(x) for x in ref["ref_raw"]]
    df["ok_color"] = [float((not _isna(p)) and p == t) for p, t in zip(df["pred_color"], df["true_color"])]
    return add_color_columns(df, ref, tol)


def _entropy_bits(values) -> float:
    import pandas as pd

    s = pd.Series([v for v in values if not _isna(v)])
    if s.empty:
        return float("nan")
    p = s.value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum())


def color_summary(runs: dict):
    """Una fila por run (dict etiqueta -> DataFrame con columnas de `add_color_columns`):
    fracción de cada categoría, exactitud dentro de las respuestas de matiz compatible, mediana y p90
    del error de matiz en grados (respuestas con color), nombres distintos, entropía de los nombres
    predichos (bits) y fracción que coincide con el lector del techo."""
    import pandas as pd

    rows = []
    for label, df in runs.items():
        cat = pd.Series(df["c_category"])
        frac = {c: float((cat == c).mean()) for c in CATEGORIES}
        said = df["c_hue_err"].notna()
        deg = df.loc[said, "c_hue_err"].astype(float) * 360
        ok_or_compat = frac["correcto"] + frac["matiz compatible"]
        rows.append({"run": label, "n": len(df), **frac,
                     "matiz bien (correcto + compatible)": ok_or_compat,
                     "exactitud | matiz bien": frac["correcto"] / ok_or_compat if ok_or_compat else float("nan"),
                     "error matiz mediana (°)": float(deg.median()) if len(deg) else float("nan"),
                     "error matiz p90 (°)": float(deg.quantile(0.9)) if len(deg) else float("nan"),
                     "nombres distintos": int(pd.Series(df["pred_color"]).dropna().nunique()),
                     "H nombres (bits)": _entropy_bits(df["pred_color"]),
                     "= lector del techo": float(pd.Series(df["c_as_ceiling"]).mean())})
    return pd.DataFrame(rows).set_index("run")


def accuracy_by_palette(runs: dict):
    """Exactitud de color por paleta del nombre de referencia (tab | css | xkcd), y la fracción con el
    matiz bien (correcto + compatible). Columnas MultiIndex (medida, paleta)."""
    import pandas as pd

    rows = []
    for label, df in runs.items():
        cat = pd.Series(df["c_category"], index=df.index)
        pal = pd.Series(df["c_ref_palette"], index=df.index)
        for p in PALETTES:
            m = pal == p
            rows.append({"run": label, "paleta": p, "n": int(m.sum()),
                         "exactitud": float((cat[m] == "correcto").mean()) if m.any() else float("nan"),
                         "matiz bien": float(cat[m].isin(["correcto", "matiz compatible"]).mean()) if m.any()
                         else float("nan")})
    t = pd.DataFrame(rows)
    return t.pivot(index="run", columns="paleta", values=["exactitud", "matiz bien", "n"]).reindex(
        columns=PALETTES, level=1).loc[list(runs)]


def accuracy_by_hue(runs: dict, n_bins: int = 24, measure: str = "exactitud"):
    """Por intervalo del matiz verdadero (centro en grados): exactitud de color (`measure="exactitud"`)
    o fracción con el matiz bien (`measure="matiz bien"`). Una columna por run."""
    import pandas as pd

    out = {}
    for label, df in runs.items():
        b = np.minimum((np.asarray(df["true_hue"], dtype=float) * n_bins).astype(int), n_bins - 1)
        cat = pd.Series(df["c_category"], index=df.index)
        hit = (cat == "correcto") if measure == "exactitud" else cat.isin(["correcto", "matiz compatible"])
        out[label] = pd.Series(hit.to_numpy(dtype=float)).groupby(b).mean()
    t = pd.DataFrame(out)
    t.index = [(i + 0.5) * 360 / n_bins for i in t.index]
    t.index.name = "matiz (°)"
    return t


def name_usage(df, top: int = 10):
    """Nombres de color más usados por un run: veces, fracción de las respuestas, exactitud cuando lo usa,
    paletas en que existe el nombre y término básico."""
    import pandas as pd

    said = df[pd.Series(df["pred_color"], index=df.index).notna()]
    if said.empty:
        return pd.DataFrame()
    g = said.groupby("pred_color")
    t = pd.DataFrame({"n": g.size(), "exactitud al usarlo": g["ok_color"].mean()})
    t["frac respuestas"] = t["n"] / len(df)
    t["paletas"] = [",".join(palettes_of(n)) for n in t.index]
    t["término básico"] = [basic_term(candidates(n)[0][1]) if candidates(n) else None for n in t.index]
    return t.sort_values("n", ascending=False).head(top)


# ── Figuras ─────────────────────────────────────────────────────────────────────────────────────
CATEGORY_COLORS = {"correcto": "#2a9d8f", "matiz compatible": "#e9c46a", "matiz incompatible": "#e76f51",
                   "omitido": "#bbbbbb"}


def plot_color_breakdown(ax, summary, ceiling: float | None = None, categories=CATEGORIES, colors=None):
    """Barras horizontales apiladas con la fracción de cada categoría por run (`color_summary` o
    `generator_summary`, con sus `categories` y `colors`)."""
    colors = colors or CATEGORY_COLORS
    labels = list(summary.index)
    left = np.zeros(len(labels))
    for c in categories:
        v = summary[c].to_numpy(dtype=float)
        ax.barh(range(len(labels)), v, left=left, color=colors[c], label=c, edgecolor="w", lw=0.5)
        for i, (x0, w) in enumerate(zip(left, v)):
            if w >= 0.06:
                ax.text(x0 + w / 2, i, f"{w:.2f}", ha="center", va="center", fontsize=7)
        left += v
    if ceiling is not None:
        ax.axvline(ceiling, color="k", ls="--", lw=1, label=f"techo del color ({ceiling:.3f})")
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("fracción de imágenes")
    ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(False)


def plot_hue_error_cdf(ax, runs: dict, tol: float, ref=None):
    """Distribución acumulada del error de matiz (grados) entre las respuestas con color. Con `ref`
    (de `color_reference`) agrega la curva de los nombres del propio dataset."""
    grid = np.linspace(0, 180, 361)
    if ref is not None:
        e = np.sort(ref["ref_hue_err"].dropna().to_numpy() * 360)
        ax.plot(grid, np.searchsorted(e, grid, side="right") / max(len(e), 1), "k:", lw=1.5,
                label="nombres del dataset")
    for label, df in runs.items():
        e = df["c_hue_err"].dropna().to_numpy(dtype=float) * 360
        if len(e):
            e = np.sort(e)
            ax.plot(grid, np.searchsorted(e, grid, side="right") / len(e), lw=1.2, label=label)
    ax.axvline(tol * 360, color="grey", ls="--", lw=1, label=f"tolerancia ({tol * 360:.0f}°)")
    ax.set(xlabel="error de matiz del nombre predicho (°)", ylabel="fracción acumulada", xlim=(0, 180), ylim=(0, 1))
    ax.legend(fontsize=7)


def plot_accuracy_by_hue(ax, table, ylabel: str = "exactitud de color"):
    """Curvas de `accuracy_by_hue` con una franja de matiz debajo del eje."""
    import matplotlib.colors as mcolors

    for c in table.columns:
        ls = "k--" if c == CEILING_LABEL else "-"
        ax.plot(table.index, table[c], ls, marker=".", lw=1.2, label=c)
    strip = mcolors.hsv_to_rgb(np.stack([np.linspace(0, 1, 360), np.ones(360), np.ones(360)], axis=-1))
    ax.imshow(strip[None], extent=(0, 360, -0.08, -0.02), aspect="auto")
    ax.set(xlim=(0, 360), ylim=(-0.08, 1.0), xlabel="matiz verdadero del objeto (°)", ylabel=ylabel)
    ax.set_xticks(range(0, 361, 60))
    ax.legend(fontsize=7, ncol=2)


# ── Regla del generador de M3DI ─────────────────────────────────────────────────────────────────
# Fuente: repo `imantdaunhawer/Multimodal3DIdent`, generate_latents.py (clase ColorPalette y
# hue_to_colorname). La regla, citada del código:
#   1. RGB del matiz: colorsys.hsv_to_rgb(h, 1.0, 1.0)  (saturación y brillo fijos en 1)
#   2. paleta al azar, uniforme, por muestra: Tableau, CSS4 o XKCD de matplotlib
#   3. nombre: el color de esa paleta más cercano por distancia euclidiana en RGB [0, 1], sobre TODA la
#      paleta; empate -> el primero (comparación estricta)
#   4. el nombre es la llave de matplotlib tal cual (con `tab:` / `xkcd:`); el caption la copia sin cambios
# La tabla RGB -> nombre se construye como un dict, así que dos nombres con el mismo RGB (CSS4: aqua/cyan,
# fuchsia/magenta, gray/grey...) quedan en la posición del primero y con el nombre del último. Se replica.
# No verificado: que el dataset publicado (Zenodo) se haya generado con esta versión del código; por eso
# `generator_check` mide cuánto reproduce la regla los nombres reales antes de usarla.
GEN_CATEGORIES = ("exacto", "otra paleta", "vecino", "error", "omitido")
GEN_COLORS = {"exacto": "#2a9d8f", "otra paleta": "#8ecae6", "vecino": "#e9c46a", "error": "#e76f51",
              "omitido": "#bbbbbb"}
_MPL_TABLE = {"tab": "TABLEAU_COLORS", "css": "CSS4_COLORS", "xkcd": "XKCD_COLORS"}


@lru_cache(maxsize=1)
def _generator_tables() -> dict[str, tuple[tuple[str, ...], np.ndarray]]:
    """Por paleta: (nombres crudos, RGB) en el orden y con la deduplicación del generador."""
    import matplotlib.colors as mcolors

    out = {}
    for pal, attr in _MPL_TABLE.items():
        rgb_to_name: dict[tuple, str] = {}
        for name, hx in getattr(mcolors, attr).items():
            rgb_to_name[tuple(float(c) for c in mcolors.to_rgb(hx))] = name
        out[pal] = (tuple(rgb_to_name.values()), np.array(list(rgb_to_name.keys()), dtype=float))
    return out


def generator_rgb(hues) -> np.ndarray:
    """RGB que usa el generador para un matiz: HSV(h, 1, 1). Acepta escalar o arreglo; devuelve (..., 3)."""
    import matplotlib.colors as mcolors

    h = np.asarray(hues, dtype=float) % 1.0
    return mcolors.hsv_to_rgb(np.stack([h, np.ones_like(h), np.ones_like(h)], axis=-1))


def generator_names(hues, palette: str, chunk: int = 4096) -> np.ndarray:
    """Nombre crudo que el generador asigna a cada matiz dentro de `palette` (tab | css | xkcd)."""
    names, table = _generator_tables()[palette]
    rgb = generator_rgb(np.atleast_1d(np.asarray(hues, dtype=float)))
    idx = np.empty(len(rgb), dtype=int)
    for i in range(0, len(rgb), chunk):                 # XKCD tiene 949 colores: por bloques
        d = ((rgb[i:i + chunk, None, :] - table[None]) ** 2).sum(-1)
        idx[i:i + chunk] = d.argmin(axis=1)             # argmin devuelve el primero ante empate
    return np.asarray(names, dtype=object)[idx]


def valid_names(hue: float) -> dict[str, str]:
    """Los tres nombres que el generador pudo escribir para este matiz, uno por paleta (crudos)."""
    return {p: str(generator_names([hue], p)[0]) for p in PALETTES}


def generator_check(records: list[dict]):
    """¿Reproduce la regla del generador los nombres del dataset? La paleta de cada muestra se lee del
    prefijo del nombre de referencia. Devuelve (resumen por paleta, discrepancias).

    resumen:  n, reproduce (nombre crudo idéntico) y reproduce sin prefijo (normalizado), por paleta y total.
    discrepancias: id, matiz, paleta, nombre del dataset, nombre de la regla, distancia RGB de cada uno.
    """
    import pandas as pd

    hues = np.array([float(r["latents_image"]["object_color"]) for r in records])
    raws = np.array([str(r["latents_text"]["object_color_name"]) for r in records], dtype=object)
    pals = np.array([reference_palette(x) for x in raws], dtype=object)
    gen = np.empty(len(records), dtype=object)
    for p in PALETTES:
        m = pals == p
        if m.any():
            gen[m] = generator_names(hues[m], p)
    exact = np.array([g.strip().lower() == r.strip().lower() for g, r in zip(gen, raws)])
    norm = np.array([normalize_color_name(g) == normalize_color_name(r) for g, r in zip(gen, raws)])
    rows = [{"paleta": p, "n": int((pals == p).sum()), "reproduce": float(exact[pals == p].mean()),
             "reproduce sin prefijo": float(norm[pals == p].mean())} for p in PALETTES if (pals == p).any()]
    rows.append({"paleta": "total", "n": len(records), "reproduce": float(exact.mean()),
                 "reproduce sin prefijo": float(norm.mean())})
    rgb = generator_rgb(hues)
    bad = np.nonzero(~exact)[0]

    def _d(name, i):
        ref = reference_rgb(name)
        return float(np.linalg.norm(np.asarray(ref) - rgb[i])) if ref is not None else float("nan")

    mism = pd.DataFrame({"id": [str(records[i].get("id", i)) for i in bad], "matiz": hues[bad],
                         "paleta": pals[bad], "nombre dataset": raws[bad], "nombre regla": gen[bad],
                         "dist RGB dataset": [_d(raws[i], i) for i in bad],
                         "dist RGB regla": [_d(gen[i], i) for i in bad]})
    return pd.DataFrame(rows).set_index("paleta"), mism


def name_intervals(palette: str, n: int = 3600):
    """Tramos de matiz que el generador asigna a cada nombre de `palette` (grilla de n puntos).

    Columnas: nombre, desde (°), hasta (°), ancho (°). Un nombre que cruza 0° aparece en dos tramos.
    """
    import pandas as pd

    grid = (np.arange(n) + 0.5) / n
    names = generator_names(grid, palette)
    cut = np.nonzero(names[1:] != names[:-1])[0] + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, n]
    return pd.DataFrame({"nombre": names[starts], "desde (°)": starts * 360 / n, "hasta (°)": ends * 360 / n,
                         "ancho (°)": (ends - starts) * 360 / n})


def interval_of(raw_name: str, n: int = 3600):
    """Tramo(s) de matiz del generador para un nombre crudo, en su propia paleta (por el prefijo)."""
    t = name_intervals(reference_palette(raw_name), n)
    return t[t["nombre"].str.lower() == str(raw_name).strip().lower()]


def delta_e2000(lab1, lab2) -> np.ndarray:
    """ΔE2000 (CIEDE2000, kL = kC = kH = 1) entre colores CIELAB; formulación de Sharma, Wu y Dalal (2005)."""
    L1, a1, b1 = np.moveaxis(np.asarray(lab1, dtype=float), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(lab2, dtype=float), -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0.0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lpm = (L1 + L2) / 2
    Cpm = (C1p + C2p) / 2
    hsum = h1p + h2p
    hpm = np.where(np.abs(h1p - h2p) <= 180, hsum / 2, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2))
    hpm = np.where(C1p * C2p == 0, hsum, hpm)
    T = (1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm))
         + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63)))
    dtheta = 30 * np.exp(-(((hpm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    Sc = 1 + 0.045 * Cpm
    Sh = 1 + 0.015 * Cpm * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def name_report(raw_names) -> tuple:
    """Ficha de un grupo de nombres crudos y sus distancias de a pares.

    ficha: hex, matiz (°), S, V, paleta y tramo del generador (desde, hasta, ancho en grados).
    pares: diferencia de matiz (°), ΔE2000 entre los RGB de los nombres y ΔE2000 entre los colores HSV(h,1,1)
    de los centros de sus tramos (lo que el generador "pensaba" al elegirlos).
    """
    import matplotlib.colors as mcolors
    import pandas as pd

    raw_names = list(raw_names)
    rows = []
    for nm in raw_names:
        rgb = reference_rgb(nm)
        if rgb is None:
            raise ValueError(f"{nm!r} no es un nombre de las paletas de M3DI")
        h, s, v = hsv(rgb)
        iv = interval_of(nm)
        rows.append({"nombre": nm, "hex": mcolors.to_hex(rgb), "matiz (°)": float(h) * 360, "S": float(s),
                     "V": float(v), "paleta": reference_palette(nm),
                     "tramo desde (°)": float(iv["desde (°)"].min()) if len(iv) else float("nan"),
                     "tramo hasta (°)": float(iv["hasta (°)"].max()) if len(iv) else float("nan"),
                     "ancho tramo (°)": float(iv["ancho (°)"].sum()) if len(iv) else 0.0})
    card = pd.DataFrame(rows).set_index("nombre")
    pairs = []
    for i, a in enumerate(raw_names):
        for b in raw_names[i + 1:]:
            ra, rb = np.asarray(reference_rgb(a)), np.asarray(reference_rgb(b))
            ca = (card.at[a, "tramo desde (°)"] + card.at[a, "tramo hasta (°)"]) / 2 / 360
            cb = (card.at[b, "tramo desde (°)"] + card.at[b, "tramo hasta (°)"]) / 2 / 360
            pairs.append({"A": a, "B": b,
                          "Δ matiz (°)": float(circ_dist(hsv(ra)[0], hsv(rb)[0])) * 360,
                          "ΔE2000 (RGB del nombre)": float(delta_e2000(srgb_to_lab(ra), srgb_to_lab(rb))),
                          "ΔE2000 (centro de tramo, HSV(h,1,1))": float(delta_e2000(
                              srgb_to_lab(generator_rgb(ca)), srgb_to_lab(generator_rgb(cb))))
                          if not (math.isnan(ca) or math.isnan(cb)) else float("nan")})
    return card, pd.DataFrame(pairs).set_index(["A", "B"])


def plot_palette_map(ax, lo: float = 0.0, hi: float = 360.0, highlight=(), n: int = 3600, label_min: float = 2.0):
    """Tres franjas (Tableau, CSS4, XKCD) con el nombre que el generador asigna a cada matiz en [lo, hi]
    grados; cada tramo pintado con el RGB de su nombre. Los nombres de `highlight` van con borde negro."""
    from matplotlib.patches import Rectangle

    hl = {str(x).strip().lower() for x in highlight}
    for row, pal in enumerate(PALETTES):
        t = name_intervals(pal, n)
        t = t[(t["hasta (°)"] > lo) & (t["desde (°)"] < hi)]
        for _, r in t.iterrows():
            x0, x1 = max(r["desde (°)"], lo), min(r["hasta (°)"], hi)
            rgb = reference_rgb(r["nombre"])
            strong = r["nombre"].lower() in hl
            ax.add_patch(Rectangle((x0, row), x1 - x0, 0.9, facecolor=rgb, edgecolor="k" if strong else "w",
                                   lw=2.0 if strong else 0.3, zorder=3 if strong else 2))
            if x1 - x0 >= label_min:
                lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                ax.text((x0 + x1) / 2, row + 0.45, normalize_color_name(r["nombre"]), rotation=90, ha="center",
                        va="center", fontsize=6, color="k" if lum > 0.5 else "w", zorder=4)
    grid = np.linspace(lo, hi, 400) / 360
    ax.imshow(generator_rgb(grid)[None], extent=(lo, hi, -0.6, -0.1), aspect="auto")
    ax.set_yticks([-0.35, 0.45, 1.45, 2.45], ["HSV(h,1,1)", "Tableau", "CSS4", "XKCD"], fontsize=8)
    ax.set(xlim=(lo, hi), ylim=(-0.6, len(PALETTES)), xlabel="matiz latente del objeto (°)")
    ax.grid(False)


# ── Matiz renderizado (ruido de la imagen) ──────────────────────────────────────────────────────
def _circ_mean(h) -> float:
    h = np.asarray(h, dtype=float)
    return float((np.angle(np.exp(2j * np.pi * h).mean()) / (2 * np.pi)) % 1.0) if h.size else float("nan")


def render_hue(path, border: int = 6, de_min: float = 30.0, s_min: float = 0.2, v_min: float = 0.12,
               min_pix: int = 30) -> float:
    """Matiz del objeto tal como se ve en la imagen (media circular de sus pixeles).

    El objeto se segmenta SOLO por contraste con el fondo (ΔE76 > `de_min` frente a la mediana del marco de
    `border` pixeles), sin usar el matiz verdadero. Así la estimación no está sesgada hacia la verdad
    (la segmentación del EDA, notebook 01, sí filtraba por el matiz verdadero). Umbrales de ΔE, S y V
    tomados del EDA. nan si quedan menos de `min_pix` pixeles cromáticos.
    """
    import matplotlib.colors as mcolors
    from PIL import Image

    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    frame = np.concatenate([a[:border].reshape(-1, 3), a[-border:].reshape(-1, 3),
                            a[:, :border].reshape(-1, 3), a[:, -border:].reshape(-1, 3)])
    de = np.linalg.norm(srgb_to_lab(a) - srgb_to_lab(np.median(frame, axis=0)), axis=-1)
    hsv_img = mcolors.rgb_to_hsv(a)
    m = (de > de_min) & (hsv_img[..., 1] > s_min) & (hsv_img[..., 2] > v_min)
    return _circ_mean(hsv_img[..., 0][m]) if m.sum() >= min_pix else float("nan")


def render_noise(records: list[dict], root, n: int | None = 2000, seed: int = 0):
    """Desvío entre el matiz renderizado y el latente, imagen por imagen (muestra de `n`, determinista).

    Columnas: true_hue, pixel_hue, dist (en [0, 0.5]; 1 = 360°). Índice: id."""
    import pandas as pd
    from pathlib import Path

    idx = np.arange(len(records))
    if n is not None and n < len(records):
        idx = np.sort(np.random.default_rng(seed).choice(len(records), size=n, replace=False))
    rows = []
    for i in idx:
        r = records[int(i)]
        h = float(r["latents_image"]["object_color"])
        ph = render_hue(Path(root) / r["image_path"])
        rows.append({"id": str(r["id"]), "true_hue": h, "pixel_hue": ph,
                     "dist": float(circ_dist(ph, h)) if not math.isnan(ph) else float("nan")})
    return pd.DataFrame(rows).set_index("id")


# ── Por respuesta, según la regla del generador ─────────────────────────────────────────────────
def generator_category(pred, ref_raw: str, true_hue: float, noise: float, valid=None) -> str:
    """Categoría de una respuesta según la regla del generador (ver GEN_CATEGORIES).

    exacto       el nombre del caption (sin prefijo; la métrica del protocolo, D1)
    otra paleta  uno de los otros nombres que el generador pudo escribir para ESTE matiz (correcto, otra paleta)
    vecino       fuera de los tres, pero su error de matiz es <= `noise` (el desvío propio del render)
    error        fuera de los tres y más lejos que `noise`
    omitido      sin color
    `valid`: los tres nombres crudos (de `valid_names`), para no recalcularlos.
    """
    if _isna(pred):
        return "omitido"
    p = normalize_color_name(pred)
    if p == normalize_color_name(ref_raw):
        return "exacto"
    valid = valid if valid is not None else valid_names(true_hue).values()
    if p in {normalize_color_name(v) for v in valid}:
        return "otra paleta"
    e = hue_error(pred, true_hue)
    return "vecino" if (not math.isnan(e) and e <= noise) else "error"


def add_generator_columns(df, ref, noise: float):
    """Agrega a un run con columnas de `add_color_columns` (o al menos `pred_color` e índice = id):
    g_valid_tab/css/xkcd (los tres nombres válidos), g_category (GEN_CATEGORIES), g_valid (exacto u otra
    paleta), g_hue_err_deg (error de matiz del nombre, grados; 180 si acromático)."""
    r = ref.reindex(df.index)
    if r["true_hue"].isna().any():
        raise ValueError(f"{int(r['true_hue'].isna().sum())} ids del run sin referencia de color")
    hues = r["true_hue"].to_numpy(dtype=float)
    out = df.copy()
    val = {p: generator_names(hues, p) for p in PALETTES}
    for p in PALETTES:
        out[f"g_valid_{p}"] = val[p]
    cats, errs = [], []
    for k, (pred, raw, h) in enumerate(zip(out["pred_color"], r["ref_raw"], hues)):
        cats.append(generator_category(pred, raw, h, noise, valid=[val[p][k] for p in PALETTES]))
        e = hue_error(pred, h)
        errs.append(e * 360 if not math.isnan(e) else float("nan"))
    out["g_ref_raw"] = r["ref_raw"].to_numpy()
    out["g_category"] = cats
    out["g_valid"] = [c in ("exacto", "otra paleta") for c in cats]
    out["g_hue_err_deg"] = errs
    return out


def generator_summary(runs: dict):
    """Una fila por run (con columnas de `add_generator_columns`): fracción de cada GEN_CATEGORIES,
    "color válido" (exacto + otra paleta), "válido o vecino" y mediana / p90 del error de matiz (°) de las
    respuestas con categoría "error"."""
    import pandas as pd

    rows = []
    for label, df in runs.items():
        cat = pd.Series(df["g_category"])
        frac = {c: float((cat == c).mean()) for c in GEN_CATEGORIES}
        err = pd.Series(df["g_hue_err_deg"])[cat.to_numpy() == "error"].dropna()
        rows.append({"run": label, "n": len(df), **frac,
                     "color válido (exacto + otra paleta)": frac["exacto"] + frac["otra paleta"],
                     "válido o vecino": frac["exacto"] + frac["otra paleta"] + frac["vecino"],
                     "error: matiz mediana (°)": float(err.median()) if len(err) else float("nan"),
                     "error: matiz p90 (°)": float(err.quantile(0.9)) if len(err) else float("nan")})
    return pd.DataFrame(rows).set_index("run")


def confusion_pairs(df, ref_raw=None, pred=None, top: int = 15):
    """Pares (nombre de referencia crudo, nombre predicho) de un run con columnas `g_*` y `c_*`:
    veces, categoría del generador más común y mediana del error de matiz (°). Filtros opcionales:
    `ref_raw` y `pred` (nombre o lista de nombres; `pred` se compara sin prefijo)."""
    import pandas as pd

    d = pd.DataFrame({"referencia": df["g_ref_raw"],
                      "predicho": df["pred_color"], "categoría": df["g_category"],
                      "error matiz (°)": df["g_hue_err_deg"]}, index=df.index)
    d = d[d["predicho"].notna()]
    if ref_raw is not None:
        keep_ref = {str(x).strip().lower() for x in ([ref_raw] if isinstance(ref_raw, str) else ref_raw)}
        d = d[d["referencia"].str.strip().str.lower().isin(keep_ref)]
    if pred is not None:
        keep_pred = {normalize_color_name(x) for x in ([pred] if isinstance(pred, str) else pred)}
        d = d[d["predicho"].map(normalize_color_name).isin(keep_pred)]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(["referencia", "predicho"])
    t = pd.DataFrame({"n": g.size(), "categoría": g["categoría"].agg(lambda s: s.mode().iat[0]),
                      "error matiz mediana (°)": g["error matiz (°)"].median()})
    return t.sort_values("n", ascending=False).head(top)


# ── Todos los colores (notebook 03 §6e) ─────────────────────────────────────────────────────────
def name_distance(ref_raw: str, pred) -> tuple[float, float]:
    """Distancia entre el nombre de referencia crudo y un nombre predicho: (Δ matiz en grados, ΔE2000).

    El nombre predicho viene sin prefijo y puede existir en varias paletas: se toma el homónimo con menor
    ΔE2000 frente al RGB de la referencia (lectura más favorable, como en `hue_error`). (nan, nan) si
    alguno de los dos no es de las paletas."""
    rgb_ref = reference_rgb(ref_raw)
    cands = candidates(str(pred)) if not _isna(pred) else ()
    if rgb_ref is None or not cands:
        return float("nan"), float("nan")
    lab_ref = srgb_to_lab(np.asarray(rgb_ref))
    best = min(cands, key=lambda c: float(delta_e2000(lab_ref, srgb_to_lab(np.asarray(c[1])))))
    rgb = np.asarray(best[1])
    return (float(circ_dist(hsv(rgb_ref)[0], hsv(rgb)[0])) * 360,
            float(delta_e2000(lab_ref, srgb_to_lab(rgb))))


def all_confusions(df, top: int = 25, exclude=("exacto",)):
    """Pares (referencia cruda, predicho) más frecuentes de un run en TODO val, sin filtrar por nombre.

    Columnas: n, fracción de las respuestas no excluidas, categoría del generador más común, mediana del
    error de matiz frente al latente (°), y la distancia entre los dos NOMBRES (Δ matiz y ΔE2000, de
    `name_distance`) junto al ancho del tramo de la referencia en su paleta (nan si el generador nunca
    produce ese nombre; no ocurre con referencias reales de M3DI). Por defecto se excluyen los
    aciertos exactos, para ver en qué se equivoca (o en qué "se equivoca" según el protocolo)."""
    import pandas as pd

    d = df[~pd.Series(df["g_category"]).isin(exclude).to_numpy()]
    t = confusion_pairs(d, top=len(d) + 1)
    if t.empty:
        return t
    t.insert(1, "frac.", t["n"] / max(int(d["pred_color"].notna().sum()), 1))
    t = t.head(top).copy()
    dist = [name_distance(r, p) for r, p in t.index]
    t["Δ matiz nombres (°)"] = [a for a, _ in dist]
    t["ΔE2000 nombres"] = [b for _, b in dist]
    widths = {}
    for r, _ in t.index:
        if r not in widths:
            iv = interval_of(r)
            widths[r] = float(iv["ancho (°)"].sum()) if len(iv) else float("nan")
    t["ancho tramo ref. (°)"] = [widths[r] for r, _ in t.index]
    return t


def category_by(df, by: str = "hue", n_bins: int = 12):
    """Fracción de cada GEN_CATEGORIES según el matiz verdadero (`by="hue"`, `n_bins` intervalos; requiere
    la columna `true_hue`) o según la paleta del nombre de referencia (`by="palette"`). Incluye n y
    "color válido"."""
    import pandas as pd

    if by == "hue":
        edges = np.linspace(0, 360, n_bins + 1)
        key = pd.cut(pd.Series(np.asarray(df["true_hue"], dtype=float) * 360 % 360), edges,
                     right=False, labels=[f"{a:.0f}–{b:.0f}" for a, b in zip(edges[:-1], edges[1:])])
        name = "matiz (°)"
    elif by == "palette":
        key = pd.Series([reference_palette(r) for r in df["g_ref_raw"]])
        name = "paleta de la referencia"
    else:
        raise ValueError("by debe ser 'hue' o 'palette'")
    cat = pd.Series(np.asarray(df["g_category"]))
    t = pd.crosstab(key, cat, normalize="index").reindex(columns=list(GEN_CATEGORIES), fill_value=0.0)
    t["color válido"] = t["exacto"] + t["otra paleta"]
    t["n"] = key.value_counts().reindex(t.index).to_numpy()
    t.index.name = name
    return t


def plot_category_by(ax, table, title: str = ""):
    """Barras apiladas de GEN_CATEGORIES por fila de `category_by`."""
    left = np.zeros(len(table))
    y = np.arange(len(table))
    for c in GEN_CATEGORIES:
        v = table[c].to_numpy(dtype=float)
        ax.barh(y, v, left=left, color=GEN_COLORS[c], label=c, height=0.8)
        left += v
    ax.set_yticks(y, [str(i) for i in table.index], fontsize=7)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), title=title)


def palette_catalog(noise_deg: float | None = None):
    """Catálogo de los nombres de las tres paletas con el tramo de matiz que el generador les asigna.

    Por paleta: nombres que el generador usa, ancho mediano / mínimo del tramo (°) y, si se da
    `noise_deg`, cuántos nombres tienen un tramo más angosto que ese ruido (no se distinguen desde la
    imagen). Devuelve (resumen por paleta, tabla por nombre)."""
    import pandas as pd

    rows, per_name = [], []
    for p in PALETTES:
        t = name_intervals(p).groupby("nombre", as_index=False)["ancho (°)"].sum()
        t.insert(0, "paleta", p)
        per_name.append(t)
        r = {"paleta": p, "nombres usados": len(t), "ancho mediano (°)": float(t["ancho (°)"].median()),
             "ancho mínimo (°)": float(t["ancho (°)"].min()), "ancho máximo (°)": float(t["ancho (°)"].max())}
        if noise_deg is not None:
            r[f"tramo < ruido ({noise_deg:.0f}°)"] = int((t["ancho (°)"] < noise_deg).sum())
            r["fracción < ruido"] = float((t["ancho (°)"] < noise_deg).mean())
        rows.append(r)
    names = pd.concat(per_name, ignore_index=True).sort_values(["paleta", "ancho (°)"])
    return pd.DataFrame(rows).set_index("paleta"), names.set_index(["paleta", "nombre"])
