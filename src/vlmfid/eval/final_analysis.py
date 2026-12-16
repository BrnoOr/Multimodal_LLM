"""Análisis de las predicciones de TEST ya generadas por `scripts/final_test.py` (modo `--analyze`).

No carga modelos ni corre inferencia: lee `runs/final_<label>/predictions.jsonl` (una sola corrida de test,
24-11-2026) y produce, con la misma implementación que el notebook 03 sobre val:

  * matrices de confusión por atributo (forma, x, y, posición 3 × 3), zero-shot frente a ajustado, NF4;
  * matriz de confusión de color por término básico (ajustados NF4 y lector del techo) y su acuerdo;
  * métricas por clase y resumen (F1 macro, clase más difícil, confusión principal);
  * comparación de modelos: exactitud con IC 95 %, pares de modelos (bootstrap pareado + McNemar con
    Bonferroni), zero-shot frente a ajustado y control bf16.

Salida: reports/figures/final/ y reports/tables/final/ (con procedencia). Nada de esto elige ni cambia una
decisión: todas se tomaron en val antes de leer test (docs/resultados_test.md).

Diferencia con el notebook 03 §6b: la condición zero-shot de test es la del plan congelado, es decir, el
mejor prompt de cada modelo en val (LLaVA-OV `p3_json`, VL-JEPA `p4m_multiexample`, el resto `p1_attributes`),
no `p1_attributes` en los cuatro. Se indica en el título de cada panel.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from . import ATTRIBUTES, METRICS, TEXT_METRICS, color_ceiling, extract, majority_baseline, score, truth_from_record
from .attributes import SHAPE_NAMES, XPOS_NAMES, YPOS_NAMES, json_mode_for
from .confusion import confusion_table, per_class_report, plot_confusion, position_labels
from .paired import mcnemar, paired_bootstrap

STAGE = "final"
N_TEST = 10_000
MODELS = {"llava_ov_05b": "LLaVA-OV-0.5B", "internvl3_1b": "InternVL3-1B",
          "qwen35_08b_base": "Qwen3.5-0.8B-Base", "vljepa_open_msrvtt": "VL-JEPA"}
ORDER = list(MODELS)
SHORT = {"llava_ov_05b": "LLaVA-OV", "internvl3_1b": "InternVL3", "qwen35_08b_base": "Qwen3.5",
         "vljepa_open_msrvtt": "VL-JEPA"}
ATTR_ES = {"shape": "forma", "x": "x", "y": "y", "color": "color", "pos": "posición (x e y)", "attr_mean": "attr_mean"}
LABELS = {"shape": list(SHAPE_NAMES.values()), "x": list(XPOS_NAMES.values()), "y": list(YPOS_NAMES.values()),
          "pos": [f"{y}-{x}" for y in YPOS_NAMES.values() for x in XPOS_NAMES.values()]}
CONF_ATTRS = ("shape", "x", "y", "pos")
COND = {False: "zero-shot", True: "ajustado"}


# ── Carga ───────────────────────────────────────────────────────────────────────────────────────
def _read_predictions(path: Path) -> list[dict]:
    """Igual que scripts/score.py: ignora líneas truncadas y duplicados de una reanudación."""
    rows, seen = [], set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["id"] not in seen:
                seen.add(r["id"])
                rows.append(r)
    return rows


def load_final_run(run_dir: Path, tol: float = 1e-9):
    """Una fila por imagen de test: verdad, atributos extraídos y aciertos. Devuelve (df, registros).

    Comprueba que el run sea de test con `allow_test`, que esté completo y que la exactitud recalculada
    coincida con su `metrics.json` (la que escribió scripts/score.py dentro de final_test.py).
    """
    import pandas as pd
    from omegaconf import OmegaConf

    run_dir = Path(run_dir)
    cfg = OmegaConf.load(run_dir / "config.yaml")
    if str(cfg.data.split) != "test" or not bool(cfg.get("allow_test", False)):
        raise ValueError(f"{run_dir.name}: no es un run de test de scripts/final_test.py")
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    if status.get("status") != "completed":
        raise ValueError(f"{run_dir.name}: run incompleto ({status.get('status')})")
    jm = json_mode_for(cfg)
    recs = _read_predictions(run_dir / "predictions.jsonl")
    rows = []
    for r in recs:
        t, e = truth_from_record(r), extract(r["prediction"], jm)
        s = score(e, t)
        rows.append({"id": r["id"], **{f"true_{a}": t[a] for a in ATTRIBUTES}, **{f"pred_{a}": e[a] for a in ATTRIBUTES},
                     **{f"ok_{m}": float(s[m]) for m in METRICS}})
    df = pd.DataFrame(rows).set_index("id")
    df["true_pos"] = position_labels(df["true_x"], df["true_y"])
    df["pred_pos"] = position_labels(df["pred_x"], df["pred_y"])
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    bad = {m: (df[f"ok_{m}"].mean(), met[m]) for m in METRICS if abs(df[f"ok_{m}"].mean() - met[m]) > tol}
    if bad:
        raise ValueError(f"{run_dir.name}: exactitud recalculada distinta de metrics.json: {bad}")
    df.attrs = {"model": str(cfg.model.name), "quant": str(cfg.model.quant), "prompt": str(cfg.prompt.id),
                "metrics": met}
    return df, recs


def load_all(entries: list[dict], runs: Path) -> dict:
    """{(model, condición, quant): df} para todas las entradas del plan. Exige las 14, completas, n = 10 000
    y los mismos ids en todas."""
    out, records, ids = {}, None, None
    for e in entries:
        df, recs = load_final_run(runs / f"final_{e['label']}")
        if len(df) != N_TEST:
            raise ValueError(f"final_{e['label']}: n = {len(df)} (se esperaba {N_TEST})")
        if ids is None:
            ids, records = set(df.index), recs
        elif set(df.index) != ids:
            raise ValueError(f"final_{e['label']}: ids distintos al resto; las comparaciones no serían pareadas")
        key = (df.attrs["model"], COND[bool(e.get("adapter_path"))], df.attrs["quant"])
        out[key] = df
        print(f"[analyze] {e['label']:>18}: n={len(df)} attr_mean={df['ok_attr_mean'].mean():.4f} "
              f"(= metrics.json) prompt={df.attrs['prompt']}", flush=True)
    return {"runs": out, "records": records}


# ── Matrices de confusión ───────────────────────────────────────────────────────────────────────
def _panel_title(a, m, cond, df):
    """Título corto del panel; el prompt de cada condición va en el pie de figura, no en el título."""
    return f"{SHORT[m]} — {'fine-tuning' if cond == 'ajustado' else 'zero-shot'}"


def confusion_outputs(R: dict, save) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    keys = [m for m in ORDER if (m, "ajustado", "nf4") in R]
    for a in CONF_ATTRS:
        w, h = (5.6, 5.0) if a == "pos" else (4.4, 3.8)
        fig, axes = plt.subplots(2, len(keys), figsize=(w * len(keys), 2 * h), squeeze=False)
        for j, m in enumerate(keys):
            for i, cond in enumerate(("zero-shot", "ajustado")):
                df, ax = R.get((m, cond, "nf4")), axes[i, j]
                if df is None:
                    ax.axis("off")
                    continue
                plot_confusion(ax, confusion_table(df[f"true_{a}"], df[f"pred_{a}"], LABELS[a]),
                               _panel_title(a, m, cond, df), fontsize=7)
        fig.suptitle(f"Matriz de confusión: {ATTR_ES[a]}", fontsize=12)
        plt.tight_layout()
        save("fig", fig, f"confusion_{a}")
        plt.close(fig)

    parts, resumen = [], []
    for (m, cond, q), df in R.items():
        if q != "nf4":
            continue
        for a in CONF_ATTRS:
            rep = per_class_report(df[f"true_{a}"], df[f"pred_{a}"], LABELS[a])
            parts.append(rep.assign(modelo=MODELS[m], condición=cond, prompt=df.attrs["prompt"],
                                    atributo=ATTR_ES[a]).reset_index())
            cls = rep.drop(index="macro")
            worst = cls["exactitud"].idxmin()
            off = confusion_table(df[f"true_{a}"], df[f"pred_{a}"], LABELS[a])
            for c in off.index:
                off.loc[c, c] = 0
            tr, pr = np.unravel_index(np.argmax(off.to_numpy()), off.shape)
            resumen.append({"modelo": MODELS[m], "atributo": ATTR_ES[a], "condición": cond,
                            "exactitud": df[f"ok_{a}"].mean(), "F1 macro": rep.at["macro", "F1"],
                            "omitida": rep.at["macro", "omitida"],
                            "clase más difícil": f"{worst} ({cls.at[worst, 'exactitud']:.3f})",
                            "confusión principal": (f"{off.index[tr]} → {off.columns[pr]} "
                                                    f"({off.iat[tr, pr] / len(df):.4f} del total)"
                                                    if off.iat[tr, pr] > 0 else "— (sin errores)")})
    save("tab", pd.concat(parts).set_index(["modelo", "condición", "atributo", "clase"]), "confusion_por_clase")
    save("tab", pd.DataFrame(resumen).set_index(["modelo", "atributo", "condición"]).unstack("condición"),
         "confusion_resumen")


def color_outputs(R: dict, records: list[dict], train_records: list[dict], save) -> None:
    """Color por término básico (12 prototipos CIELAB): agregación para leer la confusión, no métrica (D1)."""
    import matplotlib.pyplot as plt
    import pandas as pd

    from .color import BASIC_TERMS, CEILING_LABEL, add_color_columns, ceiling_run, color_reference

    ref, tol = color_reference(train_records, records, q=0.95)
    C = {}
    for m in ORDER:
        for cond in ("zero-shot", "ajustado"):
            if (m, cond, "nf4") in R:
                C[f"{SHORT[m]} · {cond}"] = add_color_columns(R[(m, cond, "nf4")], ref, tol)
    C[CEILING_LABEL] = ceiling_run(ref, tol)
    terms = [t for t in BASIC_TERMS if (C[CEILING_LABEL]["c_true_basic"] == t).any()]
    keys = [k for k in C if k.endswith("ajustado")] + [CEILING_LABEL]
    fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 4.8), squeeze=False)
    for ax, k in zip(axes[0], keys):
        plot_confusion(ax, confusion_table(C[k]["c_true_basic"], C[k]["c_pred_basic"], terms),
                       k.replace("ajustado", "fine-tuning"), fontsize=7)
    fig.suptitle("Color por término básico", fontsize=12)
    plt.tight_layout()
    save("fig", fig, "confusion_color_basico")
    plt.close(fig)
    basic = pd.DataFrame({k: {"término básico correcto": float(np.mean([p == t for p, t in
                                                                        zip(df["c_pred_basic"], df["c_true_basic"])])),
                              "nombre exacto": float(np.mean(df["ok_color"]))} for k, df in C.items()}).T
    save("tab", basic, "color_termino_basico")


# ── Comparación de modelos ──────────────────────────────────────────────────────────────────────
def comparison_outputs(R: dict, records: list[dict], train_records: list[dict], save) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    zeros = np.zeros(N_TEST)
    rows = []
    for m in ORDER:
        for q in ("nf4", "bf16"):
            for cond in ("zero-shot", "ajustado"):
                df = R.get((m, cond, q))
                if df is None:
                    continue
                row = {"modelo": MODELS[m], "precisión": q, "condición": cond, "prompt": df.attrs["prompt"]}
                for x in METRICS:
                    mean, lo, hi = paired_bootstrap(df[f"ok_{x}"], zeros)
                    row |= {ATTR_ES[x]: mean, f"IC95 {ATTR_ES[x]}": f"[{lo:.4f}, {hi:.4f}]"}
                row |= {k: df.attrs["metrics"].get(k) for k in TEXT_METRICS}
                rows.append(row)
    maj, ceil = majority_baseline(train_records, records), color_ceiling(train_records, records)
    rows.append({"modelo": "clase mayoritaria", "precisión": "—", "condición": "—", "prompt": "—",
                 **{ATTR_ES[a]: maj[a] for a in ATTRIBUTES}, "attr_mean": maj["attr_mean"]})
    rows.append({"modelo": "techo del color", "precisión": "—", "condición": "—", "prompt": "—",
                 "color": ceil["color_ceiling"]})
    res = pd.DataFrame(rows).set_index(["modelo", "precisión", "condición"])
    save("tab", res, "resumen_test")

    # Pares de modelos, misma condición y precisión. Bonferroni sobre los pares de cada grupo.
    pair_rows = []
    for cond, q in (("ajustado", "nf4"), ("zero-shot", "nf4"), ("ajustado", "bf16")):
        mods = [m for m in ORDER if (m, cond, q) in R]
        pairs = list(combinations(mods, 2))
        alpha = 0.05 / max(len(pairs), 1)
        for ma, mb in pairs:
            a, b = R[(ma, cond, q)], R[(mb, cond, q)].reindex(R[(ma, cond, q)].index)
            d, lo, hi = paired_bootstrap(a["ok_attr_mean"], b["ok_attr_mean"])
            row = {"condición": cond, "precisión": q, "A": MODELS[ma], "B": MODELS[mb], "n": len(a),
                   "attr_mean A": a["ok_attr_mean"].mean(), "attr_mean B": b["ok_attr_mean"].mean(),
                   "A−B": d, "IC95": f"[{lo:+.4f}, {hi:+.4f}]", "IC excluye 0": bool(lo > 0 or hi < 0),
                   "umbral Bonferroni": alpha}
            for x in ATTRIBUTES:
                bb, cc, _, pv = mcnemar(a[f"ok_{x}"], b[f"ok_{x}"])
                row |= {f"{x} A−B": a[f"ok_{x}"].mean() - b[f"ok_{x}"].mean(), f"p_{x}": pv, f"sig_{x}": pv < alpha}
            pair_rows.append(row)
    if pair_rows:
        save("tab", pd.DataFrame(pair_rows).set_index(["condición", "precisión", "A", "B"]), "entre_modelos")

    # Zero-shot frente a ajustado (mismo modelo y precisión)
    zrows = []
    for m in ORDER:
        for q in ("nf4", "bf16"):
            f, z = R.get((m, "ajustado", q)), R.get((m, "zero-shot", q))
            if f is None or z is None:
                continue
            z = z.reindex(f.index)
            for met in METRICS:
                a, b = f[f"ok_{met}"], z[f"ok_{met}"]
                d, lo, hi = paired_bootstrap(a, b)
                bb, cc, _, pv = mcnemar(a, b) if met != "attr_mean" else (None, None, None, None)
                zrows.append({"modelo": MODELS[m], "precisión": q, "métrica": ATTR_ES[met],
                              "prompt zero-shot": R[(m, "zero-shot", q)].attrs["prompt"],
                              "zero-shot": b.mean(), "ajustado": a.mean(), "Δ": d, "IC95": f"[{lo:+.4f}, {hi:+.4f}]",
                              "b (solo ajust.)": bb, "c (solo zs)": cc, "p McNemar": pv})
    if zrows:
        save("tab", pd.DataFrame(zrows).set_index(["modelo", "precisión", "métrica"]), "zeroshot_vs_ajustado")

    # Control bf16 (NF4 − bf16, mismo modelo y condición)
    brows = []
    for m in ORDER:
        for cond in ("zero-shot", "ajustado"):
            a, b = R.get((m, cond, "nf4")), R.get((m, cond, "bf16"))
            if a is None or b is None:
                continue
            b = b.reindex(a.index)
            d, lo, hi = paired_bootstrap(a["ok_attr_mean"], b["ok_attr_mean"])
            row = {"modelo": MODELS[m], "condición": cond, "nf4": a["ok_attr_mean"].mean(),
                   "bf16": b["ok_attr_mean"].mean(), "nf4−bf16": d, "IC95": f"[{lo:+.4f}, {hi:+.4f}]"}
            for x in ATTRIBUTES:
                row[f"p_{x}"] = mcnemar(a[f"ok_{x}"], b[f"ok_{x}"])[3]
            brows.append(row)
    if brows:
        save("tab", pd.DataFrame(brows).set_index(["modelo", "condición"]), "control_bf16")

    # Figura: exactitud por atributo en test, ajustado NF4 (barras con IC 95 %) y zero-shot (–)
    order = [*ATTRIBUTES, "attr_mean"]
    mods = [m for m in ORDER if (m, "ajustado", "nf4") in R]
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    x = np.arange(len(order))
    w = 0.8 / max(len(mods), 1)
    for i, m in enumerate(mods):
        df = R[(m, "ajustado", "nf4")]
        ci = [paired_bootstrap(df[f"ok_{k}"], zeros) for k in order]
        ax.bar(x + i * w, [c[0] for c in ci], w, yerr=[[c[0] - c[1] for c in ci], [c[2] - c[0] for c in ci]],
               capsize=2, label=f"{MODELS[m]} (fine-tuning, IC 95 %)")
        z = R.get((m, "zero-shot", "nf4"))
        if z is not None:
            ax.scatter(x + i * w, [z[f"ok_{k}"].mean() for k in order], marker="_", s=200, color="k", zorder=3,
                       label="zero-shot" if i == 0 else None)
    ax.scatter(x + 0.4 - w / 2, [maj[k] for k in order], marker="x", color="r", label="clase mayoritaria", zorder=3)
    ax.set_xticks(x + 0.4 - w / 2, [("exactitud media" if k == "attr_mean" else ATTR_ES[k]) for k in order])
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.42))
    ax.set_ylabel("exactitud")
    ax.set_title("Exactitud por atributo: Zero-shot vs Fine-tuning", fontsize=12)
    plt.tight_layout()
    save("fig", fig, "comparacion_modelos")
    plt.close(fig)


def analyze(entries: list[dict], runs: Path, train_records: list[dict]) -> list[Path]:
    """Corre todo el análisis y guarda en reports/{figures,tables}/final/. Devuelve las rutas escritas."""
    import matplotlib

    matplotlib.use("Agg")
    from ..reports import save_fig, save_table

    written = []

    def save(kind, obj, name):
        src = "scripts/final_test.py --analyze (predicciones de runs/final_*)"
        p = save_fig(obj, STAGE, name, source=src) if kind == "fig" else save_table(obj, STAGE, name, source=src)
        print(f"[analyze] {p}", flush=True)
        written.append(p)

    data = load_all(entries, runs)
    R, records = data["runs"], data["records"]
    confusion_outputs(R, save)
    color_outputs(R, records, train_records, save)
    comparison_outputs(R, records, train_records, save)
    return written
