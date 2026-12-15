"""Análisis de test sobre predicciones ya generadas (vlmfid.eval.final_analysis) y pruebas pareadas
(vlmfid.eval.paired). Los valores esperados se calcularon a mano en los comentarios; no se corre ningún modelo:
los runs son carpetas sintéticas con el mismo formato que escribe scripts/infer.py."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("omegaconf")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import pandas as pd  # noqa: E402

from vlmfid import reports  # noqa: E402
from vlmfid.eval import final_analysis as fa  # noqa: E402
from vlmfid.eval import score_texts  # noqa: E402
from vlmfid.eval.paired import mcnemar, paired_bootstrap  # noqa: E402


# ── Pruebas pareadas ────────────────────────────────────────────────────────────────────────────
def test_mcnemar_a_mano():
    # b = 2 (solo a), c = 1 (solo b): chi2 = (|2 − 1| − 1)² / 3 = 0 -> p = 1
    assert mcnemar([1, 1, 1, 0, 0], [0, 0, 1, 1, 0]) == (2, 1, 0.0, 1.0)
    # b = 10, c = 0: chi2 = 9² / 10 = 8.1; P(χ²₁ ≥ 8.1) = 0.004427 (tabla de χ² con 1 g.l.)
    b, c, chi2, p = mcnemar([1] * 10 + [0] * 5, [0] * 10 + [0] * 5)
    assert (b, c) == (10, 0) and chi2 == pytest.approx(8.1) and p == pytest.approx(0.004427, abs=1e-5)
    # sin discordancias
    assert mcnemar([1, 0], [1, 0]) == (0, 0, 0.0, 1.0)
    with pytest.raises(ValueError):
        mcnemar([1, 0], [1])


def test_bootstrap_pareado():
    # diferencia constante 0.25: media e IC idénticos
    d, lo, hi = paired_bootstrap([0.5, 0.75, 1.0], [0.25, 0.5, 0.75])
    assert d == lo == hi == pytest.approx(0.25)
    # media 0.5 de {0, 1}: IC dentro de [0, 1] y que contiene la media; determinista con la misma semilla
    a = [1, 0] * 50
    r1, r2 = paired_bootstrap(a, np.zeros(100)), paired_bootstrap(a, np.zeros(100))
    assert r1 == r2 and r1[0] == 0.5 and 0 <= r1[1] < 0.5 < r1[2] <= 1


# ── Runs sintéticos ─────────────────────────────────────────────────────────────────────────────
SHAPES = ["teapot", "hare", "dragon", "cow"]
XS, YS = ["left", "center", "right"], ["top", "mid", "bottom"]
# tab:blue = #1f77b4 (matiz ≈ 0.567), tab:red = #d62728 (matiz ≈ 0.997)
COLORS = [("tab:blue", 0.567), ("tab:red", 0.997)]
N = 12


def _records(n=N, prefix="test"):
    out = []
    for i in range(n):
        name, hue = COLORS[i % 2]
        out.append({"id": f"base/{prefix}/{i:06d}", "latents_image": {"object_shape": i % 4, "object_xpos": i % 3,
                    "object_ypos": (i // 3) % 3, "object_color": hue},
                    "latents_text": {"object_color_name": name}})
    return out


def _caption(shape, x, y, color):
    col = f'"{color}" ' if color else ""
    return f"A {col}{shape} is at the {y}-{x} of the image."


def _write_run(runs, label, model, preds, recs, split="test", quant="nf4", prompt="p1_attributes", bad_metrics=False):
    d = runs / f"final_{label}"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(
        f"exp_id: final_{label}\nallow_test: true\nstage: x\ndata: {{split: {split}}}\n"
        f"model: {{name: {model}, quant: {quant}, family: hf}}\nprompt: {{id: {prompt}, response_format: text}}\n",
        encoding="utf-8")
    (d / "status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    with (d / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r, p in zip(recs, preds):
            f.write(json.dumps({"id": r["id"], "prediction": p, "reference": p, **r}) + "\n")
    m = score_texts(preds, recs)
    if bad_metrics:
        m["shape"] += 0.1
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    return d


def _truth(r):
    return (SHAPES[r["latents_image"]["object_shape"]], XS[r["latents_image"]["object_xpos"]],
            YS[r["latents_image"]["object_ypos"]], r["latents_text"]["object_color_name"].split(":")[1])


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(reports, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(fa, "N_TEST", N)
    runs, recs = tmp_path / "runs", _records()
    perfect = [_caption(s, x, y, f"tab:{c}") for s, x, y, c in map(_truth, recs)]
    # InternVL3 ajustado: las 3 primeras con forma "horse" (error); el resto perfecto
    intern = [_caption("horse", *_truth(r)[1:3], f"tab:{_truth(r)[3]}") if i < 3 else perfect[i]
              for i, r in enumerate(recs)]
    # LLaVA zero-shot: siempre "hare" y sin color
    llava_zs = [_caption("hare", x, y, None) for _, x, y, _ in map(_truth, recs)]
    _write_run(runs, "llava_ov_ft_nf4", "llava_ov_05b", perfect, recs)
    _write_run(runs, "llava_ov_zs_nf4", "llava_ov_05b", llava_zs, recs, prompt="p3_json")
    _write_run(runs, "internvl3_ft_nf4", "internvl3_1b", intern, recs)
    entries = [{"label": "llava_ov_ft_nf4", "adapter_path": "x"}, {"label": "llava_ov_zs_nf4"},
               {"label": "internvl3_ft_nf4", "adapter_path": "x"}]
    return tmp_path, runs, entries, _records(40, prefix="train")


def test_rechaza_runs_que_no_son_de_test(tmp_path):
    recs = _records()
    d = _write_run(tmp_path, "v", "llava_ov_05b", [""] * N, recs, split="val")
    with pytest.raises(ValueError, match="no es un run de test"):
        fa.load_final_run(d)


def test_rechaza_si_no_coincide_con_metrics_json(tmp_path):
    recs = _records()
    d = _write_run(tmp_path, "m", "llava_ov_05b", [""] * N, recs, bad_metrics=True)
    with pytest.raises(ValueError, match="distinta de metrics.json"):
        fa.load_final_run(d)


def test_analisis_completo(setup):
    tmp, runs, entries, train = setup
    written = fa.analyze(entries, runs, train)
    names = {p.name for p in written}
    for a in fa.CONF_ATTRS:
        assert f"confusion_{a}.png" in names
    assert {"confusion_por_clase.csv", "confusion_resumen.csv", "confusion_color_basico.png", "resumen_test.csv",
            "entre_modelos.csv", "zeroshot_vs_ajustado.csv", "comparacion_modelos.png"} <= names

    tab = tmp / "reports" / "tables" / "final"
    # Por clase: LLaVA zero-shot responde siempre "hare" -> exactitud 1 solo en hare (3 de 12), 0 en las demás
    pc = pd.read_csv(tab / "confusion_por_clase.csv")
    z = pc[(pc["modelo"] == "LLaVA-OV-0.5B") & (pc["condición"] == "zero-shot") & (pc["atributo"] == "forma")]
    acc = dict(zip(z["clase"], z["exactitud"]))
    assert acc["hare"] == 1.0 and acc["teapot"] == acc["dragon"] == acc["cow"] == 0.0
    # verdad: i % 4 -> 3 por clase en las 12 imágenes
    assert set(z.loc[z["clase"] != "macro", "n"]) == {3}

    # Pares: LLaVA − InternVL3 ajustados. Forma: 1 − 9/12 = 0.25. McNemar b = 3, c = 0:
    # chi2 = (3 − 1)² / 3 = 4/3, p = erfc(√(2/3)) = 0.2482. attr_mean A − B = 0.25 / 4 = 0.0625
    em = pd.read_csv(tab / "entre_modelos.csv")
    row = em[(em["A"] == "LLaVA-OV-0.5B") & (em["B"] == "InternVL3-1B")].iloc[0]
    assert row["shape A−B"] == pytest.approx(0.25)
    assert row["p_shape"] == pytest.approx(math.erfc(math.sqrt(2 / 3))) == pytest.approx(0.2482, abs=1e-4)
    assert row["A−B"] == pytest.approx(0.0625) and row["umbral Bonferroni"] == pytest.approx(0.05)
    assert row["x A−B"] == 0 and row["p_x"] == 1.0

    # Zero-shot frente a ajustado (LLaVA): color 0 -> 1, McNemar b = 12, c = 0
    zv = pd.read_csv(tab / "zeroshot_vs_ajustado.csv")
    c = zv[(zv["modelo"] == "LLaVA-OV-0.5B") & (zv["métrica"] == "color")].iloc[0]
    assert (c["zero-shot"], c["ajustado"], c["b (solo ajust.)"], c["c (solo zs)"]) == (0.0, 1.0, 12, 0)
    assert c["prompt zero-shot"] == "p3_json"

    # Resumen: LLaVA ajustado perfecto, con IC degenerado en 1
    rs = pd.read_csv(tab / "resumen_test.csv")
    r = rs[(rs["modelo"] == "LLaVA-OV-0.5B") & (rs["condición"] == "ajustado")].iloc[0]
    assert r["attr_mean"] == 1.0 and r["IC95 attr_mean"] == "[1.0000, 1.0000]"
    assert "clase mayoritaria" in set(rs["modelo"]) and "techo del color" in set(rs["modelo"])
