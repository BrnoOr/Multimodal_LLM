"""Matrices de confusión y métricas por clase (vlmfid.eval.confusion), sobre ejemplos contados a mano."""

import math

import pytest

pytest.importorskip("pandas")

from vlmfid.eval.confusion import OMITTED, confusion_table, per_class_report, position_labels  # noqa: E402

TRUE = ["left", "left", "left", "center", "center", "right"]
PRED = ["left", "center", None, "center", "center", "orange"]   # "orange": valor fuera de las clases


def test_conteos_y_columnas():
    ct = confusion_table(TRUE, PRED, labels=["left", "center", "right"])
    assert list(ct.index) == ["left", "center", "right"]
    assert list(ct.columns) == ["left", "center", "right", "orange", OMITTED]
    assert ct.loc["left"].tolist() == [1, 1, 0, 0, 1]
    assert ct.loc["center"].tolist() == [0, 2, 0, 0, 0]
    assert ct.loc["right"].tolist() == [0, 0, 0, 1, 0]
    assert ct.to_numpy().sum() == len(TRUE)


def test_normalizada_por_fila():
    ct = confusion_table(TRUE, PRED, labels=["left", "center", "right"], normalize=True)
    assert ct.sum(axis=1).tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert ct.at["left", OMITTED] == pytest.approx(1 / 3)


def test_nan_cuenta_como_omitido_y_verdad_fuera_de_labels_se_ignora():
    ct = confusion_table(["a", "b", "z"], [float("nan"), "b", "a"], labels=["a", "b"])
    assert ct.at["a", OMITTED] == 1 and ct.at["b", "b"] == 1
    assert ct.to_numpy().sum() == 2


def test_reporte_por_clase():
    r = per_class_report(TRUE, PRED, labels=["left", "center", "right"])
    assert r.at["left", "n"] == 3
    assert r.at["left", "exactitud"] == pytest.approx(1 / 3)
    assert r.at["left", "precisión"] == pytest.approx(1.0)
    assert r.at["left", "omitida"] == pytest.approx(1 / 3)
    assert r.at["left", "confundida con"] == "center"
    assert r.at["center", "precisión"] == pytest.approx(2 / 3)           # 2 de 3 "center" predichos
    assert r.at["center", "F1"] == pytest.approx(2 * (2 / 3) * 1.0 / (2 / 3 + 1.0))
    assert r.at["right", "exactitud"] == 0.0
    assert math.isnan(r.at["right", "precisión"])                          # "right" nunca se predice
    assert r.at["macro", "n"] == 6
    assert r.at["macro", "exactitud"] == pytest.approx((1 / 3 + 1.0 + 0.0) / 3)


def test_largos_distintos():
    with pytest.raises(ValueError):
        confusion_table(["a"], ["a", "b"])


def test_posicion_combinada():
    assert position_labels(["left", None, "right"], ["bottom", "top", float("nan")]) == ["bottom-left", None, None]
