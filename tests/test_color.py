"""Análisis del color (vlmfid.eval.color) y lector del techo (vlmfid.eval.attributes).

Los valores esperados salen de las tablas de matplotlib (CSS4, Tableau, XKCD), no del código probado:
CSS "red" = #ff0000 (matiz 0), "navy" = #000080 y "blue" = #0000ff (matiz 2/3), "lime" = #00ff00 (1/3),
"white" acromático; "lawngreen" existe solo en CSS4.
"""

import math

import pytest

pytest.importorskip("matplotlib")
import matplotlib.colors as mcolors  # noqa: E402

from vlmfid.eval.attributes import color_ceiling, color_ceiling_predict, color_ceiling_reader  # noqa: E402
from vlmfid.eval.color import (  # noqa: E402
    BASIC_TERMS,
    CATEGORIES,
    annotate_color,
    basic_term,
    candidates,
    circ_dist,
    color_category,
    hsv,
    hue_error,
    hue_tolerance,
    palettes_of,
    reference_palette,
    reference_rgb,
)


def rec(name, hue):
    return {"latents_image": {"object_shape": 0, "object_xpos": 0, "object_ypos": 0, "object_color": hue},
            "latents_text": {"object_color_name": name}}


def test_paleta_de_referencia():
    assert reference_palette("tab:blue") == "tab"
    assert reference_palette("xkcd:light blue") == "xkcd"
    assert reference_palette("lawngreen") == "css"


def test_rgb_de_referencia_usa_la_paleta_del_prefijo():
    assert reference_rgb("tab:red") == pytest.approx(mcolors.to_rgb("tab:red"))
    assert reference_rgb("xkcd:hot pink") == pytest.approx(mcolors.to_rgb("xkcd:hot pink"))
    assert reference_rgb("red") == pytest.approx((1.0, 0.0, 0.0))


def test_homonimos():
    assert set(palettes_of("blue")) == {"tab", "css", "xkcd"}
    assert palettes_of("lawngreen") == ("css",)
    assert palettes_of("tab:blue") == palettes_of("blue")         # el prefijo no cuenta
    assert candidates("no es un color") == ()


def test_distancia_circular():
    assert circ_dist(0.95, 0.05) == pytest.approx(0.1)
    assert circ_dist(0.2, 0.2) == pytest.approx(0.0)
    assert circ_dist(0.0, 0.5) == pytest.approx(0.5)


def test_error_de_matiz():
    assert hue_error("red", 0.0) == pytest.approx(0.0, abs=1e-3)
    assert hue_error("navy", 2 / 3) == pytest.approx(0.0, abs=1e-9)
    assert hue_error("lime", 1 / 3) == pytest.approx(0.0, abs=1e-9)       # CSS lime
    assert hue_error("lime", 0.0) > 0.2                                    # ningún homónimo es rojo
    assert hue_error("white", 0.3) == 0.5                          # acromático: error máximo
    assert math.isnan(hue_error(None, 0.3))
    assert math.isnan(hue_error("no es un color", 0.3))


def test_error_de_matiz_toma_el_homonimo_mas_favorable():
    tab_blue = float(hsv(mcolors.to_rgb("tab:blue"))[0])
    assert hue_error("blue", tab_blue) == pytest.approx(0.0, abs=1e-9)   # "blue" leído como tab:blue
    assert hue_error("blue", 2 / 3) == pytest.approx(0.0, abs=1e-9)      # "blue" leído como CSS


def test_termino_basico_de_los_prototipos():
    for t, rgb in BASIC_TERMS.items():
        assert basic_term(rgb) == t
    assert basic_term(None) is None


def test_categorias():
    assert color_category("blue", "tab:blue", 0.1, tol=0.05) == "correcto"      # nombre exacto, sin prefijo
    assert color_category("navy", "blue", 2 / 3, tol=0.05) == "matiz compatible"
    assert color_category("red", "lime", 1 / 3, tol=0.05) == "matiz incompatible"
    assert color_category("white", "red", 0.0, tol=0.05) == "matiz incompatible"
    assert color_category(None, "red", 0.0, tol=0.05) == "omitido"
    assert color_category(float("nan"), "red", 0.0, tol=0.05) == "omitido"


def test_annotate_color():
    out = annotate_color(["blue", "navy", None], ["tab:blue", "blue", "xkcd:red"], [0.57, 2 / 3, 0.0], tol=0.05)
    assert out["category"] == ["correcto", "matiz compatible", "omitido"]
    assert out["ref_palette"] == ["tab", "css", "xkcd"]
    assert out["pred_basic"][2] is None and math.isnan(out["hue_err"][2])
    assert out["true_basic"][1] == basic_term((0.0, 0.0, 1.0))
    assert set(out["category"]) <= set(CATEGORIES)
    with pytest.raises(ValueError):
        annotate_color(["blue"], [], [0.5], tol=0.05)


def test_tolerancia_de_matiz():
    recs = [rec("red", 0.02), rec("lime", 0.30)]                # distancias 0.02 y 1/3 − 0.30
    assert hue_tolerance(recs, q=1.0) == pytest.approx(1 / 3 - 0.30)
    assert hue_tolerance(recs, q=0.0) == pytest.approx(0.02)


def test_lector_del_techo_coincide_con_color_ceiling():
    train = [rec("tab:red", 0.001), rec("tab:red", 0.002), rec("red", 0.003),
             rec("lime", 0.334), rec("xkcd:green", 0.335)]
    val = [rec("tab:red", 0.0015), rec("red", 0.0025), rec("lime", 0.3345), rec("blue", 0.9)]
    reader = color_ceiling_reader(train, n_bins=360)
    # "tab:red" se normaliza a "red"; empate lime/green en el intervalo 120: gana el primero visto;
    # el matiz 0.9 no aparece en train: sin respuesta
    assert color_ceiling_predict(reader, val, n_bins=360) == ["red", "red", "lime", None]
    assert color_ceiling(train, val)["color_ceiling"] == pytest.approx(3 / 4)


# ── Tablas por run ──────────────────────────────────────────────────────────────────────────────
pd = pytest.importorskip("pandas")

from vlmfid.eval.color import (  # noqa: E402
    CEILING_LABEL,
    accuracy_by_palette,
    add_color_columns,
    ceiling_run,
    color_reference,
    color_summary,
)

TRAIN = [rec("red", 0.0), rec("red", 0.001), rec("lime", 1 / 3), rec("blue", 2 / 3)]
VAL = [dict(rec("tab:red", 0.0), id="v0"), dict(rec("xkcd:lime", 1 / 3), id="v1"),
       dict(rec("blue", 2 / 3), id="v2"), dict(rec("red", 0.0), id="v3")]


def test_color_reference_y_columnas():
    ref, tol = color_reference(TRAIN, VAL, q=1.0)
    assert list(ref.index) == ["v0", "v1", "v2", "v3"]
    assert ref.at["v2", "ref_hue_err"] == pytest.approx(0.0, abs=1e-9)
    assert ref["ceiling_pred"].tolist() == ["red", "lime", "blue", "red"]
    # exacto con prefijo distinto (tab:red), exacto (xkcd:lime: el prefijo no cuenta), omitido, matiz incompatible
    run = pd.DataFrame({"pred_color": ["red", "lime", None, "blue"], "ok_color": [1.0, 1.0, 0.0, 0.0]},
                       index=["v0", "v1", "v2", "v3"])
    out = add_color_columns(run, ref, tol=0.05)
    assert out["c_category"].tolist() == ["correcto", "correcto", "omitido", "matiz incompatible"]
    assert out["c_as_ceiling"].tolist() == [True, True, False, False]
    with pytest.raises(ValueError):
        add_color_columns(run.rename(index={"v0": "otro"}), ref, tol=0.05)


def test_resumen_y_paletas():
    ref, _ = color_reference(TRAIN, VAL, q=1.0)
    run = pd.DataFrame({"pred_color": ["red", "navy", None, "blue"], "ok_color": [1.0, 0.0, 0.0, 0.0]},
                       index=["v0", "v1", "v2", "v3"])
    runs = {"m": add_color_columns(run, ref, tol=0.05), CEILING_LABEL: ceiling_run(ref, tol=0.05)}
    s = color_summary(runs)
    assert s.at["m", "correcto"] == pytest.approx(0.25)
    assert s.at["m", "omitido"] == pytest.approx(0.25)
    assert s.at["m", "matiz incompatible"] == pytest.approx(0.5)          # navy para lime, blue para red
    assert s.at[CEILING_LABEL, "correcto"] == pytest.approx(1.0)
    p = accuracy_by_palette(runs)
    assert p.loc["m", ("exactitud", "tab")] == pytest.approx(1.0)          # v0 es tab:red
    assert p.loc["m", ("n", "css")] == 2                                   # v2 y v3
