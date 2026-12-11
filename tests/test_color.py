"""Análisis del color (vlmfid.eval.color) y lector del techo (vlmfid.eval.attributes).

Los valores esperados salen de las tablas de matplotlib (CSS4, Tableau, XKCD), no del código probado:
CSS "red" = #ff0000 (matiz 0), "navy" = #000080 y "blue" = #0000ff (matiz 2/3), "lime" = #00ff00 (1/3),
"white" acromático; "lawngreen" existe solo en CSS4.
"""

import math
import numpy as np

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


# ── Regla del generador ─────────────────────────────────────────────────────────────────────────
# Valores esperados desde las tablas de matplotlib: CSS4 "lime" = #00ff00 (matiz 1/3), "blue" = #0000ff
# (2/3); "aqua" y "cyan" comparten #00ffff y "fuchsia" y "magenta" #ff00ff (en CSS4, orden alfabético,
# el dict del generador se queda con el último: "cyan", "magenta"). Tableau: tab:red es el más cercano
# a (1, 0, 0) (distancia² ≈ 0.074 frente a 0.25 de tab:orange).
from vlmfid.eval.color import (  # noqa: E402
    GEN_CATEGORIES,
    add_generator_columns,
    confusion_pairs,
    delta_e2000,
    generator_category,
    generator_check,
    generator_names,
    generator_rgb,
    generator_summary,
    interval_of,
    name_intervals,
    name_report,
    render_hue,
    srgb_to_lab,
    valid_names,
)


def test_rgb_del_generador():
    assert generator_rgb(0.0) == pytest.approx([1.0, 0.0, 0.0])
    assert generator_rgb(1 / 3) == pytest.approx([0.0, 1.0, 0.0])
    assert generator_rgb(1.0) == pytest.approx([1.0, 0.0, 0.0])          # el matiz es circular


def test_nombres_del_generador_css_y_duplicados():
    assert list(generator_names([1 / 3, 2 / 3], "css")) == ["lime", "blue"]
    assert generator_names([0.5], "css")[0] == "cyan"                     # aqua/cyan: queda el último
    assert generator_names([5 / 6], "css")[0] == "magenta"                # fuchsia/magenta
    assert generator_names([0.0], "tab")[0] == "tab:red"


def test_nombres_del_generador_xkcd_tienen_prefijo():
    out = generator_names(np.linspace(0, 1, 50, endpoint=False), "xkcd")
    assert all(str(n).startswith("xkcd:") for n in out)


def test_valid_names_uno_por_paleta():
    v = valid_names(2 / 3)
    assert set(v) == {"tab", "css", "xkcd"} and v["css"] == "blue" and v["tab"].startswith("tab:")


def test_generator_check_reproduce_registros_sinteticos():
    recs = [dict(rec("lime", 1 / 3), id="a"), dict(rec("tab:red", 0.0), id="b"),
            dict(rec("red", 2 / 3), id="c")]                              # el tercero no sigue la regla
    summ, mism = generator_check(recs)
    assert summ.at["total", "reproduce"] == pytest.approx(2 / 3)
    assert summ.at["tab", "reproduce"] == pytest.approx(1.0)
    assert mism["id"].tolist() == ["c"] and mism["nombre regla"].iat[0] == "blue"


def test_tramos_cubren_el_circulo():
    for pal in ("tab", "css", "xkcd"):
        t = name_intervals(pal, n=720)
        assert t["ancho (°)"].sum() == pytest.approx(360.0)
    assert interval_of("lime", n=720)["desde (°)"].min() < 120 < interval_of("lime", n=720)["hasta (°)"].max()


def test_delta_e2000_valores_de_referencia():
    # Sharma, Wu y Dalal (2005), tabla de prueba, par 1 y par 7
    assert float(delta_e2000([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485])) == pytest.approx(2.0425, abs=1e-4)
    assert float(delta_e2000([50.0, 0.0, 0.0], [50.0, -1.0, 2.0])) == pytest.approx(2.3669, abs=1e-4)
    assert float(delta_e2000(srgb_to_lab([0.2, 0.4, 0.6]), srgb_to_lab([0.2, 0.4, 0.6]))) == pytest.approx(0.0)


def test_name_report():
    card, pairs = name_report(["tab:cyan", "xkcd:bright sky blue", "xkcd:neon blue"])
    assert card.at["tab:cyan", "hex"] == "#17becf"
    assert card.at["tab:cyan", "paleta"] == "tab"
    assert len(pairs) == 3 and (pairs["ΔE2000 (RGB del nombre)"] > 0).all()
    with pytest.raises(ValueError):
        name_report(["no es un color"])


def test_categoria_del_generador():
    v = valid_names(2 / 3)
    assert generator_category("blue", "blue", 2 / 3, noise=0.02) == "exacto"
    # a matiz 2/3 el válido de Tableau es tab:blue, que sin prefijo ES "blue" (exacto). Para "otra paleta" se usa
    # matiz 1/3: CSS escribe "lime" y Tableau un verde de otro nombre
    g = valid_names(1 / 3)
    assert g["css"] == "lime" and normalize(g["tab"]) != "lime"
    assert generator_category(v["tab"], "blue", 2 / 3, noise=0.02) == "exacto"
    assert generator_category(g["tab"], "lime", 1 / 3, noise=0.02) == "otra paleta"
    assert generator_category(None, "blue", 2 / 3, noise=0.02) == "omitido"
    assert generator_category("lime", "blue", 2 / 3, noise=0.02) == "error"
    # navy tiene matiz 2/3 exacto pero no es ninguno de los tres válidos: vecino con cualquier ruido > 0
    assert "navy" not in {normalize(x) for x in v.values()}
    assert generator_category("navy", "blue", 2 / 3, noise=0.02) == "vecino"


def normalize(x):
    from vlmfid.eval.attributes import normalize_color_name
    return normalize_color_name(x)


def test_columnas_resumen_y_pares():
    ref, tol = color_reference(TRAIN, VAL, q=1.0)
    tab_lime = valid_names(1 / 3)["tab"]
    run = pd.DataFrame({"pred_color": ["red", normalize(tab_lime), None, "navy"], "ok_color": [1.0, 0.0, 0.0, 0.0]},
                       index=["v0", "v1", "v2", "v3"])
    out = add_generator_columns(add_color_columns(run, ref, tol=tol), ref, noise=0.02)
    assert out["g_category"].tolist() == ["exacto", "otra paleta", "omitido", "error"]   # navy para rojo
    assert out["g_valid"].tolist() == [True, True, False, False]
    s = generator_summary({"m": out})
    assert set(GEN_CATEGORIES) <= set(s.columns)
    assert s.at["m", "color válido (exacto + otra paleta)"] == pytest.approx(0.5)
    p = confusion_pairs(out, ref_raw="xkcd:lime")
    assert p.index.tolist() == [("xkcd:lime", normalize(tab_lime))]


def test_matiz_renderizado_no_usa_la_verdad(tmp_path):
    from PIL import Image

    a = np.full((64, 64, 3), 128, dtype=np.uint8)                        # fondo gris
    a[20:44, 20:44] = (np.asarray(generator_rgb(0.3)) * 255).round().astype(np.uint8)
    p = tmp_path / "x.png"
    Image.fromarray(a).save(p)
    assert render_hue(p) == pytest.approx(0.3, abs=0.01)
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(p)  # sin objeto
    assert math.isnan(render_hue(p))


# ── Todos los colores (§6e) ─────────────────────────────────────────────────────────────────────
from vlmfid.eval.color import all_confusions, category_by, name_distance, palette_catalog  # noqa: E402


def test_distancia_entre_nombres():
    assert name_distance("blue", "blue") == pytest.approx((0.0, 0.0), abs=1e-6)
    dh, de = name_distance("tab:cyan", "bright sky blue")                  # 185.5° frente a 191.9°
    assert dh == pytest.approx(6.4, abs=0.2) and de > 0
    assert all(math.isnan(v) for v in name_distance("blue", None))
    assert all(math.isnan(v) for v in name_distance("blue", "no es un color"))


def _run_generador():
    ref, tol = color_reference(TRAIN, VAL, q=1.0)
    tab_lime = valid_names(1 / 3)["tab"]
    run = pd.DataFrame({"pred_color": ["red", normalize(tab_lime), None, "navy"], "ok_color": [1.0, 0.0, 0.0, 0.0]},
                       index=["v0", "v1", "v2", "v3"])
    return add_generator_columns(add_color_columns(run, ref, tol=tol), ref, noise=0.02)


def test_confusiones_de_todo_val():
    t = all_confusions(_run_generador())
    # se excluye el exacto (v0) y no hay color en v2: quedan otra paleta (v1) y error (v3)
    assert len(t) == 2 and set(t["categoría"]) == {"otra paleta", "error"}
    assert t["frac."].sum() == pytest.approx(1.0)
    assert (t["ΔE2000 nombres"] > 0).all()
    # ancho del tramo de la referencia: "red" es un nombre que el generador produce (tramo > 0); "xkcd:lime" del
    # fixture no (el nombre XKCD de HSV(1/3, 1, 1) es otro), así que no tiene tramo y queda nan
    w = t["ancho tramo ref. (°)"]
    assert w.xs("red", level="referencia").iat[0] > 0
    assert math.isnan(w.xs("xkcd:lime", level="referencia").iat[0])
    assert len(all_confusions(_run_generador(), exclude=())) == 3


def test_categorias_por_matiz_y_paleta():
    out = _run_generador()
    h = category_by(out, "hue", n_bins=4)
    assert h.loc["0–90", "exacto"] == pytest.approx(0.5) and h.loc["0–90", "error"] == pytest.approx(0.5)
    assert h.loc["0–90", "n"] == 2
    p = category_by(out, "palette")
    assert p.loc["css", "omitido"] == pytest.approx(0.5) and p.loc["xkcd", "color válido"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        category_by(out, "otro")


def test_catalogo_de_paletas():
    summ, names = palette_catalog(noise_deg=20)
    assert set(summ.index) == {"tab", "css", "xkcd"}
    for pal in ("tab", "css", "xkcd"):
        assert names.loc[pal, "ancho (°)"].sum() == pytest.approx(360.0)
    assert 0 <= summ.at["xkcd", "fracción < ruido"] <= 1
    assert summ.at["xkcd", "ancho mediano (°)"] < summ.at["tab", "ancho mediano (°)"]
