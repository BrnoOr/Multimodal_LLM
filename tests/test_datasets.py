"""Datasets enchufables (configs/datasets/): M3DI sin cambios, tabla genérica, evaluador por léxico.

Todo con datos sintéticos (tmp_path): no lee los datos clínicos ni descarga modelos.
"""

from pathlib import Path

import polars as pl
import pytest
from omegaconf import OmegaConf
from PIL import Image

import vlmfid.data.datasets as D
from vlmfid.config import compose
from vlmfid.data.manifest import ImageRecordDataset, data_root, load_manifest, manifest_path
from vlmfid.data.table import build_split_table, check_split_leakage
from vlmfid.eval.scorers import LexiconScorer, M3DIScorer, NoScorer, fold, get_scorer
from vlmfid.paths import M3DI_ROOT

# ── especificación de prueba ──────────────────────────────────────────────────────────────────────
SPEC = {
    "name": "fake",
    "root_env": "FAKE_ROOT_NO_DEFINIDA",
    "default_root": "data/raw/fake",
    "layout": "table",
    "table": {"file": "{split}.csv", "image": "img", "caption": "txt", "group": "patient"},
    "prompts": "configs/prompts.yaml",
    "scorer": "lexicon",
    "selection_fallback": None,
    "attributes": [
        {"name": "lado", "column": "side", "values": {"izquierdo": ["izquierda", "left"], "derecho": ["derecha", "right"]}},
        {"name": "hallazgo", "column": "finding",
         "values": {"ausente": ["sin hemorragia", "no hemorrhage"], "presente": ["hemorragia", "hemorrhage"]}},
    ],
}


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    """configs/datasets/fake.yaml en un directorio temporal."""
    cfg_dir = tmp_path / "datasets"
    cfg_dir.mkdir()
    (cfg_dir / "fake.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(SPEC)), encoding="utf-8")
    monkeypatch.setattr(D, "DATASET_CONFIGS", cfg_dir)
    return D.load_dataset_spec("fake")


def _write_split(raw: Path, split: str, rows: list[dict]):
    (raw / "img").mkdir(parents=True, exist_ok=True)
    for r in rows:
        Image.new("RGB", (32, 32), (10, 20, 30)).save(raw / r["img"])
    pl.DataFrame(rows).write_csv(raw / f"{split}.csv")


def _rows(prefix: str, n: int, patient0: int = 0):
    sides, finds = ["izquierdo", "derecho"], ["ausente", "presente"]
    return [{"img": f"img/{prefix}{i}.png", "txt": f"Caption {prefix}{i}.", "patient": f"P{patient0 + i}",
             "side": sides[i % 2], "finding": finds[(i // 2) % 2], "rut": "12.345.678-9"} for i in range(n)]


# ── M3DI no cambia ────────────────────────────────────────────────────────────────────────────────
def test_m3di_sigue_igual():
    spec = D.load_dataset_spec("m3di")
    assert spec.layout == "m3di" and spec.scorer == "m3di"
    assert data_root() == M3DI_ROOT and data_root(dataset="m3di") == M3DI_ROOT
    assert D.run_prefix("m3di") == "" and D.run_prefix(None) == ""
    assert isinstance(get_scorer(), M3DIScorer) and isinstance(get_scorer("m3di"), M3DIScorer)
    assert get_scorer("m3di").metrics == ("shape", "x", "y", "color", "pos", "attr_mean")
    cfg = compose(["model=llava_ov", "prompt=p1_attributes"])
    assert cfg.exp_id == f"zeroshot_{cfg.model.name}_{cfg.model.quant}_p1_attributes_val"   # sin prefijo


def test_plantilla_neuro_es_valida_y_no_inventa_atributos():
    spec = D.load_dataset_spec("neuro")
    assert spec.layout == "table" and spec.scorer == "none" and spec.selection_fallback is None
    assert isinstance(get_scorer("neuro"), NoScorer) and get_scorer("neuro").metrics == ()
    cfg = compose(["model=llava_ov", "data.dataset=neuro"])
    assert cfg.prompt.id == "p0_minimal" and cfg.exp_id.startswith("neuro_zeroshot_")
    with pytest.raises(FileNotFoundError):                    # p1_attributes es de M3DI: no existe en neuro
        compose(["model=llava_ov", "data.dataset=neuro", "prompt=p1_attributes"])


def test_ajuste_de_vlm_sin_atributos_se_niega():
    from vlmfid.train.config import compose_train

    with pytest.raises(ValueError, match="selection_fallback"):
        compose_train(["model=llava_ov", "data.dataset=neuro", "prompt=p0_minimal"])


def test_ydecoder_con_otro_dataset():
    from vlmfid.train.ydecoder import default_exp_id, selection_for, text_source

    base = OmegaConf.load(Path(D.CONFIGS) / "ydecoder.yaml")
    cfg = OmegaConf.merge(base, OmegaConf.create({"model": {"name": "vljepa_open_msrvtt", "quant": "nf4"}, "seed": 0,
                                                  "data": {"dataset": "neuro"}}))
    cfg.decoder.text_source = "m3di"
    with pytest.raises(ValueError, match="text_source=dataset"):
        text_source(cfg)
    cfg.decoder.text_source = "dataset"
    assert selection_for(cfg, "dataset") == "cider"          # neuro sin atributos
    assert default_exp_id(cfg).startswith("neuro_ydec_") and "_dataset_" in default_exp_id(cfg)


# ── tabla -> manifiesto ───────────────────────────────────────────────────────────────────────────
def test_tabla_a_manifiesto(tmp_path, fake_dataset):
    raw = tmp_path / "raw"
    _write_split(raw, "train", _rows("a", 6))
    _write_split(raw, "val", _rows("b", 4, patient0=100))
    df = build_split_table(raw, "val", fake_dataset, verbose=False)
    assert df.columns == ["id", "image_id", "image_path", "caption_ref", "split", "variant", "row_idx", "side", "finding"]
    assert "rut" not in df.columns and "patient" not in df.columns     # columnas no declaradas no pasan
    out = tmp_path / "manifests"
    out.mkdir()
    df.write_parquet(manifest_path("val", "fake", "base", out))
    recs = load_manifest("val", "fake", manifest_dir=out)
    assert recs[0]["id"] == "base/val/b0" and recs[0]["caption"] == "Caption b0."
    assert recs[0]["latents_image"] == {"side": "izquierdo", "finding": "ausente"}
    rec, img = ImageRecordDataset(recs, raw)[0]
    assert img.mode == "RGB" and img.size == (32, 32)
    assert check_split_leakage(raw, fake_dataset) == {"images": 0, "groups": 0}


def test_tabla_detecta_fuga_y_errores(tmp_path, fake_dataset):
    raw = tmp_path / "raw"
    _write_split(raw, "train", _rows("a", 4))
    _write_split(raw, "val", _rows("b", 4, patient0=2))       # P2 y P3 en train y en val
    assert check_split_leakage(raw, fake_dataset) == {"images": 0, "groups": 2}
    (raw / "img" / "b0.png").unlink()
    with pytest.raises(ValueError, match="no existen"):
        build_split_table(raw, "val", fake_dataset, verbose=False)
    bad = _rows("c", 2)
    bad[1]["txt"] = ""
    _write_split(raw, "test", bad)
    with pytest.raises(ValueError, match="sin caption"):
        build_split_table(raw, "test", fake_dataset, verbose=False)


def test_imagen_de_16_bits_se_rechaza(tmp_path):
    Image.new("I;16", (8, 8)).save(tmp_path / "x.png")
    ds = ImageRecordDataset([{"image_path": "x.png"}], tmp_path)
    with pytest.raises(ValueError, match="8 bits"):
        ds[0]


# ── evaluador por léxico ──────────────────────────────────────────────────────────────────────────
def test_lexico_primera_mencion_y_expresion_mas_larga(fake_dataset):
    sc = LexiconScorer(fake_dataset)
    assert sc.metrics == ("lado", "hallazgo", "attr_mean")
    e = sc.extract("Lesión en el hemisferio DERECHO, sin hemorragia.")
    assert e["lado"] == "derecho" and e["hallazgo"] == "ausente" and e["n_hallazgo"] == 1
    e = sc.extract("Hemorragia izquierda; el lado derecho normal.")
    assert e["lado"] == "izquierdo" and e["n_lado"] == 2 and e["hallazgo"] == "presente"
    assert sc.extract("hemorrhagic")["hallazgo"] is None       # palabra completa
    assert sc.extract("Nada relevante.")["lado"] is None
    assert fold("  Hemorragia   IZQUIÉRDA ") == "hemorragia izquierda"


def test_lexico_json_y_puntaje(fake_dataset):
    sc = LexiconScorer(fake_dataset)
    e = sc.extract('{"lado": "Left", "hallazgo": "hemorragia"}', json_mode=True)
    assert e["json_ok"] and e["lado"] == "izquierdo" and e["hallazgo"] == "presente"
    assert sc.extract("no es json", json_mode=True)["json_ok"] is False
    recs = [{"id": "1", "latents_image": {"side": "derecho", "finding": "ausente"}, "latents_text": {}},
            {"id": "2", "latents_image": {"side": "izquierdo", "finding": "presente"}, "latents_text": {}}]
    m = sc.score_texts(["derecha, sin hemorragia", "derecha con hemorragia"], recs)
    assert m == {"lado": 0.5, "hallazgo": 1.0, "attr_mean": 0.75, "n": 2}
    with pytest.raises(ValueError, match="léxico"):
        sc.truth({"id": "3", "latents_image": {"side": "arriba", "finding": "ausente"}, "latents_text": {}})


def test_lexico_rechaza_expresion_ambigua():
    spec = OmegaConf.create({"attributes": [{"name": "a", "column": "a",
                                             "values": {"x": ["foo"], "y": ["Foo"]}}]})
    with pytest.raises(ValueError, match="(?i)foo"):
        LexiconScorer(spec)


def test_get_scorer_usa_el_yaml(fake_dataset):
    assert isinstance(get_scorer("fake"), LexiconScorer)
    with pytest.raises(FileNotFoundError):
        get_scorer("no_existe")
