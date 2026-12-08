"""Manifiesto desde una tabla: el formato genérico para datasets que no tienen el layout de M3DI.

Se espera una tabla (CSV, JSONL o Parquet) con una fila por imagen. Las columnas se declaran en
configs/datasets/<nombre>.yaml, sección `table`:

    file          un archivo para todos los splits (con columna de split) o una plantilla por split,
                  p. ej. "{split}.csv". Relativo a la raíz de los datos.
    image         columna con la ruta de la imagen, relativa a la raíz de los datos
    caption       columna con la descripción de referencia (el objetivo del ajuste)
    split         columna con el split (train / val / test); no hace falta si el archivo es por split
    id            columna con un identificador de imagen (opcional; si no, el nombre del archivo sin extensión)
    group         columna que agrupa imágenes que no pueden quedar en splits distintos (p. ej. paciente).
                  Solo se usa para verificar que no haya fuga entre splits: NO se copia al manifiesto.

Al manifiesto pasan solo las columnas declaradas: la imagen, el caption y las columnas de los atributos
(`attributes[*].column`). Cualquier otra columna de la tabla (identificadores, datos personales) se
descarta, para que no termine en runs/ ni en predictions.jsonl.

El resultado tiene el mismo esquema que el de M3DI (id, image_id, image_path, caption_ref, split,
variant, row_idx + atributos sin prefijo), así que `load_manifest` y todo lo que viene después no cambian.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

SPLITS = ("train", "val", "test")


def read_table(path: Path) -> pl.DataFrame:
    suf = path.suffix.lower()
    if suf == ".csv":
        return pl.read_csv(path, infer_schema_length=10_000)
    if suf in (".jsonl", ".ndjson"):
        return pl.read_ndjson(path)
    if suf == ".parquet":
        return pl.read_parquet(path)
    raise ValueError(f"{path}: formato no soportado ({suf}); usa CSV, JSONL o Parquet")


def _columns(spec) -> dict:
    t = spec.table
    cols = {"image": str(t.image), "caption": str(t.caption)}
    for k in ("split", "id", "group"):
        if t.get(k):
            cols[k] = str(t[k])
    return cols


def attribute_columns(spec) -> list[str]:
    return [str(a.column) for a in (spec.get("attributes") or [])]


def load_table(raw: str | Path, spec, split: str) -> pl.DataFrame:
    """Filas de un split, tal como vienen en la tabla (antes de validar)."""
    raw = Path(raw)
    f = str(spec.table.file)
    per_split = "{split}" in f
    path = raw / f.format(split=split)
    if not path.exists():
        raise FileNotFoundError(f"no existe {path}")
    df = read_table(path)
    cols = _columns(spec)
    if not per_split:
        if "split" not in cols:
            raise ValueError(f"{spec.name}: un solo archivo para todos los splits requiere `table.split`")
        df = df.filter(pl.col(cols["split"]).cast(pl.String) == split)
    return df


def build_split_table(raw: str | Path, split: str, spec, variant: str = "base",
                      check_images: bool = True, verbose: bool = True) -> pl.DataFrame:
    """Manifiesto de un split a partir de la tabla declarada en `spec` (con el esquema del de M3DI)."""
    raw = Path(raw)
    log = print if verbose else (lambda *a, **k: None)
    cols = _columns(spec)
    attrs = attribute_columns(spec)
    df = load_table(raw, spec, split)
    need = [cols["image"], cols["caption"], *([cols["id"]] if "id" in cols else []), *attrs]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"[{split}] faltan columnas en la tabla: {missing}. Columnas: {df.columns}")
    if df.height == 0:
        raise ValueError(f"[{split}] sin filas")

    img = df[cols["image"]].cast(pl.String)
    cap = df[cols["caption"]].cast(pl.String)
    if img.null_count() or (img.str.strip_chars() == "").any():
        raise ValueError(f"[{split}] hay filas sin ruta de imagen")
    if cap.null_count() or (cap.str.strip_chars() == "").any():
        raise ValueError(f"[{split}] hay filas sin caption")
    rel = [Path(p).as_posix() for p in img.to_list()]
    if any(Path(p).is_absolute() for p in rel):
        raise ValueError(f"[{split}] las rutas de imagen deben ser relativas a la raíz de los datos ({raw})")
    if check_images:
        absent = [p for p in rel if not (raw / p).is_file()]
        if absent:
            raise ValueError(f"[{split}] {len(absent)} imágenes no existen bajo {raw}, p. ej. {absent[:3]}")
    image_id = (df[cols["id"]].cast(pl.String).to_list() if "id" in cols else [Path(p).stem for p in rel])
    if len(set(image_id)) != len(image_id):
        raise ValueError(f"[{split}] identificadores de imagen repetidos: cada fila debe ser una imagen distinta")

    out = pl.DataFrame({
        "image_id": image_id,
        "image_path": rel,
        "caption_ref": [c.strip() for c in cap.to_list()],
        "row_idx": list(range(df.height)),
    }, schema_overrides={"row_idx": pl.UInt32})
    for c in attrs:
        out = out.with_columns(df[c].alias(c))
    out = out.with_columns(
        pl.lit(split).alias("split"),
        pl.lit(variant).alias("variant"),
        pl.format("{}/{}/{}", pl.lit(variant), pl.lit(split), pl.col("image_id")).alias("id"),
    )
    log(f"[{split}] {out.height} filas; atributos: {attrs or 'ninguno'}")
    front = ["id", "image_id", "image_path", "caption_ref", "split", "variant", "row_idx"]
    return out.select(front + attrs)


def check_split_leakage(raw: str | Path, spec, splits=SPLITS) -> dict:
    """Imágenes y grupos (p. ej. pacientes) que aparecen en más de un split. Con datos clínicos un mismo
    paciente en train y en test inflaría los resultados: si hay coincidencias, `build_manifest` se detiene."""
    raw = Path(raw)
    cols = _columns(spec)
    seen_img: dict[str, set] = {}
    seen_grp: dict[str, set] = {}
    for s in splits:
        try:
            df = load_table(raw, spec, s)
        except FileNotFoundError:
            continue
        for p in df[cols["image"]].cast(pl.String).to_list():
            seen_img.setdefault(Path(p).as_posix(), set()).add(s)
        if "group" in cols:
            for g in df[cols["group"]].cast(pl.String).to_list():
                seen_grp.setdefault(g, set()).add(s)
    return {"images": sum(len(v) > 1 for v in seen_img.values()),
            "groups": sum(len(v) > 1 for v in seen_grp.values()) if "group" in cols else None}
