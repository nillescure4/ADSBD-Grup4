"""Standalone Streamlit blind human audit for P2 Task 06.

Run from the repository root:
    python -m streamlit run src/p2/audit_app.py --server.port 8502

Images are fetched privately from local MinIO; never written to P1 or a public URL.
"""

from __future__ import annotations

from io import BytesIO
import hashlib
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.p2.dataset_preparation import audit_pairs as audit

st.set_page_config(page_title="P2 · Human Pair Audit", page_icon="🔎", layout="wide")


@st.cache_data(show_spinner=False, max_entries=8)
def fetch_verified_image(bucket: str, key: str, expected_sha: str) -> bytes:
    from src.common.minio_client import create_minio_client
    s3 = create_minio_client()
    obj = s3.get_object(Bucket=bucket, Key=key)
    try:
        data = obj["Body"].read(30 * 1024 * 1024 + 1)
    finally:
        obj["Body"].close()
    if len(data) > 30 * 1024 * 1024:
        raise ValueError("Image exceeds 30 MB safety limit")
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError("MinIO image SHA256 differs from versioned Trusted reference")
    with Image.open(BytesIO(data)) as img:
        img.verify()
    return data


@st.cache_data(show_spinner=False, max_entries=4)
def read_version(path: str):
    return audit.read_sample(Path(path))


st.title("P2 · Auditoría visual de parejas")
st.caption("Etiquetado humano ciego de candidatos Jina. No se utilizan identificadores RAWG para decidir si una pareja es válida.")

try:
    default_folder = audit.resolve_version(None, audit.AUDITS_ROOT, "audit-v1-*", "audit")
    default_path = str(default_folder)
except (ValueError, FileNotFoundError):
    default_path = str(audit.AUDITS_ROOT)

with st.sidebar:
    st.header("Sesión")
    directory = Path(st.text_input("Carpeta de auditoría", value=default_path)).resolve()
    reviewer = st.text_input("Identificador del revisor", value="reviewer1")
    st.caption("Usa identificadores anónimos como reviewer1, reviewer2.")
    st.divider()
    st.markdown("**Criterios**")
    st.markdown("**Válida:** lo afirmado por el texto es visualmente compatible y observable.")
    st.markdown("**Parcial:** comparte tema, pero incluye elementos no verificables en la imagen.")
    st.markdown("**Inválida:** no describe la imagen o contradice lo visible.")
    st.markdown("**No evaluable:** la imagen no puede visualizarse o faltan evidencias.")

try:
    reviewer = audit.check_reviewer(reviewer)
    rows, summary, manifest_sha = read_version(str(directory))
    db_path = audit.annotation_db_path(directory.name)
    annotated = audit.read_annotations(db_path, reviewer, manifest_sha)
    if set(annotated) - {r["audit_pair_id"] for r in rows}:
        raise ValueError("Annotation DB contains pairs outside this audit sample")
except Exception as exc:
    st.error(f"No se puede abrir la sesión de auditoría: {type(exc).__name__}: {exc}")
    st.stop()

st.progress(len(annotated) / len(rows) if rows else 0)
st.caption(f"**{len(annotated)} / {len(rows)}** asociaciones etiquetadas por {reviewer}. Los resultados se guardan automáticamente en SQLite local.")

first, second = st.columns(2)
with first:
    split_filter = st.selectbox("Conjunto", ["all", "train", "validation", "test"], index=0)
with second:
    state_filter = st.selectbox("Estado", ["pending", "all", "reviewed"], index=0)

visible = [r for r in rows if (split_filter == "all" or r["split"] == split_filter)
           and (state_filter == "all" or (r["audit_pair_id"] in annotated) == (state_filter == "reviewed"))]
if not visible:
    st.success("No quedan asociaciones en este filtro. Puedes revisar otros conjuntos o exportar las etiquetas.")
    st.stop()

cursor_key = f"audit_cursor_{directory.name}_{reviewer}_{split_filter}_{state_filter}"
if cursor_key not in st.session_state:
    st.session_state[cursor_key] = 0
st.session_state[cursor_key] = min(st.session_state[cursor_key], len(visible) - 1)
left, mid, right = st.columns([1, 3, 1], vertical_alignment="bottom")
with left:
    if st.button("Anterior", disabled=st.session_state[cursor_key] == 0, use_container_width=True):
        st.session_state[cursor_key] -= 1
        st.rerun()
with mid:
    st.caption(f"Asociación {st.session_state[cursor_key]+1} / {len(visible)} de la vista actual")
with right:
    if st.button("Siguiente", disabled=st.session_state[cursor_key] == len(visible)-1, use_container_width=True):
        st.session_state[cursor_key] += 1
        st.rerun()

row = visible[st.session_state[cursor_key]]
current_id = row["audit_pair_id"]
existing = annotated.get(current_id)
if row["split"] == "test":
    st.warning("TEST: esta anotación solo diagnostica candidatos seleccionados por Jina. NO es verdad-terreno independiente y no debe usarse para calibrar umbrales.")

image_col, fragment_col = st.columns([1.25, 1], gap="large")
image_ok = False
with image_col:
    st.subheader("Captura original verificada")
    try:
        image_bytes = fetch_verified_image(row["image_bucket"], row["image_key"], row["image_sha256"])
        st.image(Image.open(BytesIO(image_bytes)), use_container_width=True)
        image_ok = True
    except (Exception, UnidentifiedImageError) as exc:
        st.error(f"No se ha podido validar la imagen: {type(exc).__name__}: {exc}")
        st.caption("Marca 'No evaluable' o comprueba MinIO. No etiquetes la pareja como válida sin visualizarla.")
with fragment_col:
    st.subheader("Fragmento de descripción")
    st.text_area("Texto original", value=row["text"], height=170, disabled=True,
                 key=f"fragment_{current_id}")
    st.caption("Texto exacto de Trusted. Solo evalúa lo que pueda observarse en la captura.")
    if existing:
        st.info(f"Etiqueta guardada: **{existing['label']}**")
        with st.expander("Señales del teacher (después de etiquetar)"):
            st.write({"cosine": row["cosine_similarity"],
                      "score_band": row["score_band"],
                      "mutual_top5": row["mutual_topk"],
                      "capped_selection": row["in_capped_selection"],
                      "image_to_text_rank": row["image_to_text_rank"]})

notes = st.text_area("Observaciones (opcionales)", value=existing["notes"] if existing else "",
                     key=f"notes_{reviewer}_{current_id}", max_chars=1500,
                     placeholder="¿Qué información está o no está respaldada por la imagen?")
st.caption("Puedes corregir una etiqueta guardando otra; el archivo SQLite conserva la última decisión y su fecha.")
buttons = st.columns(4)
labels = [("valid", "Válida"), ("partial", "Parcial"), ("invalid", "Inválida"),
          ("unreviewable", "No evaluable")]
for col, (label, caption) in zip(buttons, labels):
    with col:
        disabled = not image_ok and label != "unreviewable"
        if st.button(caption, key=f"save_{current_id}_{label}",
                     disabled=disabled, use_container_width=True):
            audit.save_annotation(db_path, rows, manifest_sha, pair_id=current_id,
                                  reviewer=reviewer, label=label, notes=notes)
            st.rerun()

with st.expander("Estado y exportación"):
    st.write("Muestra estratificada por similitud, reciprocidad y pertenencia a la selección limitada. "
             "Los porcentajes sin ponderar NO son estimaciones representativas del conjunto completo.")
    stats = {split: sum(r["split"] == split and r["audit_pair_id"] in annotated for r in rows)
             for split in audit.SPLITS}
    st.write("Asociaciones etiquetadas por split:", stats)
    if st.button("Exportar etiquetas y resumen", key="export_labels"):
        try:
            folder, report = audit.export_report(directory, reviewer)
            st.success(f"Exportadas {report['total_labeled']} anotaciones en {folder}")
        except Exception as exc:
            st.error(f"Error al exportar: {exc}")
