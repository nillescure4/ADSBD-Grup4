"""Streamlit app: independently caption P2 Task 03 *test* images.

Run from the repository root:
  python -m streamlit run src/p2/evaluation/caption_app.py --server.port 8503

Never show RAWG descriptions, Jina suggestions or game identifiers. Captions are
human-written, visually grounded English sentences and never enter training.
"""
from __future__ import annotations

from io import BytesIO
import hashlib
from pathlib import Path

import streamlit as st
from PIL import Image

from src.p2.evaluation import independent_benchmark as benchmark

st.set_page_config(page_title='P2 · Independent visual benchmark', page_icon='🖼️', layout='wide')


@st.cache_data(show_spinner=False, max_entries=8)
def fetch_image(bucket: str, key: str, expected_sha: str) -> bytes:
    from src.common.minio_client import create_minio_client
    cli = create_minio_client()
    response = cli.get_object(Bucket=bucket, Key=key)
    try:
        body = response['Body'].read(30 * 1024 * 1024 + 1)
    finally:
        response['Body'].close()
    if len(body) > 30 * 1024 * 1024:
        raise ValueError('Image exceeds 30 MB')
    if hashlib.sha256(body).hexdigest() != expected_sha:
        raise ValueError('Image SHA-256 differs from verified Trusted reference')
    with Image.open(BytesIO(body)) as image:
        image.verify()
    return body


st.title('P2 · Benchmark visual independiente')
st.caption('Muestra aleatoria del test original de P2. Redacta el texto desde la imagen, SIN consultar RAWG, Jina ni el nombre del videojuego.')
st.info('Escribe una descripción concreta **en inglés** de lo que se ve (6–35 palabras, máximo 250 caracteres). Evita afirmaciones genéricas o detalles que no se puedan observar. Menús, portadas y cinemáticas también se describen; no deben descartarse solo por su tipo.')

try:
    default_dir = str(benchmark.resolve_single(benchmark.SAMPLES_ROOT, 'evalsample'))
except (FileNotFoundError, ValueError):
    default_dir = str(benchmark.SAMPLES_ROOT)

with st.sidebar:
    st.header('Sesión de anotación')
    sample_dir = Path(st.text_input('Carpeta de muestra', value=default_dir)).resolve()
    reviewer = st.text_input('Revisor', value='reviewer1')
    display_filter = st.selectbox('Mostrar', ['Pendientes', 'Todas', 'Revisadas'])
    st.markdown('**Cómo escribir las descripciones**')
    st.markdown('Describe objetos, personas, acciones, interfaz y detalles visibles. Evita identificar el juego por conocimientos previos. Una sola frase específica suele bastar.')

try:
    reviewer = benchmark.reviewer_name(reviewer)
    rows, summary, sha = benchmark.read_sample(sample_dir)
    previous = benchmark.read_annotations(sample_dir, reviewer, sha, rows)
except Exception as exc:
    st.error(f'No se puede cargar la sesión: {type(exc).__name__}: {exc}')
    st.stop()

st.progress(len(previous) / len(rows))
st.write(f'**{len(previous)} / {len(rows)}** imágenes revisadas. Las anotaciones se guardan automáticamente en un archivo JSONL local.')

visible = [r for r in rows if (display_filter == 'Todas'
                            or (r['sample_id'] in previous) == (display_filter == 'Revisadas'))]
if not visible:
    st.success('No quedan imágenes en este filtro. Puedes revisar las anotaciones anteriores o exportar el benchmark.')
    st.stop()

cursor_key = f'benchmark_cursor_{sample_dir.name}_{reviewer}_{display_filter}'
if cursor_key not in st.session_state:
    st.session_state[cursor_key] = 0
st.session_state[cursor_key] = min(st.session_state[cursor_key], len(visible) - 1)
prev_btn, middle, next_btn = st.columns([1, 3, 1])
with prev_btn:
    if st.button('Anterior', disabled=st.session_state[cursor_key] == 0, use_container_width=True):
        st.session_state[cursor_key] -= 1
        st.rerun()
with middle:
    st.caption(f'Imagen {st.session_state[cursor_key] + 1} de {len(visible)} en esta vista')
with next_btn:
    if st.button('Siguiente', disabled=st.session_state[cursor_key] == len(visible) - 1,
                 use_container_width=True):
        st.session_state[cursor_key] += 1
        st.rerun()

row = visible[st.session_state[cursor_key]]
sid = row['sample_id']
old = previous.get(sid, {})
st.subheader('Imagen original del conjunto de test')
image_ok = False
try:
    data = fetch_image(row['trusted_bucket'], row['trusted_object_key'], row['trusted_object_sha256'])
    st.image(Image.open(BytesIO(data)), use_container_width=True)
    image_ok = True
except Exception as exc:
    st.error(f'No se ha podido validar la imagen: {type(exc).__name__}: {exc}')

with st.form(key=f'visual_caption_{reviewer}_{sid}'):
    status = st.radio('Estado', ['captioned', 'unusable'], horizontal=True,
                      index=0 if old.get('status', 'captioned') == 'captioned' else 1,
                      format_func=lambda x: {'captioned':'Describir imagen', 'unusable':'No utilizable (justificar)'}[x])
    caption = st.text_area('Descripción visual original en inglés',
                           value=old.get('caption', ''), max_chars=250, height=105,
                           placeholder='A character in armor stands on a rocky path beside a ruined stone tower.')
    visual_type = st.selectbox('Tipo de imagen (etiqueta manual opcional)', benchmark.VALID_TYPES,
                               index=benchmark.VALID_TYPES.index(old.get('visual_type', 'unknown')))
    notes = st.text_area('Observaciones / motivo de exclusión', value=old.get('notes', ''), max_chars=1000)
    save = st.form_submit_button('Guardar esta anotación', use_container_width=True)
    if save:
        if not image_ok and status == 'captioned':
            st.error('No puedes describir una imagen que no se ha podido verificar.')
        else:
            try:
                benchmark.save_annotation(sample_dir, reviewer, sid, status=status,
                                           caption=caption if status == 'captioned' else '',
                                           visual_type=visual_type, notes=notes)
                st.rerun()
            except Exception as exc:
                st.error(f'Error de validación: {exc}')

with st.expander('Protocolo de evaluación'):
    st.markdown('Las imágenes se seleccionaron del split de **test** de la Tarea 03, una por videojuego, sin consultar propuestas Jina. Cada texto lo redacta el revisor mirando solo la imagen. El resultado permite comparar CLIP original vs ajustado sobre una galería fija. Las descripciones humanas **no son datos de entrenamiento**.')
    st.markdown('Para finalizar, completa todas las imágenes y ejecuta:')
    st.code('python -m src.p2.evaluation.independent_benchmark export --reviewer reviewer1')
