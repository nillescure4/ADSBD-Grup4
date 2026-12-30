"""Lightweight offline smoke tests: no MinIO, no model downloads, no Chroma import."""

from pathlib import Path
import sqlite3
import tempfile

from src.p2.dataset_preparation.inventory import (
    JINA_IMAGE, JINA_TEXT, CLAP_AUDIO, CLAP_TEXT,
    chroma_metadata, compare_sources, summarize_collection,
    inventory_repository_backup, reference_comparison, P1_BACKUP_SOURCE_REFERENCE,
)


def test_read_only_chroma_inventory():
    with tempfile.TemporaryDirectory() as folder:
        filename = Path(folder) / "chroma.sqlite3"
        db = sqlite3.connect(filename)
        db.executescript("""
            CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT, dimension INTEGER);
            CREATE TABLE segments (id TEXT PRIMARY KEY, collection TEXT);
            CREATE TABLE embeddings (id INTEGER PRIMARY KEY, segment_id TEXT, embedding_id TEXT);
            CREATE TABLE embedding_metadata (
                id INTEGER, key TEXT, string_value TEXT, int_value INTEGER,
                float_value REAL, bool_value INTEGER
            );
            INSERT INTO collections VALUES ('c1','images_jina_clip_v2',1024);
            INSERT INTO collections VALUES ('c2','texts_jina_clip_v2',1024);
            INSERT INTO collections VALUES ('c3','audio_clap_center10_v1',512);
            INSERT INTO collections VALUES ('c4','texts_clap',512);
            INSERT INTO segments VALUES ('s1','c1');
            INSERT INTO segments VALUES ('s2','c2');
            INSERT INTO segments VALUES ('s3','c3');
            INSERT INTO segments VALUES ('s4','c4');
            INSERT INTO embeddings VALUES (1,'s1','img_1');
            INSERT INTO embeddings VALUES (2,'s2','txt_1');
            INSERT INTO embedding_metadata VALUES (1,'trusted_object_key','images/img_1.jpg',NULL,NULL,NULL);
            INSERT INTO embedding_metadata VALUES (1,'game_id',NULL,42,NULL,NULL);
            INSERT INTO embedding_metadata VALUES (1,'trusted_bucket','3.trusted-zone',NULL,NULL,NULL);
            INSERT INTO embedding_metadata VALUES (2,'game_id',NULL,42,NULL,NULL);
            INSERT INTO embedding_metadata VALUES (2,'collection_date','2026-10-28',NULL,NULL,NULL);
        """)
        db.commit()
        db.close()
        result = chroma_metadata(filename)
        assert len(result["_rows"][JINA_IMAGE]) == 1
        assert result["_rows"][JINA_IMAGE]["img_1"]["game_id"] == 42
        assert summarize_collection(JINA_TEXT, result["_rows"][JINA_TEXT])["embeddings"] == 1
        assert filename.exists()
        assert len(result["_rows"][CLAP_AUDIO]) == 0
        assert len(result["_rows"][CLAP_TEXT]) == 0

        text = {"_all_records": [{"game_id": 42, "date": "2026-10-28", "nonempty": True}],
                "_latest_records": {42: {}}}
        warnings = []
        cross = compare_sources(["images/img_1.jpg"], [], text, result,
                                "3.trusted-zone", None, False, warnings)
        assert cross["images"]["trusted_images_not_indexed"] == 0
        assert cross["images"]["indexed_images_missing_in_trusted"] == 0
        assert cross["texts"]["trusted_game_dates_not_indexed"] == 0
        assert warnings == []


def test_development_reference_is_optional():
    warnings = []
    check = reference_comparison(50, 16, expect_development=False, warnings=warnings)
    assert not warnings
    assert not check["checks"]["trusted_images"]["matches_development"]
    check = reference_comparison(50, 16, expect_development=True, warnings=warnings)
    assert check["profile_enforced"] == "development"
    assert len(warnings) == 2


def test_repository_backup_inventory_is_not_trusted(tmp_path):
    (tmp_path / "backup_data/rawg/images").mkdir(parents=True)
    (tmp_path / "backup_data/rawg/images/a.jpg").write_bytes(b"not important")
    result = inventory_repository_backup(tmp_path)
    assert result["present"]
    assert result["source_counts"]["rawg_screenshots"] == 1
    assert not result["matches_documented_backup"]
