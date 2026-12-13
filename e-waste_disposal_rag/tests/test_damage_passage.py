"""The damaged-battery passage reaches the model only when the question mentions damage (real seed data)."""
from datetime import date

import pytest

from ewaste_rag import config, retrieve, store

TODAY = date(2026, 12, 12)  # fixed, so the reviewed records never expire under the test


@pytest.fixture(scope="module")
def seed(tmp_path_factory):
    db = tmp_path_factory.mktemp("seed") / "seed.db"
    store.build(config.DEFAULT_DATA_DIR, db, TODAY)
    return db, store.load_content(db, TODAY)


@pytest.mark.parametrize("question, included", [
    ("My battery is swollen, where does it go?", True),
    ("The back is bulging near the battery", True),
    ("Where does a lithium battery go?", False),
    (None, False),
])
def test_damaged_battery_passage_needs_a_mention_of_damage(seed, question, included):
    db, content = seed
    text = retrieve.query_text(question, content.descriptions()["phone_tablet"], "recycle")
    found = [p["id"] for p in retrieve.retrieve(db, content, "phone_tablet", text)]
    assert found and ("passage.epa_battery.damaged" in found) is included
