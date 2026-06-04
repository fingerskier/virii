"""Phase 0 smoke fixture: deterministic, well-formed, covers the label spaces."""

from capseq import HOST_DOMAINS
from capseq.data.synthetic import default_spec, generate, write_fixture


def test_generate_is_deterministic():
    a = generate(default_spec(1337))
    b = generate(default_spec(1337))
    assert [r["sequence"] for r in a] == [r["sequence"] for r in b]


def test_generate_size_and_coverage():
    recs = generate(default_spec(1337))
    assert 40 <= len(recs) <= 70  # "~50-sequence fixture"
    hosts = {r["host_domain"] for r in recs}
    assert hosts == set(HOST_DOMAINS)
    # every Baltimore class used must span >1 family so holdout stays meaningful
    from collections import defaultdict

    fams_per_class = defaultdict(set)
    for r in recs:
        fams_per_class[r["baltimore"]].add(r["ictv_family"])
    assert all(len(v) >= 2 for v in fams_per_class.values())


def test_has_near_duplicates():
    recs = generate(default_spec(1337))
    assert any(r["is_near_dup"] for r in recs)


def test_write_fixture(tmp_path):
    out = write_fixture(tmp_path / "fix", default_spec(1337))
    assert (out / "synthetic.fasta").exists()
    assert (out / "synthetic_metadata.tsv").exists()
    assert (out / "FIXTURE.json").exists()
