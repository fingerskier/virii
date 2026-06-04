"""Phase 1 label derivation: composition→Baltimore, lineage→host, manifest contract."""

from capseq.data.labels import (
    MANIFEST_COLUMNS,
    baltimore_from_composition,
    derive_labels,
    from_synthetic,
    host_domain_from_lineage,
)


def test_baltimore_mapping():
    assert baltimore_from_composition("dsDNA") == "dsDNA"
    assert baltimore_from_composition("ssRNA(+)") == "ssRNA(+)"
    assert baltimore_from_composition("ssRNA(-)") == "ssRNA(-)"
    assert baltimore_from_composition("ssRNA(+/-)") == "ssRNA(+)"
    assert baltimore_from_composition("ssRNA-RT") == "ssRNA-RT"
    assert baltimore_from_composition("dsDNA-RT") == "dsDNA-RT"
    assert baltimore_from_composition("dsRNA") == "dsRNA"
    assert baltimore_from_composition("ssDNA(+/-)") == "ssDNA"
    assert baltimore_from_composition("") is None
    assert baltimore_from_composition(None) is None


def test_host_domain_mapping():
    assert host_domain_from_lineage("Bacteria;Proteobacteria") == "Bacteria"
    assert host_domain_from_lineage("Archaea;Euryarchaeota") == "Archaea"
    assert host_domain_from_lineage("Eukaryota;Metazoa;Chordata") == "Eukaryota"
    assert host_domain_from_lineage("Homo sapiens") == "Eukaryota"
    assert host_domain_from_lineage(None) is None


def test_from_synthetic_columns(manifest):
    assert list(manifest.columns) == MANIFEST_COLUMNS
    assert (manifest["seq_len"] > 0).all()
    assert manifest["baltimore"].notna().all()
    assert manifest["host_domain"].notna().all()


def test_derive_labels_writes_manifest_and_counts(manifest, cfg):
    path, counts = derive_labels(manifest, cfg.paths.processed_dir, cfg.targets)
    assert path.exists()
    assert counts["n_total"] == len(manifest)
    assert counts["n_families"] >= 2
    assert "baltimore" in counts and "host_domain" in counts
    assert (cfg.paths.processed_dir / "class_counts.json").exists()


def test_derive_labels_rejects_bad_label(manifest, cfg):
    bad = manifest.copy()
    bad.loc[0, "baltimore"] = "not-a-class"
    import pytest

    with pytest.raises(ValueError):
        derive_labels(bad, cfg.paths.processed_dir, cfg.targets)
