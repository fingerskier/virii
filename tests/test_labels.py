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


def test_from_real_path(tmp_path):
    """The real-data path (ICTV VMR xlsx + Virus-Host DB tsv + FASTA) end-to-end."""
    import pandas as pd

    from capseq.data.labels import from_real

    raw = tmp_path / "raw"
    (raw / "fasta").mkdir(parents=True)
    # VMR with messy column names + a multi-accession cell + a labelless accession
    pd.DataFrame({
        "Virus GENBANK accession": ["NC_001416", "NC_045512.2", "x: NC_002016; NC_002017", "NC_404"],
        "Genome composition": ["dsDNA", "ssRNA(+)", "ssRNA(-)", "ssDNA"],
        "Family": ["Demoviridae", "Coronaviridae", "Orthomyxoviridae", "Microviridae"],
        "Genus": ["Lambda", "Beta", "Alpha", "Goku"],
    }).to_excel(raw / "vmr.xlsx", index=False)
    (raw / "virushostdb.tsv").write_text(
        "refseq id\thost lineage\n"
        "NC_001416\tBacteria; Pseudomonadota\n"
        "NC_045512.2\tEukaryota; Metazoa\n"
        "NC_002016\tEukaryota; Metazoa\n"
        "NC_002017\tEukaryota; Metazoa\n"  # NC_404 absent → dropped (needs both labels)
    )
    (raw / "fasta" / "v.fa").write_text(
        "".join(f">{a} desc\n{'ACGTACGTAC' * 6}\n"
                for a in ["NC_001416", "NC_045512.2", "NC_002016", "NC_002017"])
    )

    df = from_real(raw)
    accs = set(df["accession"])
    assert {"NC_001416", "NC_045512.2", "NC_002016", "NC_002017"} <= accs
    assert "NC_404" not in accs  # missing host label → excluded
    assert df.loc[df.accession == "NC_001416", "baltimore"].iloc[0] == "dsDNA"
    assert df.loc[df.accession == "NC_001416", "host_domain"].iloc[0] == "Bacteria"
    assert (df["seq_len"] > 0).all()
