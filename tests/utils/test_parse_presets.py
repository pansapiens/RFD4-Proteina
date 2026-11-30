"""Tests for project-specific AtomWorks parse presets."""

import gzip
from pathlib import Path

import biotite.structure as struc
import numpy as np
import pytest
from atomworks.constants import STANDARD_AA
from atomworks.io.parser import parse
from atomworks.ml.utils.token import get_token_starts

from rfproteina.datapipes.bonds import compute_token_bond_features
from rfproteina.inference_utils.condition_spec import load_condition_spec_inputs
from rfproteina.metrics.oracles.af3_oracle import AF3Oracle
from rfproteina.utils.parse_presets import (
    ANNOTATED_CIF,
    DISTILLATION,
    RCSB_WITH_METALS,
    STANDARD_ANNOTATIONS_ONLY,
)
from tests.conftest import TEST_DATA_DIR

_DISULF_FIXTURE = TEST_DATA_DIR / "cyclic_peptides" / "cpsea_disulfide_7bob.cif.gz"


def _write_cif_with_disulf_conn_type(tmp_path: Path, value_order: str) -> Path:
    """Rewrite the CYS118-CYS123 ``_struct_conn`` row to standard mmCIF ``disulf``."""
    with gzip.open(_DISULF_FIXTURE, "rt") as fh:
        raw = fh.read()
    old_row = "2 covale ? L L CYS CYS 118 123 SG SG . ."
    assert old_row in raw
    rewritten = raw.replace(old_row, f"2 disulf {value_order} L L CYS CYS 118 123 SG SG . .", 1)
    out = tmp_path / f"disulf_{value_order.replace('?', 'q')}.cif"
    out.write_text(rewritten)
    return out


def _find_sg_sg_bonds(aa: struc.AtomArray) -> np.ndarray:
    """Return ``(i, j, btype)`` rows for CYS:SG-CYS:SG bonds in ``aa``."""
    assert aa.bonds is not None
    bonds = aa.bonds.as_array()
    mask = (
        (aa.res_name[bonds[:, 0]] == "CYS")
        & (aa.atom_name[bonds[:, 0]] == "SG")
        & (aa.res_name[bonds[:, 1]] == "CYS")
        & (aa.atom_name[bonds[:, 1]] == "SG")
    )
    return bonds[mask]


@pytest.mark.parametrize(
    "preset",
    [RCSB_WITH_METALS, DISTILLATION, ANNOTATED_CIF, STANDARD_ANNOTATIONS_ONLY],
    ids=["RCSB_WITH_METALS", "DISTILLATION", "ANNOTATED_CIF", "STANDARD_ANNOTATIONS_ONLY"],
)
def test_presets_include_disulf_struct_conn(preset):
    """All project presets inherit ``disulf`` alongside ``covale`` and ``metalc``."""
    assert "covale" in preset.add_bond_types_from_struct_conn
    assert "disulf" in preset.add_bond_types_from_struct_conn
    assert "metalc" in preset.add_bond_types_from_struct_conn


@pytest.mark.parametrize("value_order", ["sing", "?"])
def test_rcsb_with_metals_loads_struct_conn_disulf(tmp_path, value_order):
    """Standard mmCIF ``_struct_conn.conn_type_id = disulf`` loads as a single bond."""
    cif_path = _write_cif_with_disulf_conn_type(tmp_path, value_order)

    parsed = parse(cif_path, config=RCSB_WITH_METALS.replace(build_assembly=None))["asym_unit"][0]
    sg_bonds = _find_sg_sg_bonds(parsed)
    assert len(sg_bonds) == 1
    assert int(sg_bonds[0, 2]) == int(struc.BondType.SINGLE)

    loaded = load_condition_spec_inputs([cif_path])
    assert len(_find_sg_sg_bonds(loaded)) == 1


def test_disulf_loaded_structure_flows_through_bond_features_and_af3_validation(tmp_path):
    """A ``disulf`` bond is visible to pair-track features and survives AF3 bond validation."""
    cif_path = _write_cif_with_disulf_conn_type(tmp_path, "sing")
    aa = load_condition_spec_inputs([cif_path])

    # Pair-track bond features see the disulfide crosslink without assigning backbone ordering.
    aa.set_annotation("atomize", ~np.isin(aa.res_name, list(STANDARD_AA)))
    aa.set_annotation("insertion_source_idx", np.full(aa.array_length(), -1, dtype=np.int32))
    feats = compute_token_bond_features(aa)
    starts = get_token_starts(aa)
    cys_tokens = np.flatnonzero(aa.res_name[starts] == "CYS")
    assert len(cys_tokens) == 2
    t0, t1 = int(cys_tokens[0]), int(cys_tokens[1])
    assert feats["token_bond_path_length"][t0, t1] == 1
    assert feats["bond_mask"][t0, t1]
    assert feats["canonical_polymer_ordering"][t0, t1] == 0

    # AF3/OF3 output omits the disulfide _struct_conn; validator must still accept the refold.
    af3 = aa.copy()
    bonds = af3.bonds.as_array()
    is_disulf = (
        (af3.res_name[bonds[:, 0]] == "CYS")
        & (af3.atom_name[bonds[:, 0]] == "SG")
        & (af3.res_name[bonds[:, 1]] == "CYS")
        & (af3.atom_name[bonds[:, 1]] == "SG")
    )
    af3.bonds = struc.BondList(af3.array_length(), bonds[~is_disulf])
    AF3Oracle._validate_inter_residue_bonds(aa, af3)
