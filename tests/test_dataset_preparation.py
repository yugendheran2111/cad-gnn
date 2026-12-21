"""Stage 07: quality policy, splitting, normalisation, class weights and data interface."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cad_gnn.alignment.store import AlignmentStore
from cad_gnn.cad.topology import extract_topology
from cad_gnn.datasets.class_weights import class_weight_report, class_weights
from cad_gnn.datasets.fusion_gallery import load_train_test
from cad_gnn.datasets.normalization import (
    FeatureNormalizer,
    NormalizerMismatchError,
    column_treatment,
)
from cad_gnn.datasets.quality import (
    InclusionPolicy,
    apply_policy,
    area_audit,
    collect_quality,
    exclusion_summary,
    is_strict,
)
from cad_gnn.datasets.splitting import (
    ManifestError,
    PartStats,
    build_groups,
    design_id,
    geometry_fingerprints,
    ids_fingerprint,
    read_manifest,
    stratified_group_split,
    write_manifest,
)
from cad_gnn.datasets.training_data import (
    DataSettings,
    TestSplitAccessError,
    build_dataset,
    build_loader,
    split_part_ids,
)
from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.extract import extract_features
from cad_gnn.features.schema import SCHEMA
from cad_gnn.features.store import FeatureStore
from cad_gnn.graph.build import bundle_to_data
from cad_gnn.graph.presets import GRAPH_PRESETS
from cad_gnn.utils.config import PROJECT_ROOT, load_config
from tests.test_features import block_with_hole, box, cylinder, split_cylinder_face

NUM_CLASSES = 8
SHAPES = {"10_aa_0": box, "10_aa_1": cylinder, "11_bb_0": block_with_hole,
          "12_cc_0": split_cylinder_face, "13_dd_0": lambda: box(3.0),
          "14_ee_0": lambda: cylinder(2.0, 1.0)}


def _bundle(pid: str, shape_fn) -> FeatureBundle:  # noqa: ANN001
    b = extract_features(extract_topology(shape_fn(), pid))
    b.part_id = pid
    return b


def _label_blob(n: int, seed: int) -> tuple[bytes, np.ndarray]:
    y = np.random.default_rng(seed).integers(0, NUM_CLASSES, n)
    buf = io.BytesIO()
    np.savez_compressed(buf, fusion_face_id=np.arange(n, dtype=np.int32),
                        labels=y.astype(np.int16))
    return buf.getvalue(), y


@pytest.fixture(scope="module")
def bundles() -> dict[str, FeatureBundle]:
    return {pid: _bundle(pid, fn) for pid, fn in SHAPES.items()}


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory, bundles: dict) -> dict:
    root = tmp_path_factory.mktemp("stage07")
    fs = FeatureStore(root / "f.sqlite")
    al = AlignmentStore(root / "a.sqlite")
    spec = {  # part -> (alignment status, split, flags, brepcheck_valid)
        "10_aa_0": ("verified_identity", "train", "", True),
        "10_aa_1": ("verified_permutation", "train", "geometry_deviation:2", True),
        "11_bb_0": ("verified_identity", "train", "", True),
        "12_cc_0": ("geometry_mismatch", "train", "", False),   # two reasons
        "13_dd_0": ("verified_identity", "test", "", True),
        "14_ee_0": ("verified_identity", "train", "", False),   # brepcheck invalid
    }
    labels = {}
    for i, (pid, b) in enumerate(bundles.items()):
        st, sp, flags, valid = spec[pid]
        fs.put({"part_id": pid, "status": "ok", "num_faces": b.num_faces,
                "brepcheck_valid": valid, "zero_area_faces": 0, "num_shells": 1},
               b.to_bytes())
        blob, y = _label_blob(b.num_faces, i)
        verified = st.startswith("verified")
        al.put({"part_id": pid, "status": st, "split": sp, "flags": flags},
               blob if verified else None)
        labels[pid] = y
    fs.commit()
    fs.close()
    al.commit()
    al.close()
    return {"root": root, "f": root / "f.sqlite", "a": root / "a.sqlite",
            "labels": labels}


# ----------------------------------------------------------------------- quality policy
def test_inclusion_policy_reasons_and_strict_subset(stores: dict) -> None:
    parts = collect_quality(stores["f"], stores["a"])
    pol = InclusionPolicy()
    apply_policy(parts, pol)
    assert sorted(p for p, q in parts.items() if q.eligible) == \
        ["10_aa_0", "10_aa_1", "11_bb_0", "13_dd_0"]
    assert parts["12_cc_0"].reasons == ["quarantined", "brepcheck_invalid"]
    assert parts["12_cc_0"].primary_reason == "quarantined"
    assert parts["14_ee_0"].reasons == ["brepcheck_invalid"]
    s = exclusion_summary(parts)
    assert s["excluded_parts"] == 2 and s["parts_with_multiple_reasons"] == 1
    assert s["reason_counts_overlapping"] == {"quarantined": 1, "brepcheck_invalid": 2}
    assert sum(s["primary_reason_counts"].values()) == 2       # no double counting
    # flagged verified parts are retained, but not in the strict subset
    assert parts["10_aa_1"].eligible and not is_strict(parts["10_aa_1"], pol)
    assert is_strict(parts["10_aa_0"], pol)
    # switches are honoured
    apply_policy(parts, InclusionPolicy(exclude_brepcheck_invalid=False))
    assert parts["14_ee_0"].eligible and not parts["12_cc_0"].eligible


def test_area_audit_separates_zero_and_negative_area(bundles: dict) -> None:
    b = bundles["10_aa_0"]
    col = SCHEMA.node_diagnostics.index("area_mm2")
    diag = b.node_diagnostics.copy()
    diag[0, col], diag[1, col] = 0.0, -2.0
    mod = FeatureBundle(**{**vars(b), "node_diagnostics": diag})
    assert area_audit(mod) == (1, 1)
    assert area_audit(b) == (0, 0)


# ----------------------------------------------------------------------- grouping / split
def test_fingerprints_ignore_pose_but_not_size(bundles: dict) -> None:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

    t = gp_Trsf()
    t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 1, 0)), 0.7)
    t2 = gp_Trsf()
    t2.SetTranslation(gp_Vec(5, -3, 2))
    moved = BRepBuilderAPI_Transform(
        BRepBuilderAPI_Transform(block_with_hole(), t).Shape(), t2).Shape()
    a = geometry_fingerprints(bundles["11_bb_0"])
    b = geometry_fingerprints(_bundle("x", lambda: moved))
    assert a == b
    big, small = geometry_fingerprints(bundles["13_dd_0"]), geometry_fingerprints(
        bundles["10_aa_0"])
    assert big[0] != small[0] and big[1] == small[1]   # scaled cube: same shape only


def test_groups_union_design_and_duplicates() -> None:
    ids = ["1_a_0", "1_a_1", "2_b_0", "3_c_0", "4_d_0"]
    design = {p: design_id(p) for p in ids}
    fp = {"1_a_0": "x", "1_a_1": "y", "2_b_0": "y", "3_c_0": "z", "4_d_0": "w"}
    g = build_groups(ids, {"design": design, "fp": fp})
    assert g == {"1_a_0": ["1_a_0", "1_a_1", "2_b_0"], "3_c_0": ["3_c_0"],
                 "4_d_0": ["4_d_0"]}
    assert build_groups(list(reversed(ids)), {"design": design, "fp": fp}) == g


def _synthetic_pool(n: int = 400, seed: int = 0) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    groups, stats = {}, {}
    for i in range(n):
        members = [f"{i}_g_{k}" for k in range(rng.integers(1, 4))]
        groups[members[0]] = members
        for p in members:
            c = rng.multinomial(rng.integers(3, 30), [.5, .15, .12, .03, .1, .04, .055, .005])
            stats[p] = PartStats(int(c.sum()), c.astype(np.int64))
    return groups, stats


def test_stratified_group_split_deterministic_and_balanced() -> None:
    groups, stats = _synthetic_pool()
    tr, va = stratified_group_split(groups, stats, 0.1, seed=42)
    assert (tr, va) == stratified_group_split(groups, stats, 0.1, seed=42)
    assert not set(tr) & set(va) and sorted(tr + va) == sorted(stats)
    where = {p: "t" for p in tr} | {p: "v" for p in va}
    assert all(len({where[p] for p in m}) == 1 for m in groups.values())
    assert abs(len(va) / len(stats) - 0.1) < 0.02
    tot = sum(stats[p].class_faces for p in stats)
    vfaces = sum(stats[p].class_faces for p in va)
    assert abs(vfaces.sum() / tot.sum() - 0.1) < 0.02
    for c in range(NUM_CLASSES):  # every class present in both splits
        assert any(stats[p].class_faces[c] for p in tr)
        assert any(stats[p].class_faces[c] for p in va)
    assert stratified_group_split(groups, stats, 0.1, seed=7) != (tr, va)


def test_manifest_immutable_and_tamper_evident(tmp_path: Path) -> None:
    p = tmp_path / "train.json"
    doc = write_manifest(p, "train", ["b", "a"], {"seed": 42})
    assert doc["part_ids"] == ["a", "b"] and doc["fingerprint"] == ids_fingerprint(["a", "b"])
    write_manifest(p, "train", ["a", "b"], {"seed": 42})              # same: ok
    with pytest.raises(ManifestError):
        write_manifest(p, "train", ["a", "c"], {"seed": 42})
    with pytest.raises(ManifestError):
        write_manifest(tmp_path / "d.json", "x", ["a", "a"], {})
    d = json.loads(p.read_text())
    d["part_ids"].append("zz")
    p.write_text(json.dumps(d))
    with pytest.raises(ManifestError):
        read_manifest(p)


# ----------------------------------------------------------------------- normalisation
def test_column_treatment_from_schema() -> None:
    modes = {s.name: column_treatment(s)[0] for s in SCHEMA.node + SCHEMA.edge}
    for name in ("surf_plane", "curvature_valid", "normal_x", "normal_valid", "centroid_x",
                 "curve_line", "sin_angle", "cos_angle", "convexity_convex", "tangent",
                 "dihedral_valid", "closed_loop"):
        assert modes[name] == "identity", name
    for name in ("area_fraction", "area_over_diag2", "curv_min_scaled", "log_num_edges",
                 "angle_variation", "length_over_diag", "log_parallel_edges"):
        assert modes[name] == "zscore", name


def test_normalizer_train_only_masks_and_roundtrip(bundles: dict, tmp_path: Path) -> None:
    train = [bundles[p] for p in ("10_aa_0", "10_aa_1", "11_bb_0")]
    norm = FeatureNormalizer.fit(train, "fp")
    # statistics are a function of the training bundles only
    assert norm == FeatureNormalizer.fit(list(train), "fp")
    x = np.concatenate([b.node_features for b in train]).astype(np.float64)
    i = SCHEMA.node_names.index("area_fraction")
    assert norm.node[i].mean == pytest.approx(x[:, i].mean())
    assert norm.node[i].std == pytest.approx(x[:, i].std())
    # a held-out graph with an invalid entry: neutral replacement, masks unchanged
    raw = bundle_to_data(bundles["13_dd_0"])
    raw_x = raw.x.clone()
    raw.x_valid[0, i] = False
    out = norm.transform(raw)
    assert torch.equal(raw.x, raw_x)                                   # input untouched
    assert out.x[0, i] == 0 and torch.isfinite(out.x).all()
    assert torch.equal(out.x_valid, raw.x_valid)
    ident = [k for k, c in enumerate(norm.node) if c.mode == "identity"]
    keep = raw.x_valid[:, ident]
    assert torch.equal(out.x[:, ident][keep], raw.x[:, ident][keep])  # one-hots/flags
    eident = [k for k, c in enumerate(norm.edge) if c.mode == "identity"]
    assert torch.equal(out.edge_attr[:, eident], raw.edge_attr[:, eident])
    # constant columns get std 1
    assert all(c.std == 1.0 for c in norm.node + norm.edge if c.constant)
    # save / reload identical; wrong training split rejected
    norm.save(tmp_path / "n.json")
    back = FeatureNormalizer.load(tmp_path / "n.json", train_fingerprint="fp")
    assert back == norm
    assert torch.equal(back.transform(raw).x, out.x)
    with pytest.raises(NormalizerMismatchError):
        FeatureNormalizer.load(tmp_path / "n.json", train_fingerprint="other")


# ----------------------------------------------------------------------- class weights
def test_class_weights() -> None:
    c = [100, 25, 0, 4]
    assert class_weights(c, "uniform").tolist() == [1.0, 1.0, 0.0, 1.0]
    inv = class_weights(c, "inverse")
    assert inv[2] == 0 and inv[[0, 1, 3]].mean() == pytest.approx(1)
    assert inv[3] / inv[0] == pytest.approx(25)
    sq = class_weights(c, "inverse_sqrt")
    assert sq[3] / sq[0] == pytest.approx(5) and sq[[0, 1, 3]].mean() == pytest.approx(1)
    rep = class_weight_report(c, list("abcd"))
    assert rep["missing_classes"] == ["c"] and rep["recommended"] == "inverse_sqrt"
    with pytest.raises(ValueError):
        class_weights(c, "focal")


# ----------------------------------------------------------------------- data interface
@pytest.fixture(scope="module")
def settings(stores: dict, bundles: dict) -> DataSettings:
    root = stores["root"]
    sd = root / "splits"
    for name, ids in {"train": ["10_aa_0", "11_bb_0"], "val": ["10_aa_1"],
                      "test": ["13_dd_0"], "strict_quality": ["10_aa_0", "11_bb_0",
                                                              "13_dd_0"]}.items():
        write_manifest(sd / f"{name}.json", name, ids, {})
    fp = read_manifest(sd / "train.json")["fingerprint"]
    FeatureNormalizer.fit([bundles["10_aa_0"], bundles["11_bb_0"]], fp).save(root / "n.json")
    return DataSettings(feature_store=stores["f"], alignment_store=stores["a"],
                        split_dir=sd, statistics=root / "n.json", batch_size=2,
                        in_memory=True)


def test_test_split_requires_explicit_access(settings: DataSettings) -> None:
    with pytest.raises(TestSplitAccessError):
        split_part_ids("test", settings.split_dir)
    with pytest.raises(TestSplitAccessError):
        build_dataset("test", settings)
    assert split_part_ids("test", settings.split_dir, allow_test=True) == ["13_dd_0"]
    assert split_part_ids("val", settings.split_dir, subset="strict_quality") == []


@pytest.mark.parametrize("preset", sorted(GRAPH_PRESETS))
def test_batching_every_preset_and_identical_membership(settings: DataSettings,
                                                        stores: dict, preset: str) -> None:
    ds = build_dataset("train", settings, preset=preset)
    mlp = build_dataset("train", settings, preset="face_only")
    assert ds.part_ids == mlp.part_ids                     # same graphs for MLP and GNN
    n_dim, e_dim = GRAPH_PRESETS[preset].dims()
    batch = next(iter(build_loader(ds, settings)))
    assert batch.x.shape[1] == n_dim and torch.isfinite(batch.x).all()
    assert (batch.edge_attr.shape[1] == e_dim) if e_dim else "edge_attr" not in batch
    assert batch.y.dtype == torch.long and batch.y.shape[0] == batch.num_nodes
    for g in range(batch.num_graphs):
        sub = batch.get_example(g)
        assert sub.y.tolist() == stores["labels"][sub.part_id].tolist()
        assert sub.face_id.tolist() == list(range(sub.num_nodes))
        assert sub.fusion_face_id.tolist() == list(range(sub.num_nodes))


def test_loader_shuffles_train_only_and_is_seeded(settings: DataSettings) -> None:
    tr = build_dataset("train", settings)
    assert build_loader(tr, settings).sampler.__class__.__name__ == "RandomSampler"
    va = build_dataset("val", settings)
    assert build_loader(va, settings).sampler.__class__.__name__ == "SequentialSampler"

    def order() -> list[str]:
        return [p for b in build_loader(tr, settings, batch_size=1) for p in b.part_id]
    assert order() == order()


def test_raw_store_unchanged_by_normalised_loading(settings: DataSettings,
                                                   stores: dict) -> None:
    before = stores["f"].read_bytes()
    ds = build_dataset("train", settings)
    for i in range(len(ds)):
        ds.get(i)
    raw = ds.bundle("10_aa_0")
    assert stores["f"].read_bytes() == before
    d = ds.get_by_part_id("10_aa_0")
    assert not torch.equal(d.x, torch.from_numpy(raw.node_features))  # normalised copy
    assert torch.equal(d.x_valid, torch.from_numpy(raw.node_valid))


# ----------------------------------------------------------------------- frozen real splits
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"


@pytest.mark.skipif(not (SPLIT_DIR / "train.json").exists(),
                    reason="Stage 07 manifests not generated")
def test_frozen_project_splits() -> None:
    m = {s: read_manifest(SPLIT_DIR / f"{s}.json") for s in
         ("train", "val", "test", "excluded", "strict_quality")}
    ids = {s: set(d["part_ids"]) for s, d in m.items()}
    assert not ids["train"] & ids["val"] and not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    used = ids["train"] | ids["val"] | ids["test"]
    assert not used & ids["excluded"] and ids["strict_quality"] <= used
    official = load_train_test(PROJECT_ROOT / "data/raw/s2.0.1/train_test.json")
    test_official = set(official["test"])
    assert ids["test"] == test_official - ids["excluded"]
    assert not (ids["train"] | ids["val"]) & test_official
    for d in m["excluded"]["details"]:
        assert d["reasons"]
    cfg = load_config()
    stats = PROJECT_ROOT / cfg["preprocessing"]["statistics"]
    FeatureNormalizer.load(stats, train_fingerprint=m["train"]["fingerprint"])
