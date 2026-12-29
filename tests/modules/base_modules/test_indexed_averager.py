from __future__ import annotations

import warnings
from decimal import Decimal

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from modacor import ureg
from modacor.dataclasses.basedata import BaseData
from modacor.dataclasses.databundle import DataBundle
from modacor.dataclasses.process_step import ProcessStepDependencies
from modacor.dataclasses.processing_data import ProcessingData
from modacor.io.io_sources import IoSources
from modacor.modules import IndexedAverager


def _bundle(
    *,
    signal=(1.0, 2.0, 3.0, 4.0),
    q=(10.0, 20.0, 30.0, 40.0),
    indices=(0, 0, 1, 1),
    weights=1.0,
) -> DataBundle:
    return DataBundle(
        {
            "signal": BaseData(
                np.asarray(signal, dtype=float),
                ureg.count,
                weights=np.asarray(weights, dtype=float),
                rank_of_data=1,
            ),
            "Q": BaseData(np.asarray(q, dtype=float), ureg.Unit("1/nm"), rank_of_data=1),
            "bin_index": BaseData(np.asarray(indices), ureg.dimensionless, rank_of_data=1),
        }
    )


def _run(bundle: DataBundle, **configuration) -> tuple[ProcessingData, DataBundle]:
    processing_data = ProcessingData()
    processing_data["curve"] = bundle
    step = IndexedAverager(io_sources=IoSources())
    step.modify_config_by_dict({"with_processing_keys": ["curve"], **configuration})
    step.execute(processing_data)
    destination = configuration.get("output_processing_key") or "curve"
    return processing_data, processing_data[destination]


def test_indexed_averager_uses_indices_only_for_membership_and_measures_axis() -> None:
    bundle = _bundle(weights=[1.0, 3.0, 1.0, 1.0])

    _, result = _run(bundle, stats_keys=["signal", "Q"])

    assert_allclose(result["signal"].signal, [1.75, 3.5])
    assert_allclose(result["Q"].signal, [17.5, 35.0])
    assert result["signal"].axes == [result["Q"]]
    assert_array_equal(result["bin_id"].signal, [0, 1])
    assert_allclose(result["sum_weights"].signal, [4.0, 2.0])


def test_indexed_averager_applies_mask_after_indexing() -> None:
    bundle = _bundle()
    bundle["mask"] = BaseData(np.array([False, True, False, False]), ureg.dimensionless, rank_of_data=1)

    _, result = _run(bundle, mask_key="mask")

    assert_allclose(result["signal"].signal, [1.0, 3.5])
    assert_allclose(result["Q"].signal, [10.0, 35.0])
    assert_allclose(result["bin_count"].signal, [1.0, 2.0])


def test_indexed_averager_omits_empty_and_zero_weight_bins_but_retains_ids() -> None:
    bundle = _bundle(
        signal=[1.0, 2.0, 3.0, 4.0],
        q=[10.0, 20.0, 30.0, 40.0],
        indices=[2, 2, 5, 7],
        weights=[1.0, 1.0, 2.0, 0.0],
    )

    _, result = _run(bundle)

    assert_array_equal(result["bin_id"].signal, [2, 5])
    assert_allclose(result["signal"].signal, [1.5, 3.0])
    assert_allclose(result["Q"].signal, [15.0, 30.0])


def test_indexed_averager_propagates_named_uncertainties_and_scatter() -> None:
    bundle = _bundle()
    bundle["signal"].uncertainties = {"counting": np.array([0.1, 0.1, 0.2, 0.2])}
    bundle["Q"].uncertainties = {"calibration": np.array([0.5, 0.5, 1.0, 1.0])}

    _, result = _run(bundle, stats_keys=["signal", "Q"])

    assert_allclose(result["signal"].uncertainties["counting"], [0.1 / np.sqrt(2), 0.2 / np.sqrt(2)])
    assert_allclose(result["Q"].uncertainties["calibration"], [0.5 / np.sqrt(2), 1.0 / np.sqrt(2)])
    assert_allclose(result["signal"].uncertainties["STD"], [0.5, 0.5])
    assert_allclose(result["signal"].uncertainties["SEM"], [np.sqrt(0.125), np.sqrt(0.125)])
    assert_allclose(result["Q"].uncertainties["STD"], [5.0, 5.0])


def test_indexed_averager_uses_user_selected_uncertainty_for_weights() -> None:
    bundle = _bundle()
    bundle["signal"].uncertainties = {"fit": np.array([1.0, 2.0, 1.0, 1.0])}

    _, result = _run(
        bundle,
        use_value_weights=False,
        use_value_uncertainty_weights=True,
        uncertainty_weight_key="fit",
    )

    assert_allclose(result["signal"].signal, [1.2, 3.5])
    assert_allclose(result["Q"].signal, [12.0, 35.0])


def test_indexed_averager_broadcasts_static_index_axis_and_mask() -> None:
    bundle = DataBundle(
        {
            "intensity": BaseData(
                np.array([[1.0, 2.0], [3.0, 4.0]]),
                ureg.count,
                rank_of_data=1,
            ),
            "angle": BaseData(np.array([10.0, 20.0]), ureg.degree, rank_of_data=1),
            "groups": BaseData(np.array([0, 1]), ureg.dimensionless, rank_of_data=1),
            "excluded": BaseData(np.array([False, True]), ureg.dimensionless, rank_of_data=1),
        }
    )

    _, result = _run(
        bundle,
        value_key="intensity",
        index_key="groups",
        axis_key="angle",
        mask_key="excluded",
        bin_id_key="group_id",
    )

    assert_array_equal(result["group_id"].signal, [0])
    assert_allclose(result["intensity"].signal, [2.0])
    assert_allclose(result["angle"].signal, [10.0])


def test_indexed_averager_can_reduce_without_a_measured_axis() -> None:
    bundle = _bundle()

    _, result = _run(bundle, axis_key=None)

    assert "Q" in result  # retained by in-place operation but not read or replaced
    assert result["signal"].axes == [result["bin_id"]]
    assert_allclose(result["Q"].signal, [10.0, 20.0, 30.0, 40.0])


def test_indexed_averager_distinct_output_contains_only_reduced_data() -> None:
    bundle = _bundle()
    source_signal = bundle["signal"]

    processing_data, result = _run(bundle, output_processing_key="averaged")

    assert processing_data["curve"]["signal"] is source_signal
    assert set(result) == {
        "signal",
        "Q",
        "bin_id",
        "bin_count",
        "positive_weight_count",
        "sum_weights",
        "effective_sample_size",
    }


def test_indexed_averager_dependency_contract_has_no_edge_dependency() -> None:
    step = IndexedAverager(io_sources=IoSources())
    step.modify_config_by_dict(
        {
            "with_processing_keys": ["sample"],
            "value_key": "intensity",
            "index_key": "groups",
            "axis_key": "angle",
            "mask_key": "excluded",
            "bin_id_key": "group_id",
        }
    )

    assert step.dependency_contract() == ProcessStepDependencies(
        processing_reads={"sample.intensity", "sample.groups", "sample.angle", "sample.excluded"},
        processing_writes={
            "sample.intensity",
            "sample.angle",
            "sample.group_id",
            "sample.bin_count",
            "sample.positive_weight_count",
            "sample.sum_weights",
            "sample.effective_sample_size",
        },
    )


def test_indexed_averager_rejects_non_integer_group_indices() -> None:
    bundle = _bundle(indices=[0.0, 0.5, 1.0, 1.0])

    with pytest.raises(ValueError, match="must be integers"):
        _run(bundle)


@pytest.mark.parametrize("configuration", [{}, {"mask_key": None}])
def test_indexed_averager_without_mask_key_ignores_present_masks(configuration):
    bundle = _bundle()
    for key in ("mask", "Mask"):
        bundle[key] = BaseData(np.ones(4, dtype=bool), ureg.dimensionless, rank_of_data=1)
    _, result = _run(bundle, **configuration)
    assert_allclose(result["signal"].signal, [1.5, 3.5])


def test_indexed_averager_missing_configured_mask_names_key_and_bundle():
    with pytest.raises(KeyError, match="excluded.*curve"):
        _run(_bundle(), mask_key="excluded")


def test_indexed_averager_no_mask_dependency_by_default():
    step = IndexedAverager(io_sources=IoSources(), configuration={"with_processing_keys": ["curve"]})
    assert step.configuration["mask_key"] is None
    contract = step.dependency_contract()
    assert contract.source_refs == frozenset()
    assert contract.processing_reads == {"curve.signal", "curve.Q", "curve.bin_index"}
    assert contract.processing_writes == {
        "curve.signal",
        "curve.Q",
        "curve.bin_id",
        "curve.bin_count",
        "curve.positive_weight_count",
        "curve.sum_weights",
        "curve.effective_sample_size",
    }


def test_stage0_batch_legacy_fold_uses_same_global_for_sem_and_std(caplog):
    bundle = _bundle()
    bundle["signal"].uncertainties = {"propagate_to_all": np.full(4, 2.0)}
    original = bundle["signal"].uncertainties
    with caplog.at_level("INFO"):
        _, result = _run(bundle, stats_keys=["signal"])
    uncertainty = result["signal"].uncertainties
    assert set(uncertainty) == {"SEM", "STD"}
    assert_allclose(uncertainty["SEM"], np.hypot(np.sqrt(0.125), np.sqrt(2)))
    assert_allclose(uncertainty["STD"], np.hypot(0.5, np.sqrt(2)))
    assert set(original) == {"propagate_to_all"}
    records = [r for r in caplog.records if "legacy fold" in r.message]
    assert len(records) == 1
    assert "SEM" in records[0].message and "STD" in records[0].message


@pytest.mark.parametrize(
    "index_map",
    [
        np.array([0, 0, 2**53, 1], dtype=np.int64),
        np.array([0, 0, 2**53, 1], dtype=np.uint64),
        np.array([0, 0, 2**64 - 1, 1], dtype=np.uint64),
        np.array([0.0, 0.0, 2.0**53, 1.0]),
        np.array([0.0, np.nan, 1e300, 1.0]),
        np.array([0, 0, 2**53, 2**53 + 1], dtype=object),
        np.array(["0", "0", "9007199254740993", "1"]),
        np.array(["0", "0", "1e309", "1"]),
        np.array([0, 0, Decimal("1e309"), 1], dtype=object),
    ],
)
def test_bin_ids_from_2_to_the_53_raise_before_conversion(index_map):
    with pytest.raises(ValueError, match=r"2\*\*53"):
        IndexedAverager(configuration={"axis_key": None})._reduce_bundle(_bundle(indices=index_map))


@pytest.mark.parametrize("dtype", [np.int64, np.uint64, np.float64])
def test_bin_id_just_below_2_to_the_53_still_works(dtype):
    index_map = np.array([0, 0, 2**53 - 1, 2**53 - 1], dtype=dtype)
    result = IndexedAverager(configuration={"axis_key": None})._reduce_bundle(_bundle(indices=index_map))
    assert_array_equal(result["bin_id"].signal, [0, 2**53 - 1])
    assert_allclose(result["signal"].signal, [1.5, 3.5])


def test_non_finite_and_infinite_float_ids_are_left_out():
    index_map = np.array([0.0, np.inf, -np.inf, np.nan])
    result = IndexedAverager(configuration={"axis_key": None})._reduce_bundle(_bundle(indices=index_map))
    assert_array_equal(result["bin_id"].signal, [0])
    assert_allclose(result["signal"].signal, [1.0])


def test_complex_index_map_is_converted_once():
    index_map = np.array([0, 0, 1, 1], dtype=complex)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = IndexedAverager(configuration={"axis_key": None})._reduce_bundle(_bundle(indices=index_map))
    assert len([w for w in caught if issubclass(w.category, np.exceptions.ComplexWarning)]) == 1
    assert_array_equal(result["bin_id"].signal, [0, 1])


def test_integer_and_float_index_maps_give_identical_results():
    integer = IndexedAverager(configuration={})._reduce_bundle(_bundle(indices=np.array([1, -1, 1, 4])))
    floating = IndexedAverager(configuration={})._reduce_bundle(_bundle(indices=np.array([1.0, -1.0, 1.0, 4.0])))
    for key in ("signal", "Q", "bin_id", "bin_count", "sum_weights"):
        assert_array_equal(integer[key].signal, floating[key].signal)


def test_size_one_uncertainty_matches_its_broadcast_and_rejects_extra_dimensions():
    def reduce(uncertainty):
        bundle = _bundle(weights=(1.0, 2.0, 1.0, 3.0))
        bundle["signal"].uncertainties["shared"] = uncertainty
        return IndexedAverager(configuration={})._reduce_bundle(bundle)["signal"].uncertainties["shared"]

    assert_allclose(reduce(np.array([0.3])), reduce(np.full(4, 0.3)), rtol=1e-13, atol=0)
    assert_allclose(reduce(np.array(0.3)), reduce(np.full(4, 0.3)), rtol=1e-13, atol=0)
    with pytest.raises(ValueError, match="cannot broadcast"):
        reduce(np.full((1, 1), 0.3))


def test_low_precision_float_index_map_needs_no_warning():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = IndexedAverager(configuration={"axis_key": None})._reduce_bundle(
            _bundle(indices=np.array([0, 0, 1, 1], dtype=np.float16))
        )
    assert_array_equal(result["bin_id"].signal, [0, 1])
