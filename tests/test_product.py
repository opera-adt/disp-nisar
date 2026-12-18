import shutil
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from disp_nisar import product
from disp_nisar._utils import fast_round_mantissa
from disp_nisar.ionosphere.options import IonosphereOptions
from disp_nisar.pge_runconfig import RunConfig

TEST_DATA_DIR = Path(__file__).parent / "data"
TEST_GSLC_FILE = (
    TEST_DATA_DIR
    / "NISAR_L2_GSLC_NI_F150_20060630T061920Z_20240504T181714Z_NI_HH_v0.1.h5"  # noqa: E501
)

TEST_OUTPUT_CGSLC_FILE = TEST_DATA_DIR / "compressed_20060630_20230101_20230113.tif"


# Shapely runtime warning
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_create_output_product(
    tmp_path,
    test_data_dir,
    scratch_dir,
):
    # Get the test run scratch directory
    # $ ls scratch/forward/
    # interferograms  log_sas.log  t042_088905_iw1  t042_088906_iw1  unwrapped
    # $ ls scratch/forward/unwrapped/
    # 20221119_20221213.unw.conncomp  20221119_20221213.unw.conncomp.hdr  ...
    unw_dir = scratch_dir / "forward/unwrapped"
    unw_filename = unw_dir / "20221119_20221213.unw.tif"
    conncomp_filename = unw_dir / "20221119_20221213.unw.conncomp"

    ifg_dir = scratch_dir / "forward/interferograms/stitched"
    tcorr_filename = ifg_dir / "tcorr.tif"
    ps_mask_filename = ifg_dir / "ps_mask_looked.tif"
    ifg_corr_filename = ifg_dir / "20221119_20221213.cor"

    gslc_files = sorted(
        (test_data_dir / "delivery_data_small/input_slcs").glob("t*.h5")
    )
    assert len(gslc_files) > 0

    output_name = tmp_path / "20221119_20221213.nc"

    pge_runconfig = RunConfig.from_yaml(
        test_data_dir / "delivery_data_small/config_files/runconfig_forward.yaml"
    )

    product.create_output_product(
        unw_filename=unw_filename,
        conncomp_filename=conncomp_filename,
        tcorr_filename=tcorr_filename,
        ifg_corr_filename=ifg_corr_filename,
        output_name=output_name,
        corrections={},
        ps_mask_filename=ps_mask_filename,
        pge_runconfig=pge_runconfig,
        cslc_files=gslc_files,
    )


def test_create_compressed_slc(tmp_path):
    # NISAR_L2_GSLC_NI_F150_20221228T161651Z_20240504T181714Z_NI_HH_v0.1.h5
    # compressed_20221228_20230101_20230113.tif
    date_str = "20060630_20230101_20230113"
    processed_cgslc_file = TEST_OUTPUT_CGSLC_FILE
    comp_slc_dict = {"": [processed_cgslc_file]}

    product.create_compressed_products(
        comp_slc_dict, cslc_file_list=[TEST_GSLC_FILE], output_dir=tmp_path
    )

    expected_name = tmp_path / product.COMPRESSED_SLC_TEMPLATE.format(date_str=date_str)
    assert expected_name.exists()
    # Check product structure
    with h5py.File(expected_name) as hf:
        assert hf["/science/LSAR/GSLC/grids/frequencyA/HH"].size > 0
        assert "/science/LSAR/GSLC/metadata/orbit" in hf
        assert "/science/LSAR/identification/zeroDopplerStartTime" in hf
        assert (
            "/science/LSAR/GSLC/metadata/sourceData/swaths/frequencyA/centerFrequency"
            in hf
        )
    # assert "/metadata/processing_information/input_burst_metadata/wavelength" in hf


@pytest.mark.parametrize(
    ("gunw_files", "method", "label"),
    [
        (["gunw.h5"], "main_diff", "None"),
        (None, "main_side", "GSLC main-side band (A, B), frequencyA grid"),
        (None, "main_diff", "GSLC main-differential (A, A-B), frequencyB grid"),
    ],
)
def test_ionospheric_correction_label(gunw_files, method, label):
    runconfig = SimpleNamespace(
        dynamic_ancillary_file_group=SimpleNamespace(gunw_files=gunw_files),
        get_ionosphere_options=lambda: IonosphereOptions(method=method),
    )
    assert product._ionospheric_correction_label(runconfig) == label


def test_compressed_slc_has_gslc_layout(tmp_path):
    """Compressed SLCs are readable by the same code that reads real GSLCs."""
    import numpy as np
    from dolphin import io

    from disp_nisar._common import NISAR_DATASET_NAME
    from disp_nisar._ps import run_combine
    from disp_nisar._utils import _frequency_to_wavelength, get_nisar_frame_bbox

    [out] = product.create_compressed_products(
        {"": [TEST_OUTPUT_CGSLC_FILE]},
        cslc_file_list=[TEST_GSLC_FILE],
        output_dir=tmp_path,
    )
    grid = "/science/LSAR/GSLC/grids/frequencyA"
    with h5py.File(out) as hf:
        for name in (
            "HH",
            "amplitude_dispersion",
            "xCoordinates",
            "yCoordinates",
            "xCoordinateSpacing",
            "yCoordinateSpacing",
            "projection",
            "centerFrequency",
        ):
            assert f"{grid}/{name}" in hf, name
        assert (
            int(hf[f"{grid}/projection"][()])
            == hf[f"{grid}/projection"].attrs["epsg_code"]
        )
        # The old COMPASS-style names are gone
        assert "x_coordinates" not in hf[grid]
        assert "data" not in hf

    # Geometry matches the processed raster it was made from
    epsg, bbox = get_nisar_frame_bbox(out)
    assert epsg == io.get_raster_crs(TEST_OUTPUT_CGSLC_FILE).to_epsg()
    left, bottom, right, top = io.get_raster_bounds(TEST_OUTPUT_CGSLC_FILE)
    np.testing.assert_allclose(
        [bbox.left, bbox.bottom, bbox.right, bbox.top],
        [left, bottom, right, top],
    )
    # Wavelength is read from the GSLC-location centerFrequency, copied from the GSLC
    assert _frequency_to_wavelength("frequencyA", out) == _frequency_to_wavelength(
        "frequencyA", TEST_GSLC_FILE
    )

    # And the dispersion/SLC are found where `run_combine` looks for them
    shape = io.get_raster_xysize(TEST_OUTPUT_CGSLC_FILE)[::-1]
    mean = tmp_path / "mean.tif"
    disp = tmp_path / "disp.tif"
    for f in (mean, disp):
        io.write_arr(
            arr=np.ones(shape, dtype="float32"),
            output_name=f,
            like_filename=TEST_OUTPUT_CGSLC_FILE,
        )
    out_disp, out_mean = run_combine(
        mean, disp, [out], num_slc=2, subdataset=NISAR_DATASET_NAME
    )
    assert out_disp.exists() and out_mean.exists()


def test_compressed_slc_stores_both_frequencies(tmp_path):
    """frequencyB is written next to frequencyA, laid out like a GSLC group."""
    import numpy as np
    from dolphin import io

    from disp_nisar._common import gslc_dataset_name
    from disp_nisar._ps import run_combine
    from disp_nisar._utils import _frequency_to_wavelength

    # The test GSLC only has frequencyA: give a copy a frequencyB center frequency
    gslc = tmp_path / TEST_GSLC_FILE.name
    shutil.copy(TEST_GSLC_FILE, gslc)
    with h5py.File(gslc, "a") as hf:
        for path in (
            "/science/LSAR/GSLC/grids/frequencyB/centerFrequency",
            "/science/LSAR/GSLC/metadata/sourceData/swaths/frequencyB/centerFrequency",
        ):
            hf.create_dataset(path, data=1.3e9)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    [out] = product.create_compressed_products(
        {"": [TEST_OUTPUT_CGSLC_FILE]},
        cslc_file_list=[gslc],
        output_dir=out_dir,
        # The test data has one raster; use it for both frequencies
        extra_comp_slc_dicts={"frequencyB": {"": [TEST_OUTPUT_CGSLC_FILE]}},
    )
    names = (
        "HH",
        "amplitude_dispersion",
        "xCoordinates",
        "yCoordinates",
        "xCoordinateSpacing",
        "yCoordinateSpacing",
        "projection",
    )
    with h5py.File(out) as hf:
        for frequency in ("frequencyA", "frequencyB"):
            grid = f"/science/LSAR/GSLC/grids/{frequency}"
            for name in names:
                assert f"{grid}/{name}" in hf, (frequency, name)
        a = hf["/science/LSAR/GSLC/grids/frequencyA"]
        b = hf["/science/LSAR/GSLC/grids/frequencyB"]
        for name in ("HH", "amplitude_dispersion"):
            assert a[name].dtype == b[name].dtype
            assert a[name].shape == b[name].shape
            assert a[name].chunks == b[name].chunks
            assert (
                dict(a[name].attrs.items()).keys() == dict(b[name].attrs.items()).keys()
            )
        # Each group has its own center frequency (and so wavelength), from the GSLC
        assert b["centerFrequency"][()] != a["centerFrequency"][()]
    assert _frequency_to_wavelength("frequencyB", out) == _frequency_to_wavelength(
        "frequencyB", gslc
    )

    # Both are found where dolphin/`run_combine` look for them
    shape = io.get_raster_xysize(TEST_OUTPUT_CGSLC_FILE)[::-1]
    for frequency in ("frequencyA", "frequencyB"):
        mean = tmp_path / f"mean_{frequency}.tif"
        disp = tmp_path / f"disp_{frequency}.tif"
        for f in (mean, disp):
            io.write_arr(
                arr=np.ones(shape, dtype="float32"),
                output_name=f,
                like_filename=TEST_OUTPUT_CGSLC_FILE,
            )
        out_disp, out_mean = run_combine(
            mean,
            disp,
            [out],
            num_slc=2,
            subdataset=gslc_dataset_name(frequency, "HH"),
        )
        assert out_disp.exists() and out_mean.exists()


def test_compressed_slc_frequency_b_keeps_its_own_grid(tmp_path):
    """frequencyA and B have different shapes/spacings; each group follows its own."""
    from osgeo import gdal

    from disp_nisar._utils import get_nisar_frame_bbox

    gdal.UseExceptions()
    # frequencyB: same frame, 4x coarser in x (like a 5 m vs 20 m grid)
    xsize, ysize = __import__("dolphin").io.get_raster_xysize(TEST_OUTPUT_CGSLC_FILE)
    coarse = tmp_path / TEST_OUTPUT_CGSLC_FILE.name
    gdal.Warp(
        str(coarse),
        str(TEST_OUTPUT_CGSLC_FILE),
        width=xsize // 4,
        height=ysize,
        resampleAlg="near",
    )
    gslc = tmp_path / TEST_GSLC_FILE.name
    shutil.copy(TEST_GSLC_FILE, gslc)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    [out] = product.create_compressed_products(
        {"": [TEST_OUTPUT_CGSLC_FILE]},
        cslc_file_list=[gslc],
        output_dir=out_dir,
        extra_comp_slc_dicts={"frequencyB": {"": [coarse]}},
    )
    with h5py.File(out) as hf:
        a = hf["/science/LSAR/GSLC/grids/frequencyA"]
        b = hf["/science/LSAR/GSLC/grids/frequencyB"]
        assert a["HH"].shape == (ysize, xsize)
        assert b["HH"].shape == (ysize, xsize // 4)
        assert b["amplitude_dispersion"].shape == b["HH"].shape
        assert b["xCoordinates"].shape == (xsize // 4,)
        assert b["yCoordinates"].shape == (ysize,)
        assert b["xCoordinateSpacing"][()] == pytest.approx(
            4 * a["xCoordinateSpacing"][()], rel=0.01
        )
        assert b["yCoordinateSpacing"][()] == a["yCoordinateSpacing"][()]
        dx_a = float(a["xCoordinateSpacing"][()])
    # Each frequency's frame bounds agree with its own raster
    _, bbox_a = get_nisar_frame_bbox(out, frequency="frequencyA")
    _, bbox_b = get_nisar_frame_bbox(out, frequency="frequencyB")
    assert bbox_b.left == pytest.approx(bbox_a.left, abs=dx_a * 5)


def _write_two_frequency_gslc(path, grids):
    """Small GSLC with a mask and QFSP mask per frequency.

    `grids`: name -> (ny, nx, dx).
    """
    with h5py.File(path, "w") as hf:
        for name, (ny, nx, dx) in grids.items():
            g = hf.create_group(f"/science/LSAR/GSLC/grids/{name}")
            g["xCoordinates"] = 500000.0 + dx * (np.arange(nx) + 0.5)
            g["yCoordinates"] = 4000000.0 - 5.0 * (np.arange(ny) + 0.5)
            g["xCoordinateSpacing"] = dx
            g["yCoordinateSpacing"] = -5.0
            g["projection"] = np.uint32(32611)
            g["centerFrequency"] = 1.24e9 if name == "frequencyA" else 1.29e9
            mask = np.ones((ny, nx), dtype=np.uint8)
            mask[:, : nx // 4] = 0  # invalid strip, different per frequency
            qfsp = np.ones((ny, nx), dtype=np.uint16)
            qfsp[: ny // 4, :] = 0
            g["mask"] = mask
            g["inputDataExceptionMask"] = qfsp
            g["HH"] = np.ones((ny, nx), dtype=np.complex64)


def _zero_columns(path, ncols):
    """Set the first `ncols` columns of the SLC band of a compressed raster to 0."""
    from osgeo import gdal

    ds = gdal.Open(str(path), gdal.GA_Update)
    band = ds.GetRasterBand(1)
    arr = band.ReadAsArray()
    arr[:, :ncols] = 0
    band.WriteArray(arr)
    ds = None


def _write_compressed_raster(path, ny, nx, dx, value):
    from osgeo import gdal

    gdal.UseExceptions()
    ds = gdal.GetDriverByName("GTiff").Create(str(path), nx, ny, 2, gdal.GDT_CFloat32)
    ds.SetGeoTransform((500000.0, dx, 0.0, 4000000.0, 0.0, -5.0))
    ds.SetProjection("EPSG:32611")
    # Band 1: compressed SLC; band 2: amplitude dispersion
    ds.GetRasterBand(1).WriteArray(np.full((ny, nx), 1 + 1j, dtype=np.complex64))
    ds.GetRasterBand(2).WriteArray(np.full((ny, nx), value, dtype=np.complex64))
    # Like dolphin's compressed SLCs: nodata is 0
    for band in (1, 2):
        ds.GetRasterBand(band).SetNoDataValue(0)
    ds = None
    return path


def test_compressed_slc_frequency_b_stores_amplitude_and_masks(tmp_path):
    """frequencyB gets the same datasets as frequencyA: SLC, dispersion, both masks."""
    from dolphin import io

    from disp_nisar._common import gslc_dataset_name
    from disp_nisar._ps import run_combine

    # At least one 256x256 HDF5 chunk per frequency; B is 4x coarser in x
    grids = {"frequencyA": (256, 1024, 5.0), "frequencyB": (256, 256, 20.0)}
    gslc = tmp_path / (
        "NISAR_L2_PR_GSLC_034_034_A_019_4005_DHDH_A_20260101T130823_"
        "20260101T130858_P05036_N_F_J_001.h5"
    )
    _write_two_frequency_gslc(gslc, grids)
    comp = {}
    for name, (ny, nx, dx), value in (
        ("frequencyA", grids["frequencyA"], 0.25),
        ("frequencyB", grids["frequencyB"], 0.5),
    ):
        folder = tmp_path / name
        folder.mkdir()
        comp[name] = _write_compressed_raster(
            folder / "compressed_20260101_20251201_20260101.tif", ny, nx, dx, value
        )
        _zero_columns(comp[name], nx // 4)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    [out] = product.create_compressed_products(
        {"": [comp["frequencyA"]]},
        cslc_file_list=[gslc],
        output_dir=out_dir,
        extra_comp_slc_dicts={"frequencyB": {"": [comp["frequencyB"]]}},
    )
    with h5py.File(out) as hf:
        for name, (ny, nx, _dx) in grids.items():
            grid = hf[f"/science/LSAR/GSLC/grids/{name}"]
            for dset in (
                "HH",
                "amplitude_dispersion",
                "mask",
                "inputDataExceptionMask",
            ):
                assert grid[dset].shape == (ny, nx), (name, dset)
            # Dispersion values come from this frequency's own raster
            expected = 0.25 if name == "frequencyA" else 0.5
            np.testing.assert_allclose(
                grid["amplitude_dispersion"][:], expected, rtol=1e-2
            )
            # `mask` follows the GSLC encoding, and is the data footprint of this very
            # compressed SLC (here: its left quarter is zero); the QFSP mask is the
            # combined one of the GSLCs
            assert grid["mask"].dtype == np.uint8
            assert grid["mask"][:, : nx // 4].max() == 0
            assert grid["mask"][:, nx // 4 :].min() == 1
            assert grid["inputDataExceptionMask"][: ny // 4, :].max() == 0
            assert grid["inputDataExceptionMask"][ny // 4 :, :].min() == 1

    # The amplitude of each frequency is found where `run_combine` reads it
    for name, (ny, nx, dx) in grids.items():
        mean = tmp_path / f"mean_{name}.tif"
        disp = tmp_path / f"disp_{name}.tif"
        for f in (mean, disp):
            io.write_arr(
                arr=np.ones((ny, nx), dtype="float32"),
                output_name=f,
                like_filename=comp[name],
            )
        out_disp, out_mean = run_combine(
            mean, disp, [out], num_slc=2, subdataset=gslc_dataset_name(name, "HH")
        )
        assert out_disp.exists() and out_mean.exists()


def test_compressed_slc_without_frequency_b_is_unchanged(tmp_path):
    [out] = product.create_compressed_products(
        {"": [TEST_OUTPUT_CGSLC_FILE]},
        cslc_file_list=[TEST_GSLC_FILE],
        output_dir=tmp_path,
    )
    with h5py.File(out) as hf:
        assert list(hf["/science/LSAR/GSLC/grids"]) == ["frequencyA"]


def test_nodata_mask_keeps_exact_zero_pixels():
    """The reference pixel is exactly 0.0 and must not be treated as nodata."""
    import numpy as np

    arr = np.ma.masked_array(
        [[0.0, 1.0], [2.0, 3.0]], mask=[[False, False], [True, False]]
    )
    mask = product.nodata_mask(arr)
    assert mask.tolist() == [[False, False], [True, False]]
    # No mask at all -> nothing is nodata, even where the values are zero
    assert not product.nodata_mask(np.ma.masked_array(np.zeros((2, 2)))).any()


def test_compressed_slc_mask_can_be_combined_in_the_next_run(tmp_path):
    """The stored `mask` is the data footprint, read back like a GSLC mask."""
    import numpy as np
    from dolphin import io
    from osgeo import gdal

    from disp_nisar._masking import combine_gslc_masks, read_gslc_validity_mask

    xsize, ysize = io.get_raster_xysize(TEST_OUTPUT_CGSLC_FILE)
    gt = io.get_raster_gt(TEST_OUTPUT_CGSLC_FILE)
    epsg = io.get_raster_crs(TEST_OUTPUT_CGSLC_FILE).to_epsg()

    # Zero the first rows and columns of a copy of the compressed SLC raster
    comp = tmp_path / TEST_OUTPUT_CGSLC_FILE.name
    shutil.copy(TEST_OUTPUT_CGSLC_FILE, comp)
    ds = gdal.Open(str(comp), gdal.GA_Update)
    band = ds.GetRasterBand(1)
    slc = band.ReadAsArray()
    slc[:5, :] = 0
    slc[:, :7] = 0
    band.WriteArray(slc)
    ds = None
    expected = np.isfinite(slc) & (slc != 0)

    def make_input(name, mask):
        path = tmp_path / name
        with h5py.File(path, "w") as hf:
            g = hf.create_group("science/LSAR/GSLC/grids/frequencyA")
            g["mask"] = mask
            g["xCoordinates"] = gt[0] + gt[1] * (np.arange(xsize) + 0.5)
            g["yCoordinates"] = gt[3] + gt[5] * (np.arange(ysize) + 0.5)
            g["projection"] = np.int32(epsg)
        return path

    # The first input has the date of the compressed SLC, so its metadata is copied
    in1 = make_input(
        "NISAR_L2_GSLC_NI_F150_20060630T061920Z_20240504T181714Z.h5",
        np.ones((ysize, xsize), dtype="uint8"),
    )

    [out] = product.create_compressed_products(
        {"": [comp]}, cslc_file_list=[in1], output_dir=tmp_path
    )
    # Not left behind in the output directory
    assert not list(tmp_path.glob(".mask_*"))

    with h5py.File(out) as hf:
        stored = hf["/science/LSAR/GSLC/grids/frequencyA/mask"][:]
    assert stored.dtype == np.uint8
    np.testing.assert_array_equal(stored >= 1, expected)

    # Read back like a GSLC mask, and combine it with a new acquisition in the next run
    np.testing.assert_array_equal(read_gslc_validity_mask(out).values, expected)
    m3 = np.ones((ysize, xsize), dtype="uint8")
    m3[-1, :] = 0
    in3 = make_input("NISAR_L2_GSLC_NI_F150_20060724T061920Z_20240504T181714Z.h5", m3)
    nxt = combine_gslc_masks([in3, out]).values
    expected_next = expected.copy()
    expected_next[-1, :] = 0
    np.testing.assert_array_equal(nxt, expected_next)


@pytest.mark.parametrize("polarization", ["HH", "VV", "HV"])
def test_identification_polarization_follows_config(tmp_path, polarization):
    """Input and output polarization in the product come from the configured one."""
    import datetime
    from types import SimpleNamespace

    runconfig = SimpleNamespace(
        input_file_group=SimpleNamespace(
            frame_id=150,
            polarization=polarization,
            gslc_file_list=[TEST_GSLC_FILE],
        ),
        product_path_group=SimpleNamespace(product_version="0.1"),
    )
    out = tmp_path / "id.nc"
    t = datetime.datetime(2024, 1, 1)
    product._create_identification_group(
        output_name=out,
        pge_runconfig=runconfig,
        radar_wavelength=0.24,
        reference_orbit_type="precise",
        secondary_orbit_type="precise",
        reference_start_time=t,
        reference_end_time=t,
        secondary_start_time=t,
        secondary_end_time=t,
        footprint_wkt="",
        product_bounds=(0.0, 0.0, 1.0, 1.0),
        num_nodata_pixels=0,
        average_temporal_coherence=0.9,
        processing_start_datetime=t,
    )
    with h5py.File(out) as hf:
        grp = hf[product.IDENTIFICATION_GROUP_NAME]
        for name in ("source_data_polarization", "product_data_polarization"):
            assert grp[name][()].decode() == polarization


def _write_gslc_identification(path, **overrides):
    """Write the GSLC entries that `_read_gslc_source_info` reads."""
    base = "science/LSAR"
    algorithms = "processingInformation/algorithms/softwareVersion"
    values = {
        f"{base}/identification/instrumentName": b"LSAR",
        f"{base}/identification/lookDirection": b"Left",
        f"{base}/identification/orbitPassDirection": b"Ascending",
        f"{base}/identification/trackNumber": np.uint32(34),
        f"{base}/identification/platformName": b"NISAR",
        f"{base}/GSLC/metadata/{algorithms}": b"0.25.21",
        f"{base}/GSLC/metadata/sourceData/{algorithms}": b"0.25.20",
    }
    values.update(overrides)
    with h5py.File(path, "w") as hf:
        for name, val in values.items():
            if val is not None:
                hf[name] = val
    return path


def test_read_gslc_source_info(tmp_path):
    gslc = _write_gslc_identification(tmp_path / "gslc.h5")
    assert product._read_gslc_source_info(gslc) == {
        "instrument_name": "LSAR",
        # Lowercase, as in the product specification
        "look_direction": "left",
        "orbit_pass_direction": "ascending",
        "track_number": 34,
        "relative_orbit_number": 34,
        "platform_id": "NISAR",
        "isce3_version": "0.25.21",
        "nisar_reader_version": "0.25.20",
    }


def test_read_gslc_source_info_skips_missing_fields(tmp_path, caplog):
    gslc = _write_gslc_identification(
        tmp_path / "gslc.h5",
        **{
            "science/LSAR/identification/platformName": None,
            "science/LSAR/identification/trackNumber": None,
        },
    )
    with caplog.at_level("WARNING"):
        info = product._read_gslc_source_info(gslc)
    for missing in ("platform_id", "track_number", "relative_orbit_number"):
        assert missing not in info
    assert info["instrument_name"] == "LSAR"
    assert "platformName" in caplog.text


def test_read_gslc_source_info_on_test_gslc():
    """The checked-in GSLC has no platformName: that one is skipped, not an error."""
    info = product._read_gslc_source_info(TEST_GSLC_FILE)
    assert info["instrument_name"] == "PALSAR"
    assert info["look_direction"] == "right"
    assert info["orbit_pass_direction"] == "ascending"
    assert info["track_number"] == info["relative_orbit_number"] == 1
    assert "platform_id" not in info
    assert info["isce3_version"].startswith("0.19.0")


def _identification_runconfig():
    return SimpleNamespace(
        input_file_group=SimpleNamespace(
            frame_id=150, polarization="HH", gslc_file_list=[TEST_GSLC_FILE]
        ),
        product_path_group=SimpleNamespace(product_version="0.1"),
    )


def _create_identification(out, source_info):
    import datetime

    t = datetime.datetime(2024, 1, 1)
    product._create_identification_group(
        output_name=out,
        pge_runconfig=_identification_runconfig(),
        radar_wavelength=0.24,
        reference_orbit_type="precise",
        secondary_orbit_type="precise",
        reference_start_time=t,
        reference_end_time=t,
        secondary_start_time=t,
        secondary_end_time=t,
        footprint_wkt="",
        product_bounds=(0.0, 0.0, 1.0, 1.0),
        num_nodata_pixels=0,
        average_temporal_coherence=0.9,
        processing_start_datetime=t,
        source_info=source_info,
    )


def test_identification_has_source_gslc_fields(tmp_path):
    out = tmp_path / "id.nc"
    _create_identification(
        out, product._read_gslc_source_info(_write_gslc_identification(tmp_path / "g"))
    )
    with h5py.File(out) as hf:
        grp = hf[product.IDENTIFICATION_GROUP_NAME]
        assert grp["instrument_name"][()].decode() == "LSAR"
        assert grp["look_direction"][()].decode() == "left"
        assert grp["orbit_pass_direction"][()].decode() == "ascending"
        for name in ("relative_orbit_number", "track_number"):
            assert grp[name].dtype == np.int64
            assert grp[name].shape == ()
            assert grp[name][()] == 34
            assert grp[name].attrs["units"] == "unitless"
        for name in (
            "instrument_name",
            "look_direction",
            "orbit_pass_direction",
            "relative_orbit_number",
            "track_number",
        ):
            assert grp[name].attrs["description"]


@pytest.mark.parametrize("source_info", [None, {}])
def test_identification_without_source_info_has_no_source_gslc_fields(
    tmp_path, source_info
):
    out = tmp_path / "id.nc"
    _create_identification(out, source_info)
    with h5py.File(out) as hf:
        grp = hf[product.IDENTIFICATION_GROUP_NAME]
        for name in (
            "instrument_name",
            "look_direction",
            "orbit_pass_direction",
            "relative_orbit_number",
            "track_number",
        ):
            assert name not in grp
        # The other fields are still there
        assert grp["frame_id"][()] == 150


@pytest.fixture
def metadata_runconfig(tmp_path):
    """Minimal objects `_create_metadata_group` needs, with a real algorithm file."""
    from disp_nisar.pge_runconfig import AlgorithmParameters

    algo_file = tmp_path / "algorithm_parameters.yaml"
    algorithm_parameters = AlgorithmParameters()
    algorithm_parameters.to_yaml(algo_file)
    runconfig = SimpleNamespace(
        dynamic_ancillary_file_group=SimpleNamespace(
            algorithm_parameters_file=algo_file, gunw_files=["gunw.h5"]
        ),
        to_yaml=lambda ss: ss.write("pge: runconfig\n"),
    )
    dolphin_config = SimpleNamespace(
        phase_linking=algorithm_parameters.phase_linking,
        ps_options=algorithm_parameters.ps_options,
        unwrap_options=algorithm_parameters.unwrap_options,
        interferogram_network=algorithm_parameters.interferogram_network,
        timeseries_options=algorithm_parameters.timeseries_options,
        output_options=algorithm_parameters.output_options,
        to_yaml=lambda ss: ss.write("dolphin: config\n"),
    )
    return runconfig, dolphin_config


def _create_metadata(out, runconfig, dolphin_config, source_info):
    with h5py.File(out, "w"):
        pass
    product._create_metadata_group(
        output_name=out,
        pge_runconfig=runconfig,
        dolphin_config=dolphin_config,
        source_info=source_info,
    )


def test_metadata_has_source_gslc_fields(tmp_path, metadata_runconfig):
    runconfig, dolphin_config = metadata_runconfig
    out = tmp_path / "meta.nc"
    info = product._read_gslc_source_info(_write_gslc_identification(tmp_path / "g"))
    _create_metadata(out, runconfig, dolphin_config, info)
    with h5py.File(out) as hf:
        grp = hf[product.METADATA_GROUP_NAME]
        assert grp["platform_id"][()].decode() == "NISAR"
        assert grp["source_data_software_ISCE3_version"][()].decode() == "0.25.21"
        assert (
            grp["source_data_software_nisar_reader_version"][()].decode() == "0.25.20"
        )
        for name in (
            "platform_id",
            "source_data_software_ISCE3_version",
            "source_data_software_nisar_reader_version",
        ):
            assert grp[name].shape == ()
            assert grp[name].attrs["description"]


def test_metadata_doi_placeholders_are_always_written(tmp_path, metadata_runconfig):
    runconfig, dolphin_config = metadata_runconfig
    out = tmp_path / "meta.nc"
    _create_metadata(out, runconfig, dolphin_config, None)
    with h5py.File(out) as hf:
        grp = hf[product.METADATA_GROUP_NAME]
        for name in (
            "algorithm_theoretical_basis_document_doi",
            "product_landing_page_doi",
        ):
            assert grp[name].shape == ()
            assert grp[name][()].decode() == "TBD"
        # Taken from the GSLC: absent when there is no source info
        for name in (
            "platform_id",
            "source_data_software_ISCE3_version",
            "source_data_software_nisar_reader_version",
        ):
            assert name not in grp
        # The ATBD document id is unchanged
        assert (
            grp["algorithm_theoretical_basis_document_id"][()].decode()
            == "JPL D-108765"
        )


def _gslc_copy(tmp_path, date):
    """A GSLC with `date` (YYYYMMDD) in its name, linked to the test GSLC."""
    path = tmp_path / f"NISAR_L2_GSLC_NI_F150_{date}T061920Z_20240504T181714Z.h5"
    path.symlink_to(TEST_GSLC_FILE)
    return path


def _source_gslc_file_list(file):
    with h5py.File(file) as hf:
        dset = hf["/science/LSAR/identification/source_gslc_file_list"]
        assert dset.dtype.kind == "O"  # variable-length strings
        return [x.decode() for x in dset[()]], dset.attrs["description"]


def test_compressed_slc_source_gslc_file_list(tmp_path):
    """Names of the real GSLCs between the start and end date, in date order."""
    # The compressed SLC is `compressed_20060630_20230101_20230113`
    in_range = [_gslc_copy(tmp_path, d) for d in ("20230113", "20230101", "20230107")]
    reference = _gslc_copy(tmp_path, "20060630")  # has the reference date only
    outside = _gslc_copy(tmp_path, "20230125")
    compressed = tmp_path / "compressed_20230101_20221220_20230101.h5"
    compressed.write_bytes(b"")  # a compressed input is never a source

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    [out] = product.create_compressed_products(
        {"": [TEST_OUTPUT_CGSLC_FILE]},
        cslc_file_list=[*in_range, reference, outside, compressed],
        output_dir=out_dir,
    )
    names, description = _source_gslc_file_list(out)
    assert names == sorted(p.name for p in in_range)
    assert names == [
        "NISAR_L2_GSLC_NI_F150_20230101T061920Z_20240504T181714Z.h5",
        "NISAR_L2_GSLC_NI_F150_20230107T061920Z_20240504T181714Z.h5",
        "NISAR_L2_GSLC_NI_F150_20230113T061920Z_20240504T181714Z.h5",
    ]
    # File names, not paths
    assert all("/" not in n for n in names)
    assert "GSLC" in description


def test_compressed_slc_source_gslc_file_list_per_compressed_slc(tmp_path):
    """Each compressed SLC of a run lists only its own date range."""
    first = _gslc_copy(tmp_path, "20230101")
    last = _gslc_copy(tmp_path, "20230113")
    reference = _gslc_copy(tmp_path, "20060630")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    # Date range of the test compressed SLC: 20230101 to 20230113
    [out] = product.create_compressed_products(
        {"": [TEST_OUTPUT_CGSLC_FILE]},
        cslc_file_list=[first, last, reference],
        output_dir=out_dir,
    )
    names, _ = _source_gslc_file_list(out)
    assert names == [first.name, last.name]


def test_write_source_gslc_file_list_replaces_existing(tmp_path):
    out = tmp_path / "c.h5"
    with h5py.File(out, "w"):
        pass
    product._write_source_gslc_file_list(out, ["a.h5", "b.h5", "c.h5"])
    product._write_source_gslc_file_list(out, ["d.h5"])
    assert _source_gslc_file_list(out)[0] == ["d.h5"]


def test_write_source_gslc_file_list_empty(tmp_path):
    out = tmp_path / "c.h5"
    with h5py.File(out, "w"):
        pass
    product._write_source_gslc_file_list(out, [])
    assert _source_gslc_file_list(out)[0] == []


def _make_strip_dsets(hf, shape, **overrides):
    opts = {
        "chunks": product.HDF5_OPTS["chunks"],
        "compression": "gzip",
        "compression_opts": product.HDF5_OPTS["compression_opts"],
        "shuffle": True,
        **overrides,
    }
    return (
        hf.create_dataset("slc", shape, np.complex64, fillvalue=np.nan + 0j, **opts),
        hf.create_dataset("disp", shape, np.float32, fillvalue=np.nan, **opts),
    )


@pytest.fixture
def strip_data():
    # Not a multiple of the 256 chunk size, so there are edge chunks in both axes
    shape = (700, 530)
    rng = np.random.default_rng(0)
    slc = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        np.complex64
    )
    slc[100:300, 200:400] = np.nan
    disp = rng.random(shape).astype(np.float32)
    fast_round_mantissa(slc, keep_bits=10)
    fast_round_mantissa(disp, keep_bits=10)
    return shape, slc, disp


@pytest.mark.parametrize("num_threads", [1, 3])
def test_fill_strips_matches_h5py_write(tmp_path, strip_data, num_threads):
    """Parallel direct-chunk writing stores the same chunks h5py would."""
    shape, slc, disp = strip_data
    with h5py.File(tmp_path / "ref.h5", "w") as hf:
        a, b = _make_strip_dsets(hf, shape)
        a[:] = slc
        b[:] = disp
    with h5py.File(tmp_path / "new.h5", "w") as hf:
        a, b = _make_strip_dsets(hf, shape)
        product._fill_strips(
            (a, b),
            read_strip=lambda rows: (slc[rows].copy(), disp[rows].copy()),
            shape=shape,
            strip_rows=300,  # rounded up to 512; 2 strips with a partial last
            num_threads=num_threads,
        )

    with h5py.File(tmp_path / "ref.h5") as ref, h5py.File(tmp_path / "new.h5") as new:
        for name, expected in (("slc", slc), ("disp", disp)):
            np.testing.assert_array_equal(
                new[name][:].view(np.uint8), expected.view(np.uint8)
            )
            for chunk in ref[name].iter_chunks():
                offset = (chunk[0].start, chunk[1].start)
                assert (
                    new[name].id.read_direct_chunk(offset)[1]
                    == ref[name].id.read_direct_chunk(offset)[1]
                )


def test_fill_strips_falls_back_for_other_filters(tmp_path, strip_data):
    shape, slc, disp = strip_data
    with h5py.File(tmp_path / "fallback.h5", "w") as hf:
        a, b = _make_strip_dsets(hf, shape, compression_opts=1)
        product._fill_strips(
            (a, b),
            read_strip=lambda rows: (slc[rows].copy(), disp[rows].copy()),
            shape=shape,
        )
        np.testing.assert_array_equal(a[:].view(np.uint8), slc.view(np.uint8))
        np.testing.assert_array_equal(b[:].view(np.uint8), disp.view(np.uint8))


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("keep_bits", [5, 10])
def test_fast_round_mantissa_matches_dolphin(dtype, keep_bits):
    from dolphin.io import round_mantissa

    rng = np.random.default_rng(1)
    arr = rng.standard_normal((50, 70)).astype(dtype)
    if np.iscomplexobj(arr):
        arr = arr + 1j * rng.standard_normal((50, 70)).astype(np.float32)
        arr = arr.astype(dtype)
    arr[0, :3] = np.nan
    arr[1, :2] = 0
    arr[2, 0] = np.inf
    expected = arr.copy()
    round_mantissa(expected, keep_bits=keep_bits)
    fast_round_mantissa(arr, keep_bits=keep_bits)
    view = np.uint32 if dtype == np.float32 else np.uint64
    np.testing.assert_array_equal(arr.view(view), expected.view(view))


def test_set_nodata_to_nan_float_and_complex():
    from disp_nisar._utils import set_nodata_to_nan

    real = np.array([0.0, 1.5, np.nan, -2.0, np.inf], dtype=np.float32)
    assert set_nodata_to_nan(real) == 3
    np.testing.assert_array_equal(np.isnan(real), [True, False, True, False, True])
    np.testing.assert_array_equal(real[[1, 3]], [1.5, -2.0])

    cpx = np.array([0j, 1 + 1j, complex(np.nan, 0), 0 + 2j], dtype=np.complex64)
    assert set_nodata_to_nan(cpx) == 2
    np.testing.assert_array_equal(np.isnan(cpx), [True, False, True, False])
    np.testing.assert_array_equal(cpx[[1, 3]], [1 + 1j, 0 + 2j])


def test_compressed_slc_nodata_is_nan_not_zero(tmp_path):
    """Zeros in the complex compressed SLC are NaN; the dispersion is unchanged."""
    from osgeo import gdal

    raster = _write_compressed_raster(tmp_path / "comp.tif", 300, 300, 10.0, 0.5)
    ds = gdal.Open(str(raster), gdal.GA_Update)
    slc = ds.GetRasterBand(1).ReadAsArray()
    disp = ds.GetRasterBand(2).ReadAsArray()
    slc[:2, :] = 0
    disp[:2, :] = 0
    ds.GetRasterBand(1).WriteArray(slc)
    ds.GetRasterBand(2).WriteArray(disp)
    ds = None

    out = tmp_path / "out.h5"
    with h5py.File(out, "w"):
        pass
    product._write_compressed_group(
        out,
        raster,
        TEST_GSLC_FILE,
        "/science/LSAR/GSLC/grids/frequencyA/HH",
        None,
    )
    with h5py.File(out) as hf:
        grid = hf["/science/LSAR/GSLC/grids/frequencyA"]
        hh = grid["HH"][()]
        dispersion = grid["amplitude_dispersion"][()]
    assert np.isnan(hh[:2]).all()
    assert not (hh == 0).any()
    assert np.isfinite(hh[2:]).all()
    # Not a complex layer: left as it is (zeros stay zeros)
    assert (dispersion[:2] == 0).all()
    assert np.isfinite(dispersion).all()


def test_compressed_slc_mask_is_made_from_its_own_data(tmp_path, monkeypatch):
    """`mask` is the data footprint at full resolution, not a GSLC mask resampled."""
    from osgeo import gdal

    readers = []

    def _combine(files, frequency, reader=None):
        readers.append(getattr(reader, "__name__", "validity"))
        raise RuntimeError(f"no GSLC masks in this test ({len(files)} {frequency})")

    monkeypatch.setattr(product, "combine_gslc_masks", _combine)

    # A GSLC dated like the reference date of the compressed SLC
    gslc = tmp_path / (
        "NISAR_L2_PR_GSLC_034_034_A_019_4005_DHDH_A_20260101T130823_"
        "20260101T130858_P05036_N_F_J_001.h5"
    )
    _write_two_frequency_gslc(gslc, {"frequencyA": (300, 700, 5.0)})
    comp = _write_compressed_raster(
        tmp_path / "compressed_20260101_20251201_20260101.tif", 300, 700, 5.0, 0.25
    )
    # An invalid area with a diagonal edge and a one-pixel hole: only the data
    # itself can describe these at full resolution
    ds = gdal.Open(str(comp), gdal.GA_Update)
    band = ds.GetRasterBand(1)
    slc = band.ReadAsArray()
    rows, cols = np.indices(slc.shape)
    expected = ~((cols < 100 + rows // 3) | ((rows == 250) & (cols == 400)))
    slc[~expected] = 0
    band.WriteArray(slc)
    ds = None

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    [out] = product.create_compressed_products(
        {"": [comp]}, cslc_file_list=[gslc], output_dir=out_dir
    )
    with h5py.File(out) as hf:
        grid = hf["/science/LSAR/GSLC/grids/frequencyA"]
        mask = grid["mask"][()]
        hh = grid["HH"][()]
    assert mask.dtype == np.uint8
    np.testing.assert_array_equal(mask.astype(bool), expected)
    # The mask and the NaNs of the SLC are the same footprint
    np.testing.assert_array_equal(np.isfinite(hh), expected)
    # The validity mask is not read from the GSLCs any more (only the QFSP one is)
    assert "validity" not in readers
