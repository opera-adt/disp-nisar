"""Module for creating the OPERA output product in NetCDF format."""

from __future__ import annotations

import datetime
import gc
import logging
import os
import subprocess
import tempfile
import zlib
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Literal, NamedTuple, Optional, Sequence, Union, cast

import h5netcdf
import h5py
import numpy as np
import pyproj
from dolphin import __version__ as dolphin_version
from dolphin import filtering, io
from dolphin._types import Filename
from dolphin.constants import SPEED_OF_LIGHT
from dolphin.io import round_mantissa
from dolphin.utils import DummyProcessPoolExecutor, format_dates
from dolphin.workflows import DisplacementWorkflow, YamlModel
from numpy.typing import ArrayLike, DTypeLike
from opera_utils import (
    filter_by_date,
    get_dates,
    get_zero_doppler_time,
    parse_filename,
)

from . import __version__ as disp_nisar_version
from ._baselines import _interpolate_data, compute_baselines
from ._common import (
    AMPLITUDE_DISPERSION_DSET,
    DATETIME_FORMAT,
    GSLC_EXCEPTION_MASK_DSET,
    GSLC_MASK_DSET,
    NISAR_DATASET_NAME,
    NISAR_IDENTIFICATION_GROUP,
)
from ._masking import combine_gslc_masks, mask_on_grid, read_gslc_exception_mask
from ._reference import ReferencePoint
from ._streaming import open_h5_file
from ._utils import extract_footprint, fast_round_mantissa, set_nodata_to_nan
from .browse_image import make_browse_image_from_arr
from .pge_runconfig import AlgorithmParameters, RunConfig
from .product_info import DISPLACEMENT_PRODUCTS, ProductInfo
from .solid_earth_tides import calculate_solid_earth_tides_correction

logger = logging.getLogger(__name__)

CORRECTIONS_GROUP_NAME = "corrections"
IDENTIFICATION_GROUP_NAME = "identification"
METADATA_GROUP_NAME = "metadata"
GLOBAL_ATTRS = {
    "Conventions": "CF-1.8",
    "contact": "opera-sds-ops@jpl.nasa.gov",
    "institution": "NASA JPL",
    "mission_name": "OPERA",
    "reference_document": "JPL D-108765",
    "title": "OPERA_L3_DISP-NISAR Product",
}

# Use the "paging file space strategy"
# https://docs.h5py.org/en/stable/high/file.html#h5py.File
# Page size should be larger than the largest chunk in the file
FILE_OPTS = {"fs_strategy": "page", "fs_page_size": 4 * 1024 * 1024}
CHUNK_SHAPE = (256, 256)

# Convert chunks to a tuple or h5py errors
HDF5_OPTS = io.DEFAULT_HDF5_OPTIONS.copy()
HDF5_OPTS["chunks"] = tuple(CHUNK_SHAPE)  # type: ignore
# The GRID_MAPPING_DSET variable is used to store the name of the dataset containing
# the grid mapping information, which includes the coordinate reference system (CRS)
# and the GeoTransform. This is in accordance with the CF 1.8 conventions for adding
# geospatial metadata to NetCDF files.
# http://cfconventions.org/cf-conventions/cf-conventions.html#grid-mappings-and-projections
# Note that the name "spatial_ref" used here is arbitrary, but it follows the default
# used by other libraries, such as rioxarray:
# https://github.com/corteva/rioxarray/blob/5783693895b4b055909c5758a72a5d40a365ef11/rioxarray/rioxarray.py#L34 # noqa
GRID_MAPPING_DSET = "spatial_ref"

COMPRESSED_SLC_TEMPLATE = "compressed_{date_str}.h5"


def nodata_mask(arr: np.ma.MaskedArray) -> np.ndarray:
    """Where the unwrapped raster actually has no data.

    Taken from the array's own mask rather than inferred from the values.
    Inferring it -- `np.ma.filled(arr, 0) == 0` -- discards every pixel whose
    unwrapped phase is exactly zero, and one pixel is guaranteed to be:
    `dolphin.timeseries` subtracts the reference pixel's value from the whole
    array, so the reference pixel is exactly 0.0 by construction.
    """
    return np.ma.getmaskarray(arr)


def create_output_product(
    output_name: Filename,
    unw_filename: Filename,
    conncomp_filename: Filename,
    temp_coh_filename: Filename,
    ifg_corr_filename: Filename,
    ps_mask_filename: Filename,
    shp_count_filename: Filename,
    similarity_filename: Filename,
    timeseries_residual_filename: Filename,
    water_mask_filename: Filename | None,
    pge_runconfig: RunConfig,
    dolphin_config: DisplacementWorkflow,
    radar_wavelength: float,
    reference_cslc_files: Sequence[Filename],
    secondary_cslc_files: Sequence[Filename],
    processing_start_datetime: datetime.datetime,
    los_east_file: Filename | None = None,
    los_north_file: Filename | None = None,
    near_far_incidence_angles: tuple[float, float] = (30.0, 45.0),
    reference_point: ReferencePoint | None = None,
    corrections: Optional[dict[str, ArrayLike]] = None,
):
    """Create the OPERA output product in NetCDF format.

    Parameters
    ----------
    output_name : Filename, optional
        The path to the output NetCDF file.
    unw_filename : Filename
        The path to the input unwrapped phase image.
    conncomp_filename : Filename
        The path to the input connected components image.
    temp_coh_filename : Filename
        The path to the input temporal coherence image.
    ifg_corr_filename : Filename
        The path to the input interferometric correlation image.
    ps_mask_filename : Filename
        The path to the input persistent scatterer mask image.
    shp_count_filename : Filename
        The path to statistically homogeneous pixels (SHP) counts.
    similarity_filename : Filename
        The path to the cosine similarity image.
    timeseries_residual_filename : Filename
        The path to the timeseries inversion residual sum image.
    water_mask_filename : Filename, optional
        Path to the binary water mask to use in creating a recommended mask.
    pge_runconfig : Optional[RunConfig], optional
        The PGE run configuration, by default None
        Used to add extra metadata to the output file.
    dolphin_config : dolphin.workflows.DisplacementWorkflow
        Configuration object run by `dolphin`.
    radar_wavelength : float
        The wavelength in which data is acquired.
    reference_cslc_files : Sequence[Filename]
        Input CSLC products corresponding to the reference date.
        Used for metadata generation.
    secondary_cslc_files : Sequence[Filename]
        Input CSLC products corresponding to the secondary date.
        Used for metadata generation.
    processing_start_datetime : datetime.datetime
        The processing start datetime.
    los_east_file : Path, optional
        Path to the east component of line of sight unit vector
    los_north_file : Path, optional
        Path to the north component of line of sight unit vector
    near_far_incidence_angles : tuple[float, float]
        Tuple of near range incidence angle, far range incidence angle.
        If not specified, uses approximate NISAR values of (33.0, 47.0)
    reference_point : ReferencePoint, optional
        Named tuple with (row, col, lat, lon) of selected reference pixel.
        If None, will record empty in the dataset's attributes
    corrections : dict[str, ArrayLike], optional
        A dictionary of corrections to write to the output file, by default None

    """
    if corrections is None:
        corrections = {}
    algorithm_parameters = AlgorithmParameters.from_yaml(
        pge_runconfig.dynamic_ancillary_file_group.algorithm_parameters_file
    )

    crs = io.get_raster_crs(unw_filename)
    gt = io.get_raster_gt(unw_filename)
    cols, rows = io.get_raster_xysize(unw_filename)
    shape = (rows, cols)

    if len(reference_cslc_files) == 0:
        raise ValueError("Missing input reference cslc files")
    if len(secondary_cslc_files) == 0:
        raise ValueError("Missing input secondary cslc files")

    def _get_start_end_cslcs(files):
        if len(files) == 1:
            start = end = files[0]
        else:
            # TODO: Check this, there is no burst id
            # Sorting by name means the earlier Burst IDs come first.
            # Since the Burst Ids are numbered in increasing order of acquisition time,
            # This is also valid to get the start/end bursts within the frame.
            start, *_, end = sorted(files, key=lambda f: Path(f).name)
        logger.debug(f"Start, end files: {start}, {end}")
        return start, end

    # TODO: the following functions from opera_utils need to be checked for NISAR
    reference_start_file, reference_end_file = _get_start_end_cslcs(
        reference_cslc_files
    )
    reference_start_time = get_zero_doppler_time(
        reference_start_file,
        dataset=f"{NISAR_IDENTIFICATION_GROUP}/zeroDopplerStartTime",
        datetime_format="%Y-%m-%dT%H:%M:%S.%f",
    )
    reference_end_time = get_zero_doppler_time(
        reference_end_file,
        dataset=f"{NISAR_IDENTIFICATION_GROUP}/zeroDopplerEndTime",
        datetime_format="%Y-%m-%dT%H:%M:%S.%f",
    )

    secondary_start, secondary_end = _get_start_end_cslcs(secondary_cslc_files)
    secondary_start_time = get_zero_doppler_time(
        secondary_start,
        dataset=f"{NISAR_IDENTIFICATION_GROUP}/zeroDopplerStartTime",
        datetime_format="%Y-%m-%dT%H:%M:%S.%f",
    )
    secondary_end_time = get_zero_doppler_time(
        secondary_end,
        dataset=f"{NISAR_IDENTIFICATION_GROUP}/zeroDopplerEndTime",
        datetime_format="%Y-%m-%dT%H:%M:%S.%f",
    )

    phase2disp = -1 * float(radar_wavelength) / (4.0 * np.pi)

    logger.info("Extracting data footprint")
    try:
        footprint_wkt = extract_footprint(raster_path=unw_filename)
    except Exception:
        logger.error("Failed to extract raster footprint", exc_info=True)
        footprint_wkt = ""
    # Get bounds for "Bounding box corners"
    bounds = io.get_raster_bounds(unw_filename)

    # Load and process unwrapped phase data, needs more custom masking
    unw_arr_ma = io.load_gdal(unw_filename, masked=True)
    mask = nodata_mask(unw_arr_ma)
    unw_arr = np.ma.filled(unw_arr_ma, 0)
    del unw_arr_ma
    gc.collect()

    input_units = io.get_raster_units(unw_filename)
    if not input_units or input_units not in ("meters", "radians"):
        logger.warning(f"Unknown units for {unw_filename}: assuming radians")
        unw_arr *= phase2disp
        disp_arr = unw_arr
    elif input_units == "radians":
        unw_arr *= phase2disp
        disp_arr = unw_arr
    else:
        disp_arr = unw_arr

    # Apply ionospheric correction (in meters) before the short-wavelength filter
    iono_arr = corrections.get("ionosphere") if corrections else None
    if iono_arr is not None:
        iono_arr = np.asarray(iono_arr, dtype=np.float32)
        if reference_point is not None:
            ref_val = iono_arr[reference_point.row, reference_point.col]
            if np.isnan(ref_val):
                # If reference pixel is NaN, use nanmean of 3x3 area
                row, col = reference_point.row, reference_point.col
                row_start = max(0, row - 1)
                row_end = min(iono_arr.shape[0], row + 2)
                col_start = max(0, col - 1)
                col_end = min(iono_arr.shape[1], col + 2)
                ref_val = np.nanmean(iono_arr[row_start:row_end, col_start:col_end])
            iono_arr -= ref_val
        disp_arr -= iono_arr
        del iono_arr
        gc.collect()

    _, x_res, _, _, _, y_res = gt
    # Average for the pixel spacing for filtering
    pixel_spacing = (abs(x_res) + abs(y_res)) / 2
    wavelength_cutoff = algorithm_parameters.spatial_wavelength_cutoff
    logger.info(
        "Creating short wavelength displacement product with %s meter cutoff",
        wavelength_cutoff,
    )

    # Create the commended mask:
    temporal_coherence = io.load_gdal(temp_coh_filename, masked=True)
    # Get summary statistics on the layers for CMR filtering/searching purposes
    average_temporal_coherence = temporal_coherence.mean()

    if water_mask_filename:
        water_mask_data = io.load_gdal(water_mask_filename, masked=True).filled(0)
        is_water = water_mask_data == 0
        del water_mask_data
    else:
        # Not provided: Don't indicate anything is water in this mask.
        is_water = np.zeros(temporal_coherence.shape, dtype=bool)

    conncomps = io.load_gdal(conncomp_filename, masked=True).filled(0)
    similarity = io.load_gdal(similarity_filename, masked=True).filled(0)

    # Mark pixels that are bad
    is_zero_conncomp = conncomps == 0
    del conncomps
    bad_temporal_coherence = (
        temporal_coherence
        < algorithm_parameters.recommended_temporal_coherence_threshold
    )
    del temporal_coherence
    bad_similarity = similarity < algorithm_parameters.recommended_similarity_threshold
    del similarity
    is_low_quality = bad_temporal_coherence & bad_similarity
    del bad_temporal_coherence, bad_similarity

    # If a pixel has any of the reasons to be bad, recommend masking
    bad_pixel_mask = is_water | is_zero_conncomp | is_low_quality
    # Note: An alternate way to view this:
    # good_conncomp & is_no_water & (good_temporal_coherence | good_similarity)
    del is_water, is_zero_conncomp, is_low_quality
    recommended_mask = np.logical_not(bad_pixel_mask)
    gc.collect()

    # Add the current threshold to the product attributes
    DISPLACEMENT_PRODUCTS.recommended_mask.attrs |= {
        "similarity_threshold": str(
            algorithm_parameters.recommended_similarity_threshold
        ),
        "temporal_coherence_threshold": str(
            algorithm_parameters.recommended_temporal_coherence_threshold
        ),
    }

    filtered_disp_arr = filtering.filter_long_wavelength(
        unwrapped_phase=disp_arr,
        bad_pixel_mask=bad_pixel_mask,
        wavelength_cutoff=wavelength_cutoff,
        pixel_spacing=pixel_spacing,
    ).astype(np.float32)
    DISPLACEMENT_PRODUCTS.short_wavelength_displacement.attrs |= {
        "wavelength_cutoff": str(wavelength_cutoff),
        "wavelength_cutoff_units": "meters",
    }

    disp_arr[mask] = np.nan
    num_nodata_pixels = np.sum(mask)
    del mask
    # Be more aggressive with the short wavelength displacement mask:
    filtered_disp_arr[bad_pixel_mask] = np.nan
    del bad_pixel_mask
    gc.collect()

    product_infos: list[ProductInfo] = list(DISPLACEMENT_PRODUCTS)

    with h5netcdf.File(output_name, "w", **FILE_OPTS) as f:
        f.attrs.update(GLOBAL_ATTRS)
        _create_grid_mapping(group=f, crs=crs, gt=gt)

        _create_yx_dsets(group=f, gt=gt, shape=shape, include_time=True)
        _create_time_dset(
            group=f,
            time=secondary_start_time,
            long_name="Time corresponding to beginning of secondary acquisition",
            variable_name="time",
        )
        _create_time_dset(
            group=f,
            time=reference_start_time,
            long_name="Time corresponding to beginning of reference acquisition",
            variable_name="reference_time",
        )
        info = product_infos[0]
        round_mantissa(disp_arr, keep_bits=info.keep_bits)
        _create_geo_dataset(
            group=f,
            name=info.name,
            data=disp_arr,
            long_name=info.long_name,
            description=info.description,
            fillvalue=info.fillvalue,
            attrs=info.attrs,
        )
        del disp_arr
        gc.collect()

        info = product_infos[1]
        round_mantissa(filtered_disp_arr, keep_bits=info.keep_bits)
        _create_geo_dataset(
            group=f,
            name=info.name,
            data=filtered_disp_arr,
            long_name=info.long_name,
            description=info.description,
            fillvalue=info.fillvalue,
            attrs=info.attrs,
        )

        make_browse_image_from_arr(
            output_filename=Path(output_name).with_suffix(
                f".{product_infos[1].name}.png"
            ),
            arr=filtered_disp_arr,
            mask=recommended_mask,
            vmin=algorithm_parameters.browse_image_vmin_vmax[0],
            vmax=algorithm_parameters.browse_image_vmin_vmax[1],
        )
        del filtered_disp_arr
        gc.collect()

        # Add the recommended mask, which is already loaded
        info = product_infos[2]
        _create_geo_dataset(
            group=f,
            name=info.name,
            data=recommended_mask.astype("uint8"),
            description=info.description,
            long_name=info.long_name,
            fillvalue=info.fillvalue,
            attrs=info.attrs,
        )

        # For the others, create empty datasets here; filled blockwise below
        # to avoid loading the full (multi-GiB) rasters into memory at once.
        data_files = [
            conncomp_filename,
            temp_coh_filename,
            ifg_corr_filename,
            ps_mask_filename,
            shp_count_filename,
            water_mask_filename,
            similarity_filename,
            timeseries_residual_filename,
        ]

        blockwise_writes: list[tuple[Any, Path]] = []
        for info, filename in zip(product_infos[3:], data_files, strict=True):
            if filename is not None and Path(filename).exists():
                # Create empty variable structure; data filled blockwise after context
                var = f.create_variable(
                    info.name,
                    dimensions=["y", "x"],
                    dtype=info.dtype,
                    fillvalue=info.fillvalue,
                    **HDF5_OPTS,
                )
                _attrs = {
                    **(info.attrs or {}),
                    "description": info.description,
                    "grid_mapping": GRID_MAPPING_DSET,
                }
                if info.long_name:
                    _attrs["long_name"] = info.long_name
                var.attrs.update(_attrs)
                blockwise_writes.append((info, Path(filename)))
            else:
                data = np.full(shape=shape, fill_value=info.fillvalue, dtype=info.dtype)
                _create_geo_dataset(
                    group=f,
                    name=info.name,
                    data=data,
                    description=info.description,
                    long_name=info.long_name,
                    fillvalue=info.fillvalue,
                    attrs=info.attrs,
                )

    # Fill ancillary datasets one strip at a time to avoid multi-GiB allocations
    xsize = shape[1]
    with h5py.File(output_name, "a") as hf:
        for info, filename in blockwise_writes:
            dset = hf[f"/{info.name}"]
            for row_slice, _ in io.iter_blocks(shape, block_shape=(512, xsize)):
                block = io.load_gdal(filename, rows=row_slice, masked=True).filled(
                    info.fillvalue
                )
                block = block.astype(info.dtype)
                if info.keep_bits is not None:
                    round_mantissa(block, keep_bits=info.keep_bits)
                dset[row_slice, :] = block

    # Compute baseline now (after displacement/mask arrays are freed) to avoid
    # holding a full-size float32 in memory during the filtering step above.
    y, x = _create_yx_arrays(gt=gt, shape=shape)
    # TODO: do we need all corrections/smaller grids to be same subsample factor?
    subsample = 50
    y, x = y[::subsample], x[::subsample]
    try:
        logger.info("Calculating perpendicular baselines subsampled by %s", subsample)
        baseline_arr = compute_baselines(
            reference_start_file,
            secondary_start,
            x=x,
            y=y,
            epsg=crs.to_epsg(),
            wavelength=radar_wavelength,
            height=0,
        )
    except Exception:
        logger.error(
            f"Failed to compute baselines for {reference_start_file},"
            f" {secondary_start}",
            exc_info=True,
        )
        baseline_arr = np.zeros((100, 100))
    del y, x
    corrections["baseline"] = _interpolate_data(baseline_arr, shape=shape).astype(
        "float32"
    )
    del baseline_arr

    if los_east_file is not None and los_north_file is not None:
        logger.info("Calculating solid earth tide")
        ref_tuple = (
            (reference_point.row, reference_point.col) if reference_point else None
        )
        orbit_direction = _get_orbit_direction(reference_cslc_files[0])
        solid_earth_los = calculate_solid_earth_tides_correction(
            like_filename=unw_filename,
            reference_start_time=reference_start_time,
            reference_stop_time=reference_end_time,
            secondary_start_time=secondary_start_time,
            secondary_stop_time=secondary_end_time,
            los_east_file=los_east_file,
            los_north_file=los_north_file,
            orbit_direction=orbit_direction,
            reference_point=ref_tuple,
        )
        corrections["solid_earth"] = solid_earth_los

    _create_corrections_group(
        output_name=output_name,
        corrections=corrections,
        shape=shape,
        gt=gt,
        crs=crs,
        secondary_start_time=secondary_start_time,
        reference_point=reference_point,
    )

    reference_orbit_type = _get_orbit_type(reference_cslc_files[0])
    secondary_orbit_type = _get_orbit_type(secondary_cslc_files[0])
    gslc_source_info = _read_gslc_source_info(reference_start_file)
    _create_identification_group(
        output_name=output_name,
        pge_runconfig=pge_runconfig,
        radar_wavelength=radar_wavelength,
        reference_orbit_type=reference_orbit_type,
        secondary_orbit_type=secondary_orbit_type,
        reference_start_time=reference_start_time,
        reference_end_time=reference_end_time,
        secondary_start_time=secondary_start_time,
        secondary_end_time=secondary_end_time,
        footprint_wkt=footprint_wkt,
        num_nodata_pixels=num_nodata_pixels,
        product_bounds=tuple(bounds),
        average_temporal_coherence=average_temporal_coherence,
        near_far_incidence_angles=near_far_incidence_angles,
        processing_start_datetime=processing_start_datetime,
        source_info=gslc_source_info,
    )

    _create_metadata_group(
        output_name=output_name,
        pge_runconfig=pge_runconfig,
        dolphin_config=dolphin_config,
        source_info=gslc_source_info,
    )
    copy_cslc_metadata_to_displacement(
        reference_cslc_file=reference_start_file,
        secondary_cslc_file=secondary_start,
        output_disp_file=output_name,
    )
    # Final repack to remove "Unaccounted space"
    logger.info(f"Repacking {output_name} with h5repack")
    tmpfile = Path(output_name).with_suffix(".tmp.h5")
    # h5repack with no options keeps all fs_page strategy/chunks the same
    subprocess.run(["h5repack", output_name, tmpfile])
    Path(output_name).unlink()
    tmpfile.rename(output_name)


def _create_corrections_group(
    output_name: Filename,
    corrections: dict[str, ArrayLike],
    shape: tuple[int, int],
    gt: list[float],
    crs: pyproj.CRS,
    secondary_start_time: datetime.datetime,
    reference_point: ReferencePoint | None,
) -> None:
    keep_bits = 10
    logger.debug("Rounding mantissa in corrections to %s bits", keep_bits)
    for data in corrections.values():
        # Use same amount of truncation for all correction layers
        if np.issubdtype(data.dtype, np.floating):
            round_mantissa(data, keep_bits=keep_bits)
    logger.info("Creating corrections group in %s", output_name)
    with h5netcdf.File(output_name, "a") as f:
        # Create the group holding phase corrections used on the unwrapped phase
        corrections_group = f.create_group(CORRECTIONS_GROUP_NAME)
        corrections_group.attrs["description"] = (
            "Phase corrections which may be used to correct the displacement image"
        )
        # Lazy: only allocate the zeros placeholder if at least one correction
        # is missing — avoids an unconditional ~18 GiB allocation.
        _zeros_arr: np.ndarray | None = None

        def _zeros() -> np.ndarray:
            nonlocal _zeros_arr
            if _zeros_arr is None:
                _zeros_arr = np.zeros(shape, dtype="float32")
            return _zeros_arr

        # TODO: Are we going to downsample these for space?
        # if so, they need they're own X/Y variables and GeoTransform
        _create_grid_mapping(group=corrections_group, crs=crs, gt=gt)
        _create_yx_dsets(group=corrections_group, gt=gt, shape=shape, include_time=True)
        _create_time_dset(
            group=corrections_group,
            time=secondary_start_time,
            long_name="Time corresponding to beginning of secondary image",
        )
        ionosphere = (
            corrections["ionosphere"] if "ionosphere" in corrections else _zeros()
        )
        _create_geo_dataset(
            group=corrections_group,
            name="ionospheric_delay",
            long_name="Ionospheric Delay",
            data=ionosphere,
            description=(
                "Ionospheric phase delay that has already been applied to correct"
                " /displacement. Stored for reference."
            ),
            fillvalue=np.nan,
            attrs={"units": "meters"},
        )
        solid_earth = (
            corrections["solid_earth"] if "solid_earth" in corrections else _zeros()
        )
        _create_geo_dataset(
            group=corrections_group,
            name="solid_earth_tide",
            long_name="Solid Earth Tide",
            data=solid_earth,
            description=(
                "Solid Earth tide between the reference and secondary acquisition"
                " times, projected onto the radar line of sight"
            ),
            fillvalue=np.nan,
            attrs={"units": "meters"},
        )
        baseline = corrections["baseline"] if "baseline" in corrections else _zeros()
        _create_geo_dataset(
            group=corrections_group,
            name="perpendicular_baseline",
            long_name="Perpendicular Baseline",
            data=baseline,
            description=(
                "Perpendicular baseline between reference and secondary acquisitions."
                " May be used to correct for DEM error in the displacement imagery."
            ),
            fillvalue=np.nan,
            attrs={"units": "meters"},
        )
        # Make a scalar dataset for the reference point
        if reference_point is not None:
            row, col, lat, lon = reference_point
            ref_attrs = {
                "rows": [row],
                "cols": [col],
                "latitudes": [lat],
                "longitudes": [lon],
                "units": "unitless",
            }
        else:
            ref_attrs = {
                "rows": [],
                "cols": [],
                "latitudes": [],
                "longitudes": [],
                "units": "unitless",
            }
        _create_dataset(
            group=corrections_group,
            name="reference_point",
            dimensions=(),
            data=0,
            fillvalue=0,
            description=(
                "Dummy dataset containing attributes recording the spatial location"
                " where the reference phase was taken."
            ),
            dtype=int,
            # Note: the dataset contains attributes with lists, since the reference
            # could have come from multiple points (e.g. boxcar average of an area).
            attrs=ref_attrs,
        )


# TODO: Need to change CEOS Metadata for NISAR
def _create_identification_group(
    output_name: Filename,
    pge_runconfig: RunConfig,
    radar_wavelength: float,
    reference_orbit_type: str,
    secondary_orbit_type: str,
    reference_start_time: datetime.datetime,
    reference_end_time: datetime.datetime,
    secondary_start_time: datetime.datetime,
    secondary_end_time: datetime.datetime,
    footprint_wkt: str,
    product_bounds: tuple[float, float, float, float],
    num_nodata_pixels: int,
    average_temporal_coherence: float,
    processing_start_datetime: datetime.datetime,
    near_far_incidence_angles: tuple[float, float] = (30.0, 45.0),
    source_info: Optional[Mapping[str, Any]] = None,
) -> None:
    """Create the identification group in the output file.

    `source_info` holds the fields read from the reference GSLC
    (see `_read_gslc_source_info`); the matching datasets are skipped if missing.
    """
    logger.info("Creating /identification group in %s", output_name)
    # The displacement is made from the configured input polarization
    polarization = pge_runconfig.input_file_group.polarization
    polarization = getattr(polarization, "value", polarization)
    with h5netcdf.File(output_name, "a") as f:
        identification_group = f.create_group(IDENTIFICATION_GROUP_NAME)
        info = source_info or {}
        for name, key, description in (
            ("instrument_name", "instrument_name", "Instrument name"),
            (
                "look_direction",
                "look_direction",
                "Look direction can be left or right",
            ),
            (
                "orbit_pass_direction",
                "orbit_pass_direction",
                "Orbit direction can be ascending or descending",
            ),
        ):
            if key in info:
                _create_dataset(
                    group=identification_group,
                    name=name,
                    dimensions=(),
                    data=str(info[key]),
                    fillvalue=None,
                    description=description,
                )
        for name, key, description in (
            (
                "relative_orbit_number",
                "relative_orbit_number",
                "Relative orbit number (the NISAR track number)",
            ),
            ("track_number", "track_number", "Track number"),
        ):
            if key in info:
                _create_dataset(
                    group=identification_group,
                    name=name,
                    dimensions=(),
                    data=np.int64(info[key]),
                    fillvalue=None,
                    description=description,
                    attrs={"units": "unitless"},
                    dtype=np.int64,
                )
        _create_dataset(
            group=identification_group,
            name="processing_facility",
            dimensions=(),
            data="NASA Jet Propulsion Laboratory on AWS",
            fillvalue=None,
            description="Product processing facility",
        )
        _create_dataset(
            group=identification_group,
            name="frame_id",
            dimensions=(),
            data=pge_runconfig.input_file_group.frame_id,
            fillvalue=None,
            description="ID number of the processed frame",
        )
        _create_dataset(
            group=identification_group,
            name="product_version",
            dimensions=(),
            data=pge_runconfig.product_path_group.product_version,
            fillvalue=None,
            description="Version of the product",
        )
        _create_dataset(
            group=identification_group,
            name="processing_start_datetime",
            dimensions=(),
            data=processing_start_datetime.strftime("%Y-%m-%d %H:%M:%S"),
            fillvalue=None,
            description="UTC datetime of the start of processing for this product",
        )

        frame_id = pge_runconfig.input_file_group.frame_id
        url = f"https://search.asf.alaska.edu/#/?dataset=OPERA-NI&productTypes=DISP-NI-STATIC&frame={frame_id}"
        _create_dataset(
            group=identification_group,
            name="static_layers_data_access",
            dimensions=(),
            data=url,
            fillvalue=None,
            description=(
                "URL of the static layers product associated with this Displacement"
                " product. This includes the radar unit look vector for each pixel."
            ),
        )
        # IEEE radar band thresholds by wavelength (meters)
        if radar_wavelength > 0.15:
            radar_band = "L"
        elif radar_wavelength > 0.075:
            radar_band = "S"
        else:
            radar_band = "C"
        _create_dataset(
            group=identification_group,
            name="radar_band",
            dimensions=(),
            data=radar_band,
            fillvalue=None,
            description="Acquired radar frequency band",
        )

        _create_dataset(
            group=identification_group,
            name="reference_zero_doppler_start_time",
            dimensions=(),
            data=reference_start_time.strftime(DATETIME_FORMAT),
            fillvalue=None,
            description=(
                "Zero doppler start time of the frame for the reference acquisition."
            ),
        )
        _create_dataset(
            group=identification_group,
            name="reference_zero_doppler_end_time",
            dimensions=(),
            data=reference_end_time.strftime(DATETIME_FORMAT),
            fillvalue=None,
            description=(
                "Zero doppler start time of the frame for the reference acquisition."
            ),
        )
        _create_dataset(
            group=identification_group,
            name="secondary_zero_doppler_start_time",
            dimensions=(),
            data=secondary_start_time.strftime(DATETIME_FORMAT),
            fillvalue=None,
            description=(
                "Zero doppler start time of the frame for the secondary acquisition."
            ),
        )
        _create_dataset(
            group=identification_group,
            name="secondary_zero_doppler_end_time",
            dimensions=(),
            data=secondary_end_time.strftime(DATETIME_FORMAT),
            fillvalue=None,
            description=(
                "Zero doppler start time of the frame for the secondary acquisition."
            ),
        )

        _create_dataset(
            group=identification_group,
            name="bounding_polygon",
            dimensions=(),
            data=footprint_wkt,
            fillvalue=None,
            description="WKT representation of bounding polygon of the image",
            attrs={"units": "degrees"},
        )

        _create_dataset(
            group=identification_group,
            name="radar_wavelength",
            dimensions=(),
            data=radar_wavelength,
            fillvalue=None,
            description="Wavelength of the transmitted signal",
            attrs={"units": "meters"},
        )

        _create_dataset(
            group=identification_group,
            name="reference_datetime",
            dimensions=(),
            data=reference_start_time.strftime(DATETIME_FORMAT),
            fillvalue=None,
            description=(
                "UTC datetime of the acquisition sensing start of the reference epoch"
                " to which the unwrapped phase is referenced."
            ),
        )
        _create_dataset(
            group=identification_group,
            name="secondary_datetime",
            dimensions=(),
            data=secondary_start_time.strftime(DATETIME_FORMAT),
            fillvalue=None,
            description=(
                "UTC datetime of the acquisition sensing start of current acquisition"
                " used to create the unwrapped phase."
            ),
        )
        _create_dataset(
            group=identification_group,
            name="average_temporal_coherence",
            dimensions=(),
            data=average_temporal_coherence,
            fillvalue=None,
            description="Mean value of valid pixels within temporal_coherence layer.",
            attrs={"units": "unitless"},
        )
        # CEOS: Section 1.3
        _create_dataset(
            group=identification_group,
            name="ceos_analysis_ready_data_product_type",
            dimensions=(),
            data="InSAR",
            fillvalue=None,
            description="CEOS Analysis Ready Data (CARD) product type name",
            attrs={"units": "unitless"},
        )
        # CEOS: Section 1.4
        _create_dataset(
            group=identification_group,
            name="ceos_analysis_ready_data_document_identifier",
            dimensions=(),
            data="https://ceos.org/ard/files/PFS/SAR/v1.2/CEOS-ARD_PFS_Synthetic_Aperture_Radar_v1.2.pdf",
            fillvalue=None,
            description="CEOS Analysis Ready Data (CARD) document identifier",
            attrs={"units": "unitless"},
        )
        input_dts = sorted(
            [get_dates(f)[0] for f in pge_runconfig.input_file_group.gslc_file_list]
        )
        processing_dts = sorted(
            get_dates(f)[1]
            for f in pge_runconfig.input_file_group.gslc_file_list
            if "compressed" not in str(f).lower()
        )
        parsed_files = [
            parse_filename(f)
            for f in pge_runconfig.input_file_group.gslc_file_list
            if "compressed" not in str(f).lower()
        ]
        input_sensors = {p.get("sensor") for p in parsed_files if p.get("sensor")}

        # CEOS: Section 1.5
        _create_dataset(
            group=identification_group,
            name="source_data_processing_facility",
            dimensions=(),
            data="NASA Jet Propulsion Laboratory on AWS",
            fillvalue=None,
            description="Product processing facility",
        )
        _create_dataset(
            group=identification_group,
            name="source_data_imaging_geometry",
            dimensions=(),
            data="Geocoded",
            fillvalue=None,
            description="Imaging geometry of input coregistered SLCs",
        )
        _create_dataset(
            group=identification_group,
            name="source_data_satellite_names",
            dimensions=(),
            data=",".join(input_sensors),
            fillvalue=None,
            description="Names of satellites included in input granules",
        )
        starting_date_str = input_dts[0].isoformat()
        _create_dataset(
            group=identification_group,
            name="source_data_earliest_acquisition",
            dimensions=(),
            data=starting_date_str,
            fillvalue=None,
            description="Datetime of earliest input granule used during processing",
            attrs={"units": "unitless"},
        )
        last_date_str = input_dts[-1].isoformat()
        _create_dataset(
            group=identification_group,
            name="source_data_latest_acquisition",
            dimensions=(),
            data=last_date_str,
            fillvalue=None,
            description="Datetime of latest input granule used during processing",
            attrs={"units": "unitless"},
        )
        early_processing_date_str = processing_dts[0].isoformat()
        _create_dataset(
            group=identification_group,
            name="source_data_earliest_processing_datetime",
            dimensions=(),
            data=early_processing_date_str,
            fillvalue=None,
            description="Earliest processing datetime of input granules",
            attrs={"units": "unitless"},
        )
        last_processing_date_str = processing_dts[-1].isoformat()
        _create_dataset(
            group=identification_group,
            name="source_data_latest_processing_datetime",
            dimensions=(),
            data=last_processing_date_str,
            fillvalue=None,
            description="Latest processing datetime of input granules",
            attrs={"units": "unitless"},
        )
        _create_dataset(
            group=identification_group,
            name="ceos_number_of_input_granules",
            dimensions=(),
            data=len(pge_runconfig.input_file_group.gslc_file_list),
            fillvalue=None,
            description="Number of input data granule used during processing.",
            attrs={"units": "unitless"},
        )
        _create_dataset(
            group=identification_group,
            name="source_data_reference_orbit_type",
            dimensions=(),
            data=reference_orbit_type,
            fillvalue=None,
            description=(
                "Type of orbit (forcast, near real-time, medium precision, precise,"
                " custom)used during input data processing for the reference"
                " acquisition"
            ),
        )
        _create_dataset(
            group=identification_group,
            name="source_data_secondary_orbit_type",
            dimensions=(),
            data=secondary_orbit_type,
            fillvalue=None,
            description=(
                "Type of orbit (forcast, near real-time, medium precision, precise,"
                " custom)used during input data processing for the secondary"
                " acquisition"
            ),
        )

        # CEOS: Section 1.6.4 source acquisition parameters
        _create_dataset(
            group=identification_group,
            name="acquisition_mode",
            dimensions=(),
            data="SweepSAR",
            fillvalue=None,
            description="Radar acquisition mode for input products",
        )
        _create_dataset(
            group=identification_group,
            name="radar_center_frequency",
            dimensions=(),
            data=SPEED_OF_LIGHT / radar_wavelength,
            fillvalue=None,
            description="Radar center frequency of input products",
            attrs={"units": "Hertz"},
        )
        _create_dataset(
            group=identification_group,
            name="source_data_acquisition_polarization",
            dimensions=(),
            data="HH/HV",
            fillvalue=None,
            description="Polarization type of source radar acquisition ",
        )
        _create_dataset(
            group=identification_group,
            name="source_data_polarization",
            dimensions=(),
            data=polarization,
            fillvalue=None,
            description="Radar polarization of input products used",
            attrs={"units": "unitless"},
        )
        # CEOS: Section 1.6.7 source data attributes
        _create_dataset(
            group=identification_group,
            name="source_data_original_institution",
            dimensions=(),
            data=(
                "NASA's Jet Propulsion Laboratory (JPL) and ISRO (Indian Space Research"
                " Organisation)"
            ),
            fillvalue=None,
            description="Original processing institution of NISAR SLC data",
        )
        _create_dataset(
            group=identification_group,
            name="source_data_access",
            dimensions=(),
            data="https://search.asf.alaska.edu/#/?dataset=OPERA-NI&productTypes=CSLC",
            fillvalue=None,
            description=(
                "The metadata identifies the location from where the source data can be"
                " retrieved, expressed as a URL or DOI."
            ),
        )
        _create_dataset(
            group=identification_group,
            name="source_data_file_list",
            dimensions=(),
            data=",".join(
                Path(p).stem for p in pge_runconfig.input_file_group.gslc_file_list
            ),
            fillvalue=None,
            description=(
                "List of input coregistered SLC granules used to create displacement"
                " frame"
            ),
        )
        _create_dataset(
            group=identification_group,
            name="source_data_range_resolutions",
            dimensions=(),
            data="[3-10, 30-50, 7-10]",
            fillvalue=None,
            description=(
                "List of [StripMap, ScanSAR and Interferometric wide swath mode]"
                "range resolutions from source L1 NISAR SLCs"
            ),
            attrs={"units": "meters"},
        )
        _create_dataset(
            group=identification_group,
            name="source_data_azimuth_resolutions",
            dimensions=(),
            data="[3-10, 30-50, 7-10]",
            fillvalue=None,
            description=(
                "List of [StripMap, ScanSAR and Interferometric wide swath mode]"
                "azimuth resolutions from source L1 NISAR SLCs"
            ),
            attrs={"units": "meters"},
        )
        _create_dataset(
            group=identification_group,
            name="source_data_x_spacing",
            dimensions=(),
            data=10,
            fillvalue=None,
            description="Pixel spacing of source geocoded SLC data in the x-direction.",
            attrs={"units": "meters"},
        )
        _create_dataset(
            group=identification_group,
            name="source_data_y_spacing",
            dimensions=(),
            data=10,
            fillvalue=None,
            description="Pixel spacing of source geocoded SLC data in the y-direction.",
            attrs={"units": "meters"},
        )
        # Source for the max. NESZ:
        # (https://sentinels.copernicus.eu/web/sentinel/user-guides/
        # 1.6.9
        _create_dataset(
            group=identification_group,
            name="source_data_max_noise_equivalent_sigma_zero",
            dimensions=(),
            data=-22.0,
            fillvalue=None,
            description="Maximum Noise equivalent sigma0 in dB",
            attrs={"units": "dB"},
        )
        _create_dataset(
            group=identification_group,
            name="source_data_dem_name",
            dimensions=(),
            data="Copernicus GLO-30",
            fillvalue=None,
            description=(
                "Name of Digital Elevation Model used during input data processing."
            ),
        )
        _create_dataset(
            group=identification_group,
            name="near_range_incidence_angle",
            dimensions=(),
            data=near_far_incidence_angles[0],
            fillvalue=None,
            description="Incidence angle at the near range of the displacement frame",
            attrs={"units": "degrees"},
        )
        _create_dataset(
            group=identification_group,
            name="far_range_incidence_angle",
            dimensions=(),
            data=near_far_incidence_angles[1],
            fillvalue=None,
            description="Incidence angle at the far range of the displacement frame",
            attrs={"units": "degrees"},
        )
        _create_dataset(
            group=identification_group,
            name="product_data_polarization",
            dimensions=(),
            data=polarization,
            fillvalue=None,
            description="Radar polarization of displacement products",
        )
        # CEOS: 1.7.3
        _create_dataset(
            group=identification_group,
            name="product_sample_spacing",
            dimensions=(),
            data=30,
            fillvalue=None,
            description=(
                "Spacing between adjacent X/Y samples of displacement product in UTM"
                " coordinates"
            ),
            attrs={"units": "meters"},
        )
        _create_dataset(
            group=identification_group,
            name="nodata_pixel_count",
            dimensions=(),
            data=num_nodata_pixels,
            fillvalue=None,
            description="Number of nodata pixels",
            attrs={"units": "unitless"},
        )
        # CEOS: 1.7.7
        _create_dataset(
            group=identification_group,
            name="product_bounding_box",
            dimensions=(),
            data=",".join(map(str, product_bounds)),
            fillvalue=None,
            description=(
                "Opposite corners of the product file in the UTM coordinates as (west,"
                " south, east, north)"
            ),
            attrs={"units": "meters"},
        )
        _create_dataset(
            group=identification_group,
            name="product_data_access",
            dimensions=(),
            data=(
                "https://search.asf.alaska.edu/#/?dataset=OPERA-NI&productTypes=DISP-NI"
            ),
            fillvalue=None,
            description=(
                "The metadata identifies the location from where the source data can be"
                " retrieved, expressed as a URL or DOI."
            ),
        )


def _ionospheric_correction_label(pge_runconfig: RunConfig) -> str:
    """Name the GSLC estimator behind the correction, or "None" for GUNW inputs."""
    if pge_runconfig.dynamic_ancillary_file_group.gunw_files:
        return "None"
    if pge_runconfig.get_ionosphere_options().method == "main_diff":
        return "GSLC main-differential (A, A-B), frequencyB grid"
    return "GSLC main-side band (A, B), frequencyA grid"


def _create_metadata_group(
    output_name: Filename,
    pge_runconfig: RunConfig,
    dolphin_config: DisplacementWorkflow,
    source_info: Optional[Mapping[str, Any]] = None,
) -> None:
    """Create the metadata group in the output file.

    `source_info` holds the fields read from the reference GSLC
    (see `_read_gslc_source_info`); the matching datasets are skipped if missing.
    """
    logger.info("Creating /metadata group in %s", output_name)
    with h5netcdf.File(output_name, "a") as f:
        metadata_group = f.create_group(METADATA_GROUP_NAME)
        _create_dataset(
            group=metadata_group,
            name="algorithm_theoretical_basis_document_id",
            dimensions=(),
            data="JPL D-108765",
            fillvalue=None,
            description=(
                "Document identifier for Algorithm Theoretical Basis Document (ATBD)"
            ),
        )
        # TODO: replace the placeholders once the DOIs are registered
        _create_dataset(
            group=metadata_group,
            name="algorithm_theoretical_basis_document_doi",
            dimensions=(),
            data="TBD",
            fillvalue=None,
            description="DOI for Algorithm Theoretical Basis Document (ATBD)",
        )
        _create_dataset(
            group=metadata_group,
            name="product_landing_page_doi",
            dimensions=(),
            data="TBD",
            fillvalue=None,
            description="DOI for landing page containing DISP-NI product information",
        )
        info = source_info or {}
        for name, key, description in (
            (
                "platform_id",
                "platform_id",
                "Sensor platform identification string (e.g., NISAR)",
            ),
            (
                "source_data_software_ISCE3_version",
                "isce3_version",
                "ISCE3 version used to process the input GSLCs",
            ),
            (
                "source_data_software_nisar_reader_version",
                "nisar_reader_version",
                (
                    "Version of the NISAR software that produced the input RSLC data"
                    " (sourceData processing software version of the GSLC)"
                ),
            ),
        ):
            if key in info:
                _create_dataset(
                    group=metadata_group,
                    name=name,
                    dimensions=(),
                    data=str(info[key]),
                    fillvalue=None,
                    description=description,
                )
        _create_dataset(
            group=metadata_group,
            name="product_specification_document_id",
            dimensions=(),
            data="JPL D-108772",
            fillvalue=None,
            description="Document identifier for Product Specification",
        )
        _create_dataset(
            group=metadata_group,
            name="disp_nisar_software_version",
            dimensions=(),
            data=disp_nisar_version,
            fillvalue=None,
            description=(
                "Version of the disp-nisar software used to generate the product."
            ),
        )
        _create_dataset(
            group=metadata_group,
            name="dolphin_software_version",
            dimensions=(),
            data=dolphin_version,
            fillvalue=None,
            description="Version of the dolphin software used to generate the product.",
        )

        def _to_string(model: YamlModel):
            ss = StringIO()
            model.to_yaml(ss)
            return "".join(c for c in ss.getvalue() if ord(c) < 128)

        _create_dataset(
            group=metadata_group,
            name="pge_runconfig",
            dimensions=(),
            data=_to_string(pge_runconfig),
            fillvalue=None,
            description=(
                "The full PGE runconfig YAML file used to generate the product."
            ),
        )
        algo_param_path = (
            pge_runconfig.dynamic_ancillary_file_group.algorithm_parameters_file
        )
        param_str = "".join(c for c in algo_param_path.read_text() if ord(c) < 128)
        _create_dataset(
            group=metadata_group,
            name="algorithm_parameters_yaml",
            dimensions=(),
            data=param_str,
            fillvalue=None,
            description=(
                "The algorithm parameters used in the runconfig YAML file used to"
                " generate the product."
            ),
        )
        # NetCDF/HDF5 has no boolean type: store the flag as uint8 (0 or 1)
        use_qfsp_mask = AlgorithmParameters.from_yaml(algo_param_path).use_qfsp_mask
        _create_dataset(
            group=metadata_group,
            name="qfsp_mask_applied",
            dimensions=(),
            data=np.uint8(use_qfsp_mask),
            fillvalue=None,
            description=(
                "Whether the QFSP mask (`inputDataExceptionMask` of the input GSLCs)"
                " was applied during processing. 1 = applied, 0 = not applied."
            ),
            attrs={"units": "unitless", "flag_values": np.array([0, 1], np.uint8)},
            dtype=np.uint8,
        )
        # With GUNW files the ionosphere phase screen is read from them; otherwise
        # it is estimated with the split-spectrum method from frequencyA/B GSLCs
        iono_from_gunw = bool(pge_runconfig.dynamic_ancillary_file_group.gunw_files)
        _create_dataset(
            group=metadata_group,
            name="ionosphere_correction_source",
            dimensions=(),
            data="GUNW" if iono_from_gunw else "frequencyA_frequencyB_split_spectrum",
            fillvalue=None,
            description=(
                "Source of the ionosphere correction. 'GUNW': ionosphere phase screen"
                " read from the input GUNW files. 'frequencyA_frequencyB_split_"
                "spectrum': estimated from the frequencyA and frequencyB GSLCs."
            ),
        )
        _create_dataset(
            group=metadata_group,
            name="dolphin_workflow_config",
            dimensions=(),
            data=_to_string(dolphin_config),
            fillvalue=None,
            description=(
                "The configuration parameters used by `dolphin` during the processing."
            ),
        )
        # CEOS 1.7.10
        _create_dataset(
            group=metadata_group,
            name="product_pixel_coordinate_convention",
            dimensions=(),
            data="pixel_center",
            fillvalue=None,
            description="x/y coordinate convention referring to pixel center or corner",
        )
        # CEOS 3.11
        _create_dataset(
            group=metadata_group,
            name="ceos_product_measurement_projection",
            dimensions=(),
            data="line of sight",
            fillvalue=None,
            description=(
                "Projection of the displacement image (Line of sight, Horizontal,"
                " Vertical)"
            ),
        )
        # CEOS 4.5
        _create_dataset(
            group=metadata_group,
            name="ceos_gridding_convention",
            dimensions=(),
            data="Snap to grid",
            fillvalue=None,
            description=(
                "Whether a consistent gridding/sampling frame is used for"
                " ascending/descending frames."
            ),
        )
        # CEOS 1.7.16
        _create_dataset(
            group=metadata_group,
            name="ceos_insar_pair_baseline_criteria_information",
            dimensions=(),
            data="All",
            fillvalue=None,
            description="InSAR pair baseline selection criteria",
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_insar_azimuth_common_band_filtering",
            dimensions=(),
            data="False",
            fillvalue=None,
            description=(
                "Flag to indicate if azimuth filtering applied during interferogram"
                " formation"
            ),
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_insar_range_spectral_shift_filtering",
            dimensions=(),
            data="False",
            fillvalue=None,
            description=(
                "Flag to indicate if range spectral shift filtering applied during"
                " interferogram formation"
            ),
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_insar_orbital_baseline_refinement",
            dimensions=(),
            data="False",
            fillvalue=None,
            description=(
                "Flag to indicate if baseline refinement applied during interferogram"
                " formation"
            ),
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_shp_selection_selection_criteria",
            dimensions=(),
            data=str(dolphin_config.phase_linking.shp_method.value),
            fillvalue=None,
            description="Name of statistically homogeneous pixel selection criteria",
        )
        row_size, col_size = dolphin_config.phase_linking.half_window.to_looks()
        _create_dataset(
            group=metadata_group,
            name="ceos_shp_selection_window_size",
            dimensions=(),
            data=f"{row_size}x{col_size}",
            fillvalue=None,
            description=(
                "Size of window as (rows x columns) in pixels to search for SHPs"
            ),
            attrs={"units": "pixels"},
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_shp_selection_selection_threshold",
            dimensions=(),
            data=dolphin_config.phase_linking.shp_alpha,
            fillvalue=None,
            description="Threshold for selecting statistically homogeneous pixels",
            attrs={"units": "unitless"},
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_persistent_scatterer_selection_criteria",
            dimensions=(),
            data="Amplitude Dispersion",
            fillvalue=None,
            description="Name of persistent scatterer selection criteria",
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_persistent_scatterer_amplitude_dispersion_threshold",
            dimensions=(),
            data=dolphin_config.ps_options.amp_dispersion_threshold,
            fillvalue=None,
            description="Threshold for persistent scatterer selection",
            attrs={"units": "unitless"},
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_persistent_scatterer_selection_criteria_doi",
            dimensions=(),
            data="https://doi.org/10.1109/36.898661",
            fillvalue=None,
            description=(
                "DOI of reference describing persistent scatterer selection criteria"
            ),
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_phase_similarity_metric_doi",
            dimensions=(),
            data="https://doi.org/10.1109/TGRS.2022.3210868",
            fillvalue=None,
            description="DOI of reference describing phase cosine similarity metric",
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_estimated_phase_quality_metric_algorithm",
            dimensions=(),
            data="Gaussian filtering",
            fillvalue=None,
            description=(
                "Algorithm used on wrapped phase to create estimated phase"
                " quality metric"
            ),
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_phase_unwrapping_method",
            dimensions=(),
            data=str(dolphin_config.unwrap_options.unwrap_method.value),
            fillvalue=None,
            description="Name of phase unwrapping method",
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_phase_unwrapping_snaphu_doi",
            dimensions=(),
            data="https://doi.org/10.1364/JOSAA.18.000338",
            fillvalue=None,
            description="DOI to reference describing SNAPHU phase unwrapping algorithm",
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_phase_unwrapping_spurt_doi",
            dimensions=(),
            data="https://doi.org/10.1016/j.rse.2023.113456",
            fillvalue=None,
            description="DOI to reference describing spurt phase unwrapping algorithm",
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_phase_unwrapping_similarity_threshold",
            dimensions=(),
            data=dolphin_config.unwrap_options.preprocess_options.interpolation_similarity_threshold,
            fillvalue=None,
            description=(
                "Threshold on phase similarity used to mask and interpolate"
                " interferogram before unwrapping"
            ),
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_atmospheric_phase_correction",
            dimensions=(),
            data="None",
            fillvalue=None,
            description="Method used to correct for atmosphere phase noise",
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_ionospheric_phase_correction",
            dimensions=(),
            data=_ionospheric_correction_label(pge_runconfig),
            fillvalue=None,
            description="Method used to correct for ionospheric phase noise",
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_noise_removal",
            dimensions=(),
            data="No",
            fillvalue=None,
            description=(
                "Flag if noise removal* has been applied (Y/N). Metadata should include"
                " the noise removal algorithm and reference to the algorithm as URL or"
                " DOI."
            ),
        )
        # CEOS 4.3
        _create_dataset(
            group=metadata_group,
            name="ceos_absolute_geolocation_ground_range_bias",
            dimensions=(),
            data=-0.06,
            fillvalue=None,
            attrs={"units": "meters"},
            description=(
                "Estimated mean absolute geolocation error for input geocoded SLCs, as"
                " assessed via corner reflector analysis, in the ground range direction"
            ),
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_absolute_geolocation_ground_range_stddev",
            dimensions=(),
            data=0.38,
            fillvalue=None,
            attrs={"units": "meters"},
            description=(
                "Estimated standard deviation of absolute geolocation error for input"
                " geocoded SLCs, as assessed via corner reflector analysis, in the"
                " ground range direction"
            ),
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_absolute_geolocation_azimuth_bias",
            dimensions=(),
            data=-0.04,
            fillvalue=None,
            attrs={"units": "meters"},
            description=(
                "Estimated mean absolute geolocation error for input geocoded SLCs, as"
                " assessed via corner reflector analysis, in the azimuth direction"
            ),
        )
        _create_dataset(
            group=metadata_group,
            name="ceos_absolute_geolocation_azimuth_stddev",
            dimensions=(),
            data=0.46,
            fillvalue=None,
            attrs={"units": "meters"},
            description=(
                "Estimated standard deviation of absolute geolocation error for input"
                " geocoded SLCs, as assessed via corner reflector analysis, in the"
                " azimuth direction"
            ),
        )


def _read_gslc_source_info(gslc_filename: Filename) -> dict[str, Any]:
    """Read the identification/software fields copied from a NISAR GSLC to the product.

    Fields missing from the file (e.g. old test fixtures) are left out.
    """
    base = "/science/LSAR"
    proc = f"{base}/GSLC/metadata/processingInformation/algorithms/softwareVersion"
    src_proc = (
        f"{base}/GSLC/metadata/sourceData/processingInformation/algorithms/"
        "softwareVersion"
    )
    paths = {
        "instrument_name": f"{base}/identification/instrumentName",
        "look_direction": f"{base}/identification/lookDirection",
        "orbit_pass_direction": f"{base}/identification/orbitPassDirection",
        "track_number": f"{base}/identification/trackNumber",
        "platform_id": f"{base}/identification/platformName",
        "isce3_version": proc,
        "nisar_reader_version": src_proc,
    }
    out: dict[str, Any] = {}
    with open_h5_file(gslc_filename) as hf:
        for key, path in paths.items():
            if path not in hf:
                logger.warning(f"{path} not found in {gslc_filename}")
                continue
            val = hf[path][()]
            if isinstance(val, bytes):
                val = val.decode("utf-8")
            elif hasattr(val, "item"):
                val = val.item()
            out[key] = val
    # The NISAR track number is the relative orbit number
    if "track_number" in out:
        out["relative_orbit_number"] = out["track_number"]
    for key in ("look_direction", "orbit_pass_direction"):
        if key in out:
            out[key] = str(out[key]).lower()
    return out


def _get_orbit_direction(cslc_filename: Filename) -> Literal["ascending", "descending"]:
    with open_h5_file(cslc_filename) as hf:
        # NISAR path; fall back to the legacy OPERA-CSLC path for old fixtures.
        if "/science/LSAR/identification/orbitPassDirection" in hf:
            out = hf["/science/LSAR/identification/orbitPassDirection"][()]
        else:
            out = hf["/identification/orbit_pass_direction"][()]
        if isinstance(out, bytes):
            out = out.decode("utf-8")
    return out.lower()


def _get_orbit_type(
    cslc_filename: Filename,
) -> Literal[
    "Forecast Orbit Ephemeris",
    "Near real-time Orbit Ephemeris",
    "Medium precision Orbit Ephemeris",
    "precise orbit Ephemeris",
    "custom",
]:
    orbit_types = {
        "POE": "precise orbit Ephemeris",
        "FOE": "Forecast Orbit Ephemeris",
        "NOE": "Near real-time Orbit Ephemeris",
        "MOE": "Medium precision Orbit Ephemeris",
        "DOE": "custom",
    }
    with open_h5_file(cslc_filename) as hf:
        out = hf["/science/LSAR/GSLC/metadata/orbit/orbitType"][()]
        if isinstance(out, bytes):
            out = out.decode("utf-8")

    # Use cast to explicitly tell the type checker the return value is a Literal
    return cast(
        Literal[
            "Forecast Orbit Ephemeris",
            "Near real-time Orbit Ephemeris",
            "Medium precision Orbit Ephemeris",
            "precise orbit Ephemeris",
            "custom",
        ],
        orbit_types[out],
    )


def _create_dataset(
    *,
    group: h5netcdf.Group,
    name: str,
    dimensions: Optional[Sequence[str]],
    data: Union[np.ndarray, str],
    description: str,
    fillvalue: Optional[float],
    long_name: str | None = None,
    attrs: Optional[dict[str, Any]] = None,
    dtype: Optional[DTypeLike] = None,
) -> h5netcdf.Variable:
    if attrs is None:
        attrs = {}
    attrs.update(description=description)
    if long_name:
        attrs["long_name"] = long_name

    options = HDF5_OPTS
    if isinstance(data, str):
        options = {}
        # This is a string, so we need to convert it to bytes or it will fail
        data = np.bytes_(data)
    elif np.asarray(data).size <= 1:
        # Scalars don't need chunks/compression
        options = {}
    dset = group.create_variable(
        name,
        dimensions=dimensions,
        data=data,
        dtype=dtype,
        fillvalue=fillvalue,
        **options,
    )
    dset.attrs.update(attrs)
    return dset


def _create_geo_dataset(
    *,
    group: h5netcdf.Group,
    name: str,
    data: np.ndarray,
    long_name: str,
    description: str,
    fillvalue: float,
    attrs: Optional[dict[str, Any]],
    include_time: bool = False,
    x_name: str = "x",
    y_name: str = "y",
    grid_mapping_dset_name=GRID_MAPPING_DSET,
) -> h5netcdf.Variable:
    if include_time:
        dimensions = ["time", y_name, x_name]
        if data.ndim == 2:
            data = data[np.newaxis, :, :]
    else:
        dimensions = [y_name, x_name]
    dset = _create_dataset(
        group=group,
        name=name,
        dimensions=dimensions,
        data=data,
        long_name=long_name,
        description=description,
        fillvalue=fillvalue,
        attrs=attrs,
    )
    dset.attrs["grid_mapping"] = grid_mapping_dset_name
    return dset


def _create_yx_arrays(
    gt: list[float], shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Create the x and y coordinate datasets."""
    ysize, xsize = shape
    # Parse the geotransform
    x_origin, x_res, _, y_origin, _, y_res = gt

    # Make the x/y arrays
    # Note that these are the center of the pixels, whereas the GeoTransform
    # is the upper left corner of the top left pixel.
    y = np.arange(y_origin + y_res / 2, y_origin + y_res * ysize, y_res)
    x = np.arange(x_origin + x_res / 2, x_origin + x_res * xsize, x_res)
    return y, x


def _create_yx_dsets(
    group: h5netcdf.Group,
    gt: list[float],
    shape: tuple[int, int],
    include_time: bool = False,
    x_name: str = "x",
    y_name: str = "y",
) -> tuple[h5netcdf.Variable, h5netcdf.Variable]:
    """Create the y, x, and coordinate datasets."""
    y, x = _create_yx_arrays(gt, shape)

    if not group.dimensions:
        dims = {y_name: y.size, x_name: x.size}
        if include_time:
            dims["time"] = 1
        group.dimensions = dims

    # Create the x/y datasets
    y_ds = group.create_variable(y_name, (y_name,), data=y, dtype=float)
    x_ds = group.create_variable(x_name, (x_name,), data=x, dtype=float)

    for name, ds in zip([y_name, x_name], [y_ds, x_ds]):
        ds.attrs["standard_name"] = f"projection_{name}_coordinate"
        ds.attrs["long_name"] = f"{name.replace('_', ' ')} coordinate of projection"
        ds.attrs["units"] = "m"
    return y_ds, x_ds


def _create_time_dset(
    group: h5netcdf.Group,
    time: datetime.datetime,
    long_name: str = "time",
    variable_name: str = "time",
    dimension_name: str = "time",
) -> tuple[h5netcdf.Variable, h5netcdf.Variable]:
    """Create the time coordinate dataset."""
    times, calendar, units = _create_time_array([time])
    t_ds = group.create_variable(
        variable_name, (dimension_name,), data=times, dtype=float
    )
    t_ds.attrs["standard_name"] = "time"
    t_ds.attrs["long_name"] = long_name
    t_ds.attrs["calendar"] = calendar
    t_ds.attrs["units"] = units

    return t_ds


def _create_time_array(times: list[datetime.datetime]):
    """Set up the CF-compliant time array and dimension metadata.

    References
    ----------
    http://cfconventions.org/cf-conventions/cf-conventions.html#time-coordinate

    """
    # 'calendar': 'standard',
    # 'units': 'seconds since 2017-02-03 00:00:00.000000'
    # Create the time array
    since_time = times[0]
    time = np.array([(t - since_time).total_seconds() for t in times])
    calendar = "standard"
    units = f"seconds since {since_time.strftime(DATETIME_FORMAT)}"
    return time, calendar, units


def _create_grid_mapping(
    group, crs: pyproj.CRS, gt: list[float], name: str = GRID_MAPPING_DSET
) -> h5netcdf.Variable:
    """Set up the grid mapping variable."""
    # https://github.com/corteva/rioxarray/blob/21284f67db536d9c104aa872ab0bbc261259e59e/rioxarray/rioxarray.py#L34
    dset = group.create_variable(name, (), data=0, dtype=int)

    dset.attrs.update(crs.to_cf())
    # Also add the GeoTransform
    gt_string = " ".join([str(x) for x in gt])
    dset.attrs.update({
        "GeoTransform": gt_string,
        "units": "unitless",
        "long_name": "Dummy variable with geo-referencing metadata in attributes",
    })

    return dset


class CompressedSLCInfo(NamedTuple):
    """Data for creating one compressed SLC HDF5."""

    # burst_id: str
    comp_slc_file: Path
    output_dir: Path
    opera_cslc_file: Path
    # Full HDF5 path of the SLC dataset, e.g. /science/LSAR/GSLC/grids/frequencyA/HH
    subdataset: str = NISAR_DATASET_NAME
    # GeoTIFF with the combined validity mask of all the inputs of this run (1 = valid)
    mask_file: Optional[Path] = None
    # GeoTIFF with the combined QFSP (`inputDataExceptionMask`) mask (1 = valid)
    qfsp_mask_file: Optional[Path] = None
    # Other frequencies (e.g. frequencyB) to store in the same file
    extra_frequencies: tuple["CompressedSLCFrequency", ...] = ()
    # Names of the real (non-compressed) GSLCs that were compressed into this file
    source_gslc_files: tuple[str, ...] = ()


class CompressedSLCFrequency(NamedTuple):
    """One more frequency group to write in a compressed SLC HDF5."""

    comp_slc_file: Path
    # Full HDF5 path of the SLC dataset, e.g. /science/LSAR/GSLC/grids/frequencyB/HH
    subdataset: str
    mask_file: Optional[Path] = None
    qfsp_mask_file: Optional[Path] = None


def process_compressed_slc(info: CompressedSLCInfo) -> Path:
    """Make one compressed SLC output product.

    The file mirrors the layout of a NISAR GSLC, so every reader of GSLCs (frame
    bounds, center frequency, dolphin's subdataset readers) works on it unchanged:
    ``<grids/frequencyX>/{<pol>, amplitude_dispersion, xCoordinates, yCoordinates,
    xCoordinateSpacing, yCoordinateSpacing, projection, centerFrequency}``.
    One such group is written per frequency: the main one, then each of
    `info.extra_frequencies` (e.g. frequencyB).
    """
    date_str = format_dates(*get_dates(info.comp_slc_file.stem))
    outname = Path(info.output_dir) / COMPRESSED_SLC_TEMPLATE.format(date_str=date_str)

    if outname.exists():
        logger.info(f"Skipping existing {outname}")

    logger.info(f"Writing {outname}")
    with h5py.File(outname, "w") as hf:
        # add type to root for GDAL recognition of complex datasets in NetCDF
        ctype = h5py.h5t.py_create(np.complex64)
        ctype.commit(hf["/"].id, np.bytes_("complex64"))

    _write_compressed_group(
        outname,
        info.comp_slc_file,
        info.opera_cslc_file,
        info.subdataset,
        info.mask_file,
        info.qfsp_mask_file,
    )
    for extra in info.extra_frequencies:
        _write_compressed_group(
            outname,
            extra.comp_slc_file,
            info.opera_cslc_file,
            extra.subdataset,
            extra.mask_file,
            extra.qfsp_mask_file,
        )
    _write_source_gslc_file_list(outname, info.source_gslc_files)
    return outname


def _write_source_gslc_file_list(
    outname: Path, source_gslc_files: Sequence[str]
) -> None:
    """Store the real GSLCs of a compressed SLC in its identification group."""
    with h5py.File(outname, "a") as hf:
        group = hf.require_group(f"/science/LSAR/{IDENTIFICATION_GROUP_NAME}")
        name = "source_gslc_file_list"
        if name in group:
            del group[name]
        dset = group.create_dataset(
            name,
            data=np.array([str(f) for f in source_gslc_files], dtype=object),
            dtype=h5py.string_dtype(),
        )
        dset.attrs["description"] = (
            "Names of the real (non-compressed) GSLC files, in date order, that were"
            " used to make this compressed SLC"
        )


def _write_compressed_group(
    outname: Path,
    comp_slc_file: Path,
    opera_cslc_file: Path,
    subdataset: str,
    mask_file: Optional[Path],
    qfsp_mask_file: Optional[Path],
) -> None:
    """Write one frequency group (SLC, dispersion, masks, metadata) into `outname`.

    Same names, dimensions and dtypes as the NISAR GSLC `grids/<frequency>` group.
    """
    crs = io.get_raster_crs(comp_slc_file)
    gt = io.get_raster_gt(comp_slc_file)

    # Get dimensions without loading the full array into memory
    xsize, ysize = io.get_raster_xysize(comp_slc_file)
    shape = (ysize, xsize)

    # Input metadata is stored within the GDAL "DOLPHIN" domain
    metadata_dict = io.get_raster_metadata(comp_slc_file, "DOLPHIN")
    attrs = {"units": "unitless"}
    attrs.update(metadata_dict)

    *parts, dset_name = subdataset.split("/")
    dispersion_dset_name = AMPLITUDE_DISPERSION_DSET
    group_name = "/".join(parts)
    frequency = parts[-1]
    epsg = crs.to_epsg()
    if epsg is None:
        msg = f"Could not determine an EPSG code from the CRS of {comp_slc_file}"
        raise ValueError(msg)

    # Same names as the NISAR GSLC grid group
    x_name, y_name = "xCoordinates", "yCoordinates"
    grid_mapping_dset_name = "projection"
    y_arr, x_arr = _create_yx_arrays(gt, shape)
    with h5netcdf.File(outname, mode="a", invalid_netcdf=True) as f:
        f.attrs.update(attrs)

        data_group = f.create_group(group_name)
        data_group.dimensions = {y_name: y_arr.size, x_name: x_arr.size}

        # `projection` holds the EPSG code, with CF/GeoTransform info as attributes
        proj_var = data_group.create_variable(
            grid_mapping_dset_name, (), data=epsg, dtype=np.int32
        )
        proj_var.attrs.update(crs.to_cf())
        proj_var.attrs.update({
            "epsg_code": epsg,
            "GeoTransform": " ".join(str(v) for v in gt),
            "units": "unitless",
            "long_name": "Dummy variable with geo-referencing metadata in attributes",
        })
        for name, arr in ((y_name, y_arr), (x_name, x_arr)):
            coord_var = data_group.create_variable(name, (name,), data=arr, dtype=float)
            coord_var.attrs.update({
                "standard_name": f"projection_{name[0]}_coordinate",
                "long_name": f"{name[0]} coordinate of projection",
                "units": "meters",
            })
        # gt = (x_origin, x_res, 0, y_origin, 0, y_res); y_res is negative
        data_group.create_variable(
            "xCoordinateSpacing", (), data=float(gt[1]), dtype=np.float64
        )
        data_group.create_variable(
            "yCoordinateSpacing", (), data=float(gt[5]), dtype=np.float64
        )

        # Create empty datasets; filled blockwise below to avoid allocating
        # the full (multi-GiB) arrays into memory at once.
        slc_var = data_group.create_variable(
            dset_name,
            dimensions=[y_name, x_name],
            dtype=np.complex64,
            fillvalue=np.nan + 0j,
            **HDF5_OPTS,
        )
        slc_var.attrs.update({
            **attrs,
            "long_name": "Compressed SLC",
            "description": "Compressed SLC product",
            "grid_mapping": grid_mapping_dset_name,
        })

        disp_var = data_group.create_variable(
            dispersion_dset_name,
            dimensions=[y_name, x_name],
            dtype=np.float32,
            fillvalue=np.nan,
            **HDF5_OPTS,
        )
        disp_var.attrs.update({
            "units": "unitless",
            "long_name": "Amplitude Dispersion",
            "description": "Amplitude dispersion for the compressed SLC files.",
            "grid_mapping": grid_mapping_dset_name,
        })

        if mask_file is not None:
            # Same dataset name and encoding as a GSLC `mask` (>= 1 valid, 0 invalid)
            mask_var = data_group.create_variable(
                GSLC_MASK_DSET,
                dimensions=[y_name, x_name],
                dtype=np.uint8,
                fillvalue=0,
                **HDF5_OPTS,
            )
            mask_var.attrs.update({
                "long_name": "valid sample mask",
                "description": (
                    "Combined validity mask of all the inputs used up to this"
                    " compressed SLC. 1 where valid in every input, 0 elsewhere."
                ),
                "grid_mapping": grid_mapping_dset_name,
            })

        if qfsp_mask_file is not None:
            # Same dataset name and encoding as a GSLC `inputDataExceptionMask`
            qfsp_var = data_group.create_variable(
                GSLC_EXCEPTION_MASK_DSET,
                dimensions=[y_name, x_name],
                dtype=np.uint8,
                fillvalue=0,
                **HDF5_OPTS,
            )
            qfsp_var.attrs.update({
                "long_name": "input data exception (QFSP) mask",
                "description": (
                    "Combined QFSP mask (`inputDataExceptionMask`) of all the"
                    " inputs used up to this compressed SLC. 1 where valid in"
                    " every input, 0 elsewhere."
                ),
                "grid_mapping": grid_mapping_dset_name,
            })

    # Fill both datasets one strip at a time. Strips are read (and bit-rounded) in
    # a background thread while the previous strip is compressed and written.
    def _read_strip(row_slice: slice) -> tuple[np.ndarray, np.ndarray]:
        # Band 1: complex SLC; COMPASS used `truncate_mantissa` default, 10 bits
        slc_block = io.load_gdal(comp_slc_file, band=1, rows=row_slice).astype(
            np.complex64
        )
        fast_round_mantissa(slc_block, keep_bits=10)
        # dolphin's nodata is 0: the products use NaN
        set_nodata_to_nan(slc_block)
        # Band 2: amplitude dispersion
        disp_block = io.load_gdal(comp_slc_file, band=2, rows=row_slice).real.astype(
            np.float32
        )
        fast_round_mantissa(disp_block, keep_bits=10)
        return slc_block, disp_block

    with h5py.File(outname, "a") as hf:
        slc_dset = hf[f"{group_name}/{dset_name}"]
        disp_dset = hf[f"{group_name}/{dispersion_dset_name}"]
        _fill_strips((slc_dset, disp_dset), read_strip=_read_strip, shape=shape)

    if mask_file is not None:
        import rioxarray

        with rioxarray.open_rasterio(mask_file) as da:
            mask_arr = mask_on_grid(
                da.squeeze(drop=True), y=y_arr, x=x_arr, crs_wkt=crs.to_wkt()
            )
        with h5py.File(outname, "a") as hf:
            hf[f"{group_name}/{GSLC_MASK_DSET}"][:] = mask_arr

    if qfsp_mask_file is not None:
        import rioxarray

        with rioxarray.open_rasterio(qfsp_mask_file) as da:
            qfsp_arr = mask_on_grid(
                da.squeeze(drop=True), y=y_arr, x=x_arr, crs_wkt=crs.to_wkt()
            )
        with h5py.File(outname, "a") as hf:
            hf[f"{group_name}/{GSLC_EXCEPTION_MASK_DSET}"][:] = qfsp_arr

    copy_cslc_metadata_to_compressed(opera_cslc_file, outname, frequency=frequency)


def _can_write_chunks_directly(dset: h5py.Dataset) -> bool:
    """Whether `dset` uses exactly the shuffle + gzip(4) pipeline we replicate."""
    return (
        dset.chunks is not None
        and dset.compression == "gzip"
        and dset.compression_opts == HDF5_OPTS["compression_opts"]
        and bool(dset.shuffle)
        and not dset.fletcher32
        and not dset.scaleoffset
    )


def _shuffle_deflate(chunk: np.ndarray, level: int) -> bytes:
    """Apply HDF5's shuffle filter followed by deflate to one full chunk."""
    itemsize = chunk.dtype.itemsize
    shuffled = np.ascontiguousarray(
        np.ascontiguousarray(chunk).view(np.uint8).reshape(-1, itemsize).T
    )
    return zlib.compress(shuffled, level)


def _fill_strips(
    dsets: Sequence[h5py.Dataset],
    read_strip: Any,
    shape: tuple[int, int],
    strip_rows: int = 512,
    num_threads: Optional[int] = None,
) -> None:
    """Fill `dsets` with `read_strip(row_slice)` one strip of rows at a time.

    Reading the next strip happens in a background thread, and the chunks of the
    current strip are shuffled/deflated in a thread pool (zlib releases the GIL)
    then stored with `write_direct_chunk`. The result is the same gzip(4)+shuffle
    data HDF5 would write itself. Datasets whose filters differ from that are
    written the normal h5py way (still with the background reading).

    Parameters
    ----------
    dsets : Sequence[h5py.Dataset]
        Datasets to fill, in the order `read_strip` returns arrays. They must all
        have the same chunk shape.
    read_strip : Callable[[slice], tuple[np.ndarray, ...]]
        Returns one 2D array per dataset for the given rows (all columns).
    shape : tuple[int, int]
        (rows, cols) of the datasets.
    strip_rows : int
        Rows per strip; rounded up to a multiple of the chunk height.
    num_threads : int, optional
        Threads for compression. Default is min(8, available CPUs).

    """
    nrows, ncols = shape
    chunk_rows, chunk_cols = dsets[0].chunks if dsets[0].chunks else (1, 1)
    strip_rows = -(-strip_rows // chunk_rows) * chunk_rows
    direct = all(
        _can_write_chunks_directly(d) and d.chunks == dsets[0].chunks for d in dsets
    )
    if num_threads is None:
        try:
            num_threads = len(os.sched_getaffinity(0))
        except AttributeError:
            num_threads = os.cpu_count() or 1
        num_threads = min(8, num_threads)
    level = HDF5_OPTS["compression_opts"]

    def _compress_job(args: tuple[np.ndarray, int, int, Any]) -> tuple[int, int, bytes]:
        arr, r, c, fill = args
        block = arr[r : r + chunk_rows, c : c + chunk_cols]
        if block.shape != (chunk_rows, chunk_cols):
            # Edge chunks are stored at full size, padded with the fill value
            padded = np.full((chunk_rows, chunk_cols), fill, dtype=arr.dtype)
            padded[: block.shape[0], : block.shape[1]] = block
            block = padded
        return r, c, _shuffle_deflate(block, level)

    row_slices = [
        slice(r0, min(r0 + strip_rows, nrows)) for r0 in range(0, nrows, strip_rows)
    ]
    with (
        ThreadPoolExecutor(max_workers=1) as reader,
        ThreadPoolExecutor(max_workers=num_threads) as compressor,
    ):
        pending = reader.submit(read_strip, row_slices[0]) if row_slices else None
        for i, row_slice in enumerate(row_slices):
            assert pending is not None
            arrays = pending.result()
            # Start reading the next strip while this one is compressed + written
            pending = (
                reader.submit(read_strip, row_slices[i + 1])
                if i + 1 < len(row_slices)
                else None
            )
            for dset, arr in zip(dsets, arrays, strict=True):
                if not direct:
                    dset[row_slice, :] = arr
                    continue
                fill = dset.fillvalue
                jobs = [
                    (arr, r, c, fill)
                    for r in range(0, arr.shape[0], chunk_rows)
                    for c in range(0, ncols, chunk_cols)
                ]
                for r, c, data in compressor.map(_compress_job, jobs):
                    dset.id.write_direct_chunk((row_slice.start + r, c), data)
            del arrays


def _copy_hdf5_dsets(
    source_file: Filename,
    dest_file: Filename,
    dsets_to_copy: Iterable[tuple[str, str | None]],
    prepend_str: str = "",
    error_on_missing: bool = False,
    delete_if_exists: bool = True,
) -> None:
    with open_h5_file(source_file, "r") as src, h5py.File(dest_file, "a") as dst:
        for dset_path, new_path in dsets_to_copy:
            if dset_path not in src:
                msg = f"Dataset or group {dset_path} not found in {source_file}"
                if error_on_missing:
                    raise ValueError(msg)
                else:
                    logger.warning(msg)
                    continue

            # Create parent group if it doesn't exist
            if new_path is not None:
                out_group = str(Path(new_path).parent)
            else:
                out_group = str(Path(dset_path).parent)
            dst.require_group(out_group)

            # Copy the dataset or group
            if new_path is not None:
                # If provided, use the new full path
                # Remove existing dataset/group if it exists
                if delete_if_exists and new_path in dst:
                    del dst[new_path]
                src.copy(src[dset_path], dst[out_group], name=str(Path(new_path).name))
            else:
                # Otherwise, form the name, store in same group as src
                new_name = f"{prepend_str}{Path(dset_path).name}"
                if delete_if_exists and new_name in dst[out_group]:
                    del dst[out_group][new_name]
                src.copy(src[dset_path], dst[out_group], name=new_name)


def copy_cslc_metadata_to_compressed(
    opera_cslc_file: Filename,
    output_hdf5_file: Filename,
    frequency: str = "frequencyA",
) -> None:
    """Copy orbit and metadata datasets from the input CSLC file to the compressed SLC.

    Parameters
    ----------
    opera_cslc_file : Filename
        Path to the input CSLC file.
    output_hdf5_file : Filename
        Path to the output compressed SLC file.
    frequency : str
        Frequency group (e.g. "frequencyA") whose metadata to copy.

    """
    dsets_to_copy = [
        ("/science/LSAR/GSLC/metadata/orbit", None),
        # Same location as in a GSLC, where `_frequency_to_wavelength` looks
        (f"/science/LSAR/GSLC/grids/{frequency}/centerFrequency", None),
        # ("/metadata/processing_information/input_burst_metadata/wavelength", None),
        (
            f"/science/LSAR/GSLC/metadata/sourceData/swaths/{frequency}/centerFrequency",
            None,
        ),
        # ("/metadata/processing_information/input_burst_metadata/platform_id", None),
        # ("/metadata/processing_information/input_burst_metadata/iw2_mid_range", None),
        (
            f"/science/LSAR/GSLC/metadata/sourceData/processingInformation/parameters/{frequency}/slantRange",
            None,
        ),
        ("/science/LSAR/identification/productSpecificationVersion", None),
        ("/science/LSAR/identification/productVersion", None),
        # ("/metadata/processing_information/input_burst_metadata/ipf_version", None),
        # ("/metadata/processing_information/algorithms/COMPASS_version", None),
        # ("/metadata/processing_information/algorithms/ISCE3_version", None),
        # ("/metadata/processing_information/algorithms/s1_reader_version", None),
        ("/science/LSAR/identification/zeroDopplerEndTime", None),
        ("/science/LSAR/identification/zeroDopplerStartTime", None),
        ("/science/LSAR/identification/boundingPolygon", None),
        ("/science/LSAR/identification/missionId", None),
        # ("/identification/instrument_name", None),
        ("/science/LSAR/identification/lookDirection", None),
        ("/science/LSAR/identification/trackNumber", None),
        ("/science/LSAR/identification/orbitPassDirection", None),
        ("/science/LSAR/identification/absoluteOrbitNumber", None),
        ("/science/LSAR/GSLC/metadata/orbit/orbitType", None),
    ]
    _copy_hdf5_dsets(
        source_file=opera_cslc_file,
        dest_file=output_hdf5_file,
        dsets_to_copy=dsets_to_copy,
    )
    logger.debug(f"Copied metadata from {opera_cslc_file} to {output_hdf5_file}")


def copy_cslc_metadata_to_displacement(
    reference_cslc_file: Filename,
    secondary_cslc_file: Filename,
    output_disp_file: Filename,
) -> None:
    """Copy metadata from input reference/secondary CSLC files to DISP output."""
    dsets_to_copy = [("/science/LSAR/GSLC/metadata/orbit", None)]  #          Group
    for cslc_file, prepend_str in zip(
        [reference_cslc_file, secondary_cslc_file], ["reference_", "secondary_"]
    ):
        _copy_hdf5_dsets(
            source_file=cslc_file,
            dest_file=output_disp_file,
            dsets_to_copy=dsets_to_copy,
            prepend_str=prepend_str,
        )

    # Add ones which should be same for both ref/sec
    common_dsets = [
        # ("/identification/instrument_name", None),
        ("/science/LSAR/identification/lookDirection", None),
        ("/science/LSAR/identification/trackNumber", None),
        ("/science/LSAR/identification/orbitPassDirection", None),
        # ("/identification/absolute_orbit_number", None),
        # Move this nested attribute into the `metadata/` group
        # (
        #     "/metadata/processing_information/input_burst_metadata/platform_id",
        #     "metadata/platform_id",
        # ),
        # (
        #     "/metadata/processing_information/input_burst_metadata/iw2_mid_range",
        #     "metadata/slant_range_mid_swath",
        # ),
        # Be more explicit about what these attributes mean
        # (
        #     "/metadata/processing_information/algorithms/COMPASS_version",
        #     "metadata/source_data_software_COMPASS_version",
        # ),
        # (
        #     "/metadata/processing_information/algorithms/ISCE3_version",
        #     "metadata/source_data_software_ISCE3_version",
        # ),
        # (
        #     "/metadata/processing_information/algorithms/s1_reader_version",
        #     "metadata/source_data_software_s1_reader_version",
        # ),
    ]
    _copy_hdf5_dsets(
        source_file=reference_cslc_file,
        dest_file=output_disp_file,
        dsets_to_copy=common_dsets,
    )


def create_compressed_products(
    comp_slc_dict: Mapping[str, Sequence[Path]],
    output_dir: Filename,
    cslc_file_list: Sequence[Path],
    max_workers: int = 3,
    subdataset: str = NISAR_DATASET_NAME,
    use_qfsp_mask: bool = True,
    extra_comp_slc_dicts: Optional[Mapping[str, Mapping[str, Sequence[Path]]]] = None,
) -> list[Path]:
    """Create all compressed SLC output products.

    Parameters
    ----------
    comp_slc_dict : dict[str, list[Path]]
        A dictionary mapping "" to a list of compressed SLC files.
    output_dir : Filename
        The directory to write the compressed SLC products to.
    cslc_file_list : Sequence[Path]
        Full set of input CSLCs used during processing.
        Used to pick out metadata corresponding to each compressed SLC's
        reference date.
    max_workers : int
        Number of parallel threads to use to create products.
        Default is 2.
    subdataset : str
        HDF5 path of the SLC dataset (`input_options.subdataset`), which sets the
        frequency/polarization the compressed SLCs are written under.
    use_qfsp_mask : bool
        Whether to store the combined QFSP mask (`inputDataExceptionMask`) in the
        compressed SLCs. Default is True.
    extra_comp_slc_dicts : dict[str, dict[str, list[Path]]], optional
        Compressed SLCs of other frequencies, keyed by frequency name (e.g.
        ``{"frequencyB": comp_slc_dict_freqB}``). They are written in the same
        files as `comp_slc_dict`, as a `grids/<frequency>` group of their own,
        and are matched to those by file name (the dates of the compressed SLC).
        The polarization is the one of `subdataset`.

    Returns
    -------
    list[Path]
        Paths to output compressed SLC files

    """
    *subdataset_parts, main_frequency, polarization = subdataset.split("/")

    def _make_masks(
        frequency: str, mask_dir: Path
    ) -> tuple[Optional[Path], Optional[Path]]:
        """Make the combined validity + QFSP masks of all inputs, for one frequency."""
        mask_file: Optional[Path] = None
        # Real GSLCs first: the first one sets the grid of the combined mask
        mask_inputs = sorted(
            cslc_file_list, key=lambda f: "compressed" in str(f).lower()
        )
        try:
            combined_mask = combine_gslc_masks(mask_inputs, frequency=frequency)
            mask_file = mask_dir / f"combined_gslc_mask_{frequency}.tif"
            combined_mask.rio.to_raster(mask_file, compress="LZW")
        except Exception as e:
            logger.warning(
                f"Could not make the combined {frequency} GSLC mask: {e}; compressed"
                " SLCs will not store a mask for it"
            )
            mask_file = None

        # Same for the QFSP mask, stored separately
        qfsp_mask_file: Optional[Path] = None
        if use_qfsp_mask:
            try:
                qfsp_mask = combine_gslc_masks(
                    mask_inputs, frequency=frequency, reader=read_gslc_exception_mask
                )
                qfsp_mask_file = mask_dir / f"combined_qfsp_mask_{frequency}.tif"
                qfsp_mask.rio.to_raster(qfsp_mask_file, compress="LZW")
            except Exception as e:
                logger.warning(
                    f"Could not make the combined {frequency} QFSP mask: {e};"
                    " compressed SLCs will not store a QFSP mask for it"
                )
                qfsp_mask_file = None
        return mask_file, qfsp_mask_file

    # One mask per frequency for all the compressed SLCs of this run: valid where
    # every input is valid (the masks change from one acquisition to the next).
    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".mask_") as mask_dir_name:
        mask_dir = Path(mask_dir_name)
        mask_file, qfsp_mask_file = _make_masks(main_frequency, mask_dir)
        extra_masks = {
            frequency: _make_masks(frequency, mask_dir)
            for frequency in (extra_comp_slc_dicts or {})
        }
        # Extra frequencies' compressed SLCs, by file name
        extra_files = {
            frequency: {Path(f).name: Path(f) for fs in d.values() for f in fs}
            for frequency, d in (extra_comp_slc_dicts or {}).items()
        }

        compressed_slc_infos = []
        for _, comp_slc_files in comp_slc_dict.items():
            for comp_slc_file in comp_slc_files:
                # Pick out the one that matches the current date
                ref_date = get_dates(comp_slc_file)[0]
                valid_date_files = filter_by_date(cslc_file_list, [ref_date])
                # matching_files = filter_by_burst_id(valid_date_files, burst_id)
                msg = f"Found {len(valid_date_files)} matching CSLC files for{ref_date}"
                logger.info(msg)
                logger.info(valid_date_files)

                cur_opera_cslc = valid_date_files[-1]
                # Real GSLCs of this compressed SLC: the ones between its start and
                # end dates (`compressed_<reference>_<start>_<end>`)
                _, start_date, end_date = get_dates(comp_slc_file)[:3]
                source_gslcs = sorted(
                    (
                        f
                        for f in cslc_file_list
                        if "compressed" not in Path(f).name.lower()
                        and start_date.date()
                        <= get_dates(f)[0].date()
                        <= end_date.date()
                    ),
                    key=lambda f: get_dates(f)[0],
                )
                extras = []
                for frequency, files in extra_files.items():
                    other = files.get(Path(comp_slc_file).name)
                    if other is None:
                        logger.warning(
                            f"No {frequency} compressed SLC for {comp_slc_file.name}"
                        )
                        continue
                    extra_mask, extra_qfsp = extra_masks[frequency]
                    extras.append(
                        CompressedSLCFrequency(
                            other,
                            "/".join([*subdataset_parts, frequency, polarization]),
                            extra_mask,
                            extra_qfsp,
                        )
                    )
                c = CompressedSLCInfo(
                    comp_slc_file,
                    output_dir,
                    cur_opera_cslc,
                    subdataset,
                    mask_file,
                    qfsp_mask_file,
                    tuple(extras),
                    tuple(Path(f).name for f in source_gslcs),
                )
                compressed_slc_infos.append(c)

        # executor_class = (
        #     ProcessPoolExecutor if max_workers > 1 else DummyProcessPoolExecutor
        # )
        executor_class = DummyProcessPoolExecutor
        ctx = get_context("spawn")

        with executor_class(
            max_workers=max_workers,
            mp_context=ctx,
        ) as executor:
            results = list(executor.map(process_compressed_slc, compressed_slc_infos))

    logger.info("Finished creating all compressed SLC products.")
    return results
