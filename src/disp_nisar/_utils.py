from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from multiprocessing import get_context
from pathlib import Path

import numba
import numpy as np
import shapely.ops
import xarray as xr
from dolphin import PathOrStr, io
from dolphin._types import Bbox, Filename
from dolphin.constants import SPEED_OF_LIGHT
from dolphin.interferogram import estimate_correlation_from_phase
from dolphin.unwrap import grow_conncomp_snaphu
from dolphin.utils import full_suffix
from dolphin.workflows.config import UnwrapOptions
from opera_utils._cslc import _get_dset_and_attrs
from osgeo import gdal
from shapely.geometry import LinearRing, MultiPolygon, Polygon
from tqdm.contrib.concurrent import thread_map

from ._streaming import open_h5_file

logger = logging.getLogger(__name__)

gdal.UseExceptions()


@numba.njit
def _round_bits_inplace(x: np.ndarray, mask_bits: int) -> None:
    """Round-to-nearest-even the low `mask_bits` of int32-viewed float32 values."""
    mask = (np.int32(-1) >> mask_bits) << mask_bits
    half_quantum = (np.int32(1) << (mask_bits - 1)) - 1
    for i in range(x.size):
        v = x[i]
        v += ((v >> mask_bits) & 1) + half_quantum
        x[i] = v & mask


def fast_round_mantissa(z: np.ndarray, keep_bits: int = 10) -> None:
    """Zero out mantissa bits of a float32/complex64 array in place.

    Gives the same result as `dolphin.io.round_mantissa`, in one pass with no
    temporaries (much faster on large strips). Other dtypes use dolphin's version.
    """
    if z.dtype not in (np.float32, np.complex64) or not z.flags.c_contiguous:
        io.round_mantissa(z, keep_bits=keep_bits)
        return
    if not 0 <= keep_bits < 23:
        io.round_mantissa(z, keep_bits=keep_bits)  # keeps its own validation
        return
    as_int = z.view(np.float32).reshape(-1).view(np.int32)
    _round_bits_inplace(as_int, 23 - keep_bits)


def set_nodata_to_nan(arr: np.ndarray) -> int:
    """Set every zero and non-finite value of a float/complex array to NaN, in place.

    dolphin marks nodata with 0 (and NaN), while the products use NaN. For a complex
    array the whole sample becomes NaN (`nan+0j`, the fill value of the SLC datasets).

    Parameters
    ----------
    arr : np.ndarray
        float or complex array, modified in place.

    Returns
    -------
    int
        Number of samples set to NaN (including those that already were).

    """
    invalid = ~np.isfinite(arr) | (arr == 0)
    arr[invalid] = np.nan
    return int(invalid.sum())


def _update_snaphu_conncomps(
    timeseries_paths: Sequence[Path],
    stitched_cor_paths: Sequence[Path],
    mask_filename: PathOrStr,
    unwrap_options: UnwrapOptions,
    nlooks: int,
    max_workers: int = 2,
) -> list[Path]:
    """Recompute connected components from SNAPHU after a timeseries inversion.

    `timeseries_paths` contains the post-inversion rasters, one per secondary date.

    Parameters
    ----------
    timeseries_paths : list[Path]
        list of paths to the timeseries files.
    stitched_cor_paths : list[Path]
        list of paths to the pseuedo-correlation rasters.
    mask_filename : PathOrStr
        Path to a binary mask matching shape of `timeseries_paths`.
    unwrap_options : [dolphin.workflows.config.UnwrapOptions][]
        Configuration object containing unwrapping options.
    nlooks : int
        Effective number of looks used to make correlation.
    max_workers : int
        Number of parallel files to process.
        Default is 2.

    Returns
    -------
    list[Path]
        list of updated connected component paths.

    """
    args_list = [
        (idx, unw_f, cor_f, nlooks, mask_filename, unwrap_options)
        for idx, (unw_f, cor_f) in enumerate(zip(timeseries_paths, stitched_cor_paths))
    ]

    mp_context = get_context("spawn")
    with mp_context.Pool(max_workers) as pool:
        return list(pool.map(_regrow, args_list))


def _regrow(args: tuple[int, Path, Path, int, PathOrStr, UnwrapOptions]) -> Path:
    scratch_idx, unw_f, cor_f, nlooks, mask_filename, unwrap_options = args
    new_path = grow_conncomp_snaphu(
        unw_filename=unw_f,
        corr_filename=cor_f,
        nlooks=nlooks,
        mask_filename=mask_filename,
        cost=unwrap_options.snaphu_options.cost,
        scratchdir=unwrap_options._directory / f"scratch{scratch_idx}",
    )
    return new_path


def _update_spurt_conncomps(
    timeseries_paths: Sequence[Path],
    template_conncomp_path: Path,
) -> list[Path]:
    """Recompute connected components from spurt after a timeseries inversion.

    Since spurt uses one file computed from `ndimage.label`, we just need to
    rename an example to be the same as the timeseries rasters.

    Parameters
    ----------
    timeseries_paths : list[Path]
        list of paths to the timeseries files.
    template_conncomp_path : Path
        One connected component paths from the spurt unwrapping.
        Only one is needed while spurt uses only a single mask for pixel selection.

    Returns
    -------
    list[Path]
        list of updated connected component paths.

    """
    new_conncomp_paths: list[Path] = []
    for ts_p in timeseries_paths:
        new_name = template_conncomp_path.parent / str(ts_p.name).replace(
            full_suffix(ts_p), full_suffix(template_conncomp_path)
        )
        try:
            shutil.copy(template_conncomp_path, new_name)
        except shutil.SameFileError:
            pass
        new_conncomp_paths.append(new_name)
    return new_conncomp_paths


def _create_correlation_images(
    ts_filenames: Sequence[PathOrStr],
    wavelength: float,
    window_size: tuple[int, int] = (11, 11),
    keep_bits: int = 8,
    num_workers: int = 3,
) -> list[Path]:
    path_tuples: list[tuple[Path, Path]] = []
    output_paths: list[Path] = []
    for fn in ts_filenames:
        ifg_path = Path(fn)
        cor_path = ifg_path.with_suffix(".cor.tif")
        output_paths.append(cor_path)
        if cor_path.exists():
            logger.info(f"Skipping existing interferometric correlation for {ifg_path}")
            continue
        path_tuples.append((ifg_path, cor_path))

    def process_ifg(args):
        ifg_path, cor_path = args
        logger.debug(f"Estimating correlation for {ifg_path}, writing to {cor_path}")
        disp = io.load_gdal(ifg_path)

        METERS_TO_RADIANS = (-4 * np.pi) / wavelength
        disp_rad = disp * METERS_TO_RADIANS

        cor = estimate_correlation_from_phase(disp_rad, window_size=window_size)
        if keep_bits:
            io.round_mantissa(cor, keep_bits=keep_bits)

        io.write_arr(
            arr=cor,
            output_name=cor_path,
            like_filename=ifg_path,
            driver="GTiff",
        )

    thread_map(
        process_ifg,
        path_tuples,
        max_workers=num_workers,
        desc="Estimating correlations",
    )

    return output_paths


def extract_footprint(raster_path: PathOrStr, simplify_tolerance: float = 0.01) -> str:
    """Extract a simplified footprint from a raster file.

    This function opens a raster file, extracts its footprint, simplifies it,
    and returns the a Polygon from the exterior ring as a WKT string.

    Parameters
    ----------
    raster_path : str
        Path to the input raster file.
    simplify_tolerance : float, optional
        Tolerance for simplification of the footprint geometry.
        Default is 0.01.

    Returns
    -------
    str
        WKT string representing the simplified exterior footprint
        in EPSG:4326 (lat/lon) coordinates.

    Notes
    -----
    This function uses GDAL to open the raster and extract the footprint,
    and Shapely to process the geometry.

    """
    from os import fspath

    import shapely
    from osgeo import gdal

    # Extract the footprint as WKT string (don't save)
    wkt = gdal.Footprint(
        None,
        fspath(raster_path),
        format="WKT",
        dstSRS="EPSG:4326",
        simplify=simplify_tolerance,
    )

    # Convert WKT to Shapely geometry, extract exterior, and convert back to Polygon WKT
    in_multi = shapely.from_wkt(wkt)

    # This may have holes; get the exterior
    # Largest polygon should be first in MultiPolygon returned by GDAL
    footprint = shapely.Polygon(in_multi.geoms[0].exterior)
    # Split on antimeridian and return the WKT string
    return split_on_antimeridian(footprint).wkt


def split_on_antimeridian(polygon: Polygon) -> MultiPolygon:
    """Split `polygon` if it crosses the antimeridian (180°).

    Source:
    https://github.com/nasa/opera-sds-pcm/blob/a5a3db25be462e7955e5de06d6f9d1d8236a1ef2/util/geo_util.py#L265
    (where it is `check_dateline`, as it is in isce3)

    Parameters
    ----------
    polygon : shapely.geometry.Polygon
        Input polygon.

    Returns
    -------
    MultiPolygon
        A MultiPolygon containing 1 or 2 `.geoms`:
        The input polygon if it didn't cross the antimeridian, or
        two polygons otherwise (one on either side of the antimeridian).

    """
    x_min, _, x_max, _ = polygon.bounds

    # Check antimeridian crossing
    if (x_max - x_min > 180.0) or (x_min <= 180.0 <= x_max):
        antimeridian = shapely.wkt.loads("LINESTRING( 180.0 -90.0, 180.0 90.0)")

        # build new polygon with all longitudes between 0 and 360
        x, y = polygon.exterior.coords.xy
        new_x = (k + (k <= 0.0) * 360 for k in x)
        new_ring = LinearRing(zip(new_x, y))

        # Split input polygon
        # (https://gis.stackexchange.com/questions/232771/splitting-polygon-by-linestring-in-geodjango_)
        merged_lines = shapely.ops.linemerge([antimeridian, new_ring])
        border_lines = shapely.ops.unary_union(merged_lines)
        decomp = shapely.ops.polygonize(border_lines)

        polys = list(decomp)

        for polygon_count in range(len(polys)):
            x, y = polys[polygon_count].exterior.coords.xy
            # if there are no longitude values above 180, continue
            if not any(k > 180 for k in x):
                continue

            # otherwise, wrap longitude values down by 360 degrees
            x_wrapped_minus_360 = np.asarray(x) - 360
            polys[polygon_count] = Polygon(zip(x_wrapped_minus_360, y))

    else:
        # If antimeridian is not crossed, treat input polygon as list
        polys = [polygon]

    return MultiPolygon(polys)


def _convert_meters_to_radians(
    timeseries_paths: Sequence[Path], wavelength: float
) -> list[Path]:
    """Copy over .tif, rescaling units from meters to radians."""
    output_files: list[Path] = []
    METERS_TO_RADIANS = (-4 * np.pi) / wavelength

    for in_path in timeseries_paths:
        out_path = in_path.with_suffix(".radians.tif")
        io.write_arr(
            arr=METERS_TO_RADIANS * io.load_gdal(in_path),
            like_filename=in_path,
            output_name=out_path,
        )
        output_files.append(out_path)
    return output_files


def get_nisar_frame_bbox(
    cslc_file: PathOrStr,
    frequency: str = "frequencyA",
    polarization: str = "HH",  # noqa: ARG001
) -> tuple[int, Bbox]:
    """Extract the EPSG code and bounding box from a NISAR CSLC file.

    Parameters
    ----------
    cslc_file : Path
        path to the NISAR CSLC file (.h5 or .hdf5)
    frequency : str
        Frequency band to use (default: "frequencyA")
    polarization : str
        Polarization to use (default: "HH")

    Returns
    -------
    tuple[int, Bbox]
        (EPSG code, Bounding box)

    Raises
    ------
    ValueError: If required metadata is missing

    """
    if Path(cslc_file).suffix in {".h5", ".hdf5"}:
        # Read CRS and bounds directly from NISAR HDF5 metadata
        with open_h5_file(cslc_file, "r") as h5f:
            grid_group = h5f[f"science/LSAR/GSLC/grids/{frequency}"]
            epsg = int(grid_group["projection"][()])

            x_coords = grid_group["xCoordinates"][:]
            y_coords = grid_group["yCoordinates"][:]
            x_spacing = float(grid_group["xCoordinateSpacing"][()])
            y_spacing = float(grid_group["yCoordinateSpacing"][()])

            # Compute bounds (left, bottom, right, top)
            bounds = (
                float(x_coords.min()) - abs(x_spacing) / 2,
                float(y_coords.min()) - abs(y_spacing) / 2,
                float(x_coords.max()) + abs(x_spacing) / 2,
                float(y_coords.max()) + abs(y_spacing) / 2,
            )
    else:
        # Alternative format handling (non-NISAR HDF5)
        with open_h5_file(cslc_file, "r") as src:
            epsg = src["data"]["spatial_ref"][()]
            data = src["data"]

            bounds = (
                data["x"][()].min(),
                data["y"][()].min(),
                data["x"][()].max(),
                data["y"][()].max(),
            )

    return epsg, Bbox(*bounds)


def _frequency_to_wavelength(frequency: str, gslc_file: Filename) -> float:
    import re

    from opera_utils import is_remote_url
    from opera_utils._remote import open_h5 as open_remote_h5

    dset = f"/science/LSAR/GSLC/grids/{frequency}/centerFrequency"
    file_str = str(gslc_file)
    # Normalize malformed URLs missing one slash (e.g., https:/ -> https://)
    file_str = re.sub(r"^(https?|s3):/(?!/)", r"\1://", file_str)

    if is_remote_url(file_str):
        with open_remote_h5(file_str) as hf:
            center_frequency = float(hf[dset][()])
    else:
        center_frequency = _get_dset_and_attrs(filename=file_str, dset_name=dset)[0]
    wavelength = SPEED_OF_LIGHT / center_frequency
    return wavelength


def _intersect_masks(
    mask_filenames: list[Filename],
    output_filename: Filename | None = None,
) -> Path:
    """Create an intersect mask from `mask_filenames`.

    Parameters
    ----------
    mask_filenames : list[PathOrStr]`
        The file path of the existing mask files. This masks specifies pixels that
        are valid (1) or invalid (0).
    output_filename : PathOrStr, optional, default=None
        The file path where the combined mask will be saved.
        If None, creates "combined_mask.tif" in the same directory as `mask_filename`

    Returns
    -------
    Path
        The path to the created intersected mask file.

    """
    if not mask_filenames:
        raise ValueError("The list of mask filenames cannot be empty.")

    # Resolve input paths
    input_paths = [Path(f) for f in mask_filenames]

    # Read and intersect masks
    combined_mask = None

    for mask_filename in input_paths:
        mask_data = io.load_gdal(mask_filename).astype(bool)
        # Logical AND operation
        if combined_mask is not None:
            combined_mask = combined_mask & mask_data
        else:
            combined_mask = mask_data

    if output_filename is None:
        output_filename = Path(mask_filename).parent / "combined_mask.tif"
    io.write_arr(
        like_filename=mask_filename, arr=combined_mask, output_name=output_filename
    )
    return Path(output_filename)


def gslc_pixel_spacing(
    gslc_file: Filename,
    frequency: str = "frequencyA",
) -> tuple[float, float]:
    """Read pixel spacing (y, x) in metres from a GSLC HDF5 file.

    Parameters
    ----------
    gslc_file : Filename
        Path to a NISAR GSLC HDF5 file.
    frequency : str
        Frequency band group, e.g. ``"frequencyA"`` or ``"frequencyB"``.

    Returns
    -------
    tuple[float, float]
        ``(y_spacing, x_spacing)`` in metres, both positive.

    """
    group = f"/science/LSAR/GSLC/grids/{frequency}"
    with xr.open_dataset(
        gslc_file, group=group, decode_timedelta=True, phony_dims="sort"
    ) as ds:
        y_spacing = abs(float(ds["yCoordinateSpacing"].values))
        x_spacing = abs(float(ds["xCoordinateSpacing"].values))
    return y_spacing, x_spacing


def half_window_to_resolution(
    half_window: tuple[int, int],
    gslc_file: Filename,
    frequency: str = "frequencyA",
) -> tuple[float, float]:
    """Full window extent in metres: ``(2 * half + 1) * pixel_spacing``.

    Parameters
    ----------
    half_window : tuple[int, int]
        ``(half_row, half_col)`` half-window sizes in pixels.
    gslc_file : Filename
        Path to a NISAR GSLC HDF5 file.
    frequency : str
        Frequency band, e.g. ``"frequencyA"`` or ``"frequencyB"``.

    Returns
    -------
    tuple[float, float]
        ``(y_extent, x_extent)`` in metres.

    """
    y_spacing, x_spacing = gslc_pixel_spacing(gslc_file, frequency=frequency)
    half_row, half_col = half_window
    return (2 * half_row + 1) * y_spacing, (2 * half_col + 1) * x_spacing


def strides_to_resolution(
    strides: tuple[int, int],
    gslc_file: Filename,
    frequency: str = "frequencyA",
) -> tuple[float, float]:
    """Convert dolphin strides to output pixel spacing in metres.

    Parameters
    ----------
    strides : tuple[int, int]
        ``(row_stride, col_stride)`` — number of input pixels per output pixel.
    gslc_file : Filename
        Path to a NISAR GSLC HDF5 file.
    frequency : str
        Frequency band, e.g. ``"frequencyA"`` or ``"frequencyB"``.

    Returns
    -------
    tuple[float, float]
        ``(y_spacing, x_spacing)`` of the output grid in metres.

    """
    y_spacing, x_spacing = gslc_pixel_spacing(gslc_file, frequency=frequency)
    row_stride, col_stride = strides
    return row_stride * y_spacing, col_stride * x_spacing


def phase_similarity_resolution(
    gslc_file: Filename,
    search_radius: int = 11,
    frequency: str = "frequencyA",
) -> tuple[float, float]:
    """Resolution of the phase similarity output in metres.

    Uses dolphin's sequential default ``search_radius=11``;
    full window = ``(2 * search_radius + 1)`` pixels in each direction.

    Parameters
    ----------
    gslc_file : Filename
        Path to a NISAR GSLC HDF5 file.
    search_radius : int
        Half-size of the similarity search window.
    frequency : str
        Frequency band, e.g. ``"frequencyA"`` or ``"frequencyB"``.

    Returns
    -------
    tuple[float, float]
        ``(y_extent, x_extent)`` in metres.

    """
    y_spacing, x_spacing = gslc_pixel_spacing(gslc_file, frequency=frequency)
    window = 2 * search_radius + 1
    return window * y_spacing, window * x_spacing


def max_shp_pixels(half_window: tuple[int, int]) -> int:
    """Maximum number of SHP pixels in a half-window neighbourhood.

    Full window = ``(2*half_row+1) x (2*half_col+1)``, minus the centre pixel.

    Parameters
    ----------
    half_window : tuple[int, int]
        ``(half_row, half_col)`` half-window sizes in pixels.

    Returns
    -------
    int
        Total number of neighbour pixels (excluding centre).

    """
    half_row, half_col = half_window
    return (2 * half_row + 1) * (2 * half_col + 1) - 1
