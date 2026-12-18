from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import numpy as np
from dolphin import PathOrStr, io, stitching
from dolphin._log import log_runtime, setup_logging
from dolphin.io import VRTStack
from dolphin.masking import STACK_NODATA_MASK_NAME
from dolphin.unwrap._utils import create_combined_mask
from dolphin.utils import DummyProcessPoolExecutor, full_suffix, get_max_memory_usage
from dolphin.workflows.config import DisplacementWorkflow
from dolphin.workflows.displacement import OutputPaths
from dolphin.workflows.displacement import run as run_displacement
from opera_utils import get_dates, group_by_date, is_remote_url

from disp_nisar import __version__, product
from disp_nisar._log import InputValidationError
from disp_nisar._masking import (
    combine_gslc_masks,
    create_mask_from_distance,  # , create_layover_shadow_masks
    read_gslc_exception_mask,
)
from disp_nisar._ps import precompute_ps
from disp_nisar._reference import ReferencePoint, read_reference_point
from disp_nisar._remote_input import trim_staged_slc_arrays
from disp_nisar._utils import (
    _convert_meters_to_radians,
    _create_correlation_images,
    _frequency_to_wavelength,
    _intersect_masks,
    _update_snaphu_conncomps,
    _update_spurt_conncomps,
)
from disp_nisar.ionosphere import get_ionosphere_phase_screen
from disp_nisar.ionosphere.options import IonosphereOptions
from disp_nisar.pge_runconfig import AlgorithmParameters, RunConfig

logger = logging.getLogger(__name__)

__all__ = ["InputValidationError"]


@log_runtime
def run(
    cfg: DisplacementWorkflow,
    pge_runconfig: RunConfig,
    debug: bool = False,
) -> None:
    """Run the displacement workflow on a stack of SLCs.

    Parameters
    ----------
    cfg : DisplacementWorkflow
        `DisplacementWorkflow` object for controlling the workflow.
    pge_runconfig : RunConfig
        PGE-specific metadata for the output product.
    debug : bool, optional
        Enable debug logging.
        Default is False.

    """
    cfg.work_directory.mkdir(exist_ok=True, parents=True)
    setup_logging(logger_name="disp_nisar", debug=debug, filename=cfg.log_file)
    # Save the start for a metadata field
    processing_start_datetime = datetime.now(timezone.utc)

    main_diff_options = _get_main_diff_options(pge_runconfig)

    # Add a check to fail if passed duplicate dates area passed
    _assert_no_duplicate_dates(cfg.cslc_file_list)
    _assert_compressed_slcs_consecutive(cfg.cslc_file_list)

    # Fail fast on a malformed input stack before the expensive workflow runs.
    # `run_input_prechecks` (default true) gates every numbered check; 2001 is
    # gated in `RunConfig.to_workflow`, which has already run by this point.
    if pge_runconfig.run_input_prechecks:
        _assert_no_compressed_slc_conflicts(
            cfg.cslc_file_list, pge_runconfig.primary_executable.product_type
        )
        if pge_runconfig.primary_executable.product_type == "DISP_NISAR_FORWARD":
            _assert_forward_mode_compressed(cfg.cslc_file_list)
        _assert_no_large_temporal_gaps(cfg.cslc_file_list)
        _assert_compressed_slcs_have_frequency_b(cfg.cslc_file_list)
    else:
        logger.warning(
            "run_input_prechecks is false: skipping input-validation prechecks"
            " 1000-2001. A malformed input GSLC list will now fail inside the"
            " workflow, or not at all."
        )

    # Handle forward mode - get second to last date for re-referencing
    gslc_dates = [get_dates(f)[0] for f in cfg.cslc_file_list]
    sorted_dates = sorted([d for d in gslc_dates if d is not None])
    second_to_last_date = sorted_dates[-2]
    # Strip timezones defensively
    second_to_last_date = second_to_last_date.replace(tzinfo=None)

    if pge_runconfig.primary_executable.product_type == "DISP_NISAR_FORWARD":
        if (
            last_processed := pge_runconfig.input_file_group.last_processed
        ) is not None:
            last_processed = last_processed.replace(tzinfo=None)
            if abs(last_processed - second_to_last_date).total_seconds() > 24 * 3600:
                raise ValueError(
                    "last_processed is set, more than 24 hours away from the"
                    " second-to-last. This is not allowed for forward mode."
                )
        else:
            pge_runconfig.input_file_group.last_processed = (
                second_to_last_date + timedelta(days=1)
            )

    algorithm_parameters = AlgorithmParameters.from_yaml(
        pge_runconfig.dynamic_ancillary_file_group.algorithm_parameters_file
    )
    # Whether to use the QFSP mask (`inputDataExceptionMask`) of the GSLCs
    use_qfsp_mask = algorithm_parameters.use_qfsp_mask

    # Get the first non-compressed CSLC file for mask generation
    first_non_compressed = next(
        (f for f in cfg.cslc_file_list if "compressed" not in f.name.lower()),
        cfg.cslc_file_list[0],
    )

    # Build a layover/shadow mask from the GSLC radarGrid datacubes + DEM.
    # This replaces the OPERA-CSLC nodata-mask path (which doesn't apply to
    # NISAR) and gives wrapped_phase a real per-frame mask.
    dem_file = pge_runconfig.dynamic_ancillary_file_group.dem_file
    # The layover/shadow mask must NOT be applied in phase linking (it would also
    # mask the compressed SLCs). Keep it out of `cfg.layover_shadow_mask_files`
    # (which dolphin uses for PS selection + phase linking) and only apply it to
    # the unwrapping mask, through `_prepare_masks`.
    layover_shadow_mask_file: Path | None = (
        Path(cfg.layover_shadow_mask_files[0])
        if cfg.layover_shadow_mask_files
        else None
    )
    cfg.layover_shadow_mask_files = []
    if dem_file is not None and layover_shadow_mask_file is None:
        from disp_nisar._geometry import prepare_geometry_layers

        geometry_dir = cfg.work_directory / "geometry"
        try:
            template_raster = _build_frame_template(
                first_non_compressed,
                frequency=(
                    pge_runconfig.input_file_group.frequency
                    if isinstance(pge_runconfig.input_file_group.frequency, str)
                    else pge_runconfig.input_file_group.frequency.value
                ),
                output_path=geometry_dir / "frame_template.tif",
            )
            geometry_layers = prepare_geometry_layers(
                gslc_path=first_non_compressed,
                dem_path=dem_file,
                output_dir=geometry_dir,
                template_raster=template_raster,
                n_workers=cfg.worker_settings.n_parallel_bursts or 4,
            )
            layover_shadow_mask_file = Path(geometry_layers["layover_shadow_mask"])
            cfg.correction_options.geometry_files = [
                geometry_layers["incidence_angle"],
                geometry_layers["los_east"],
                geometry_layers["los_north"],
            ]
            logger.info(
                f"Layover/shadow mask: {geometry_layers['layover_shadow_mask']}"
            )
        except Exception as e:
            logger.warning(
                f"Failed to prepare layover/shadow mask: {e}; continuing without it"
            )
    elif dem_file is None:
        logger.info(
            "No DEM provided in dynamic_ancillary_file_group; skipping layover/shadow"
            " mask generation"
        )

    _prepare_masks(
        cfg,
        pge_runconfig,
        frequency=(
            pge_runconfig.input_file_group.frequency
            if isinstance(pge_runconfig.input_file_group.frequency, str)
            else pge_runconfig.input_file_group.frequency.value
        ),
        use_qfsp_mask=use_qfsp_mask,
        layover_shadow_mask=layover_shadow_mask_file,
    )

    # One nodata mask for the whole frequencyA stack, used by the PS selection and
    # by phase linking of every block
    _prepare_nodata_mask(cfg)

    if any("compressed" in f.name.lower() for f in cfg.cslc_file_list):
        # If we are passed Compressed SLCs, combine the old amplitudes with the
        # current real SLCs for a better estimate of amplitude dispersion for PS/SHPs
        logger.info("Combining old amplitudes with current SLCs")
        combined_dispersion_files, combined_mean_files = precompute_ps(cfg=cfg)
        cfg.amplitude_dispersion_files = combined_dispersion_files
        cfg.amplitude_mean_files = combined_mean_files
    else:
        # This is the first ministack: The amplitude estimation will be weak.
        # Drop the PS threshold to a conservative number to avoid false positives
        cfg.ps_options.amp_dispersion_threshold = 0.15

    # Run dolphin's displacement workflow
    # Note: For NISAR, there's no stitching needed since it's one huge frame
    out_paths = run_displacement(cfg=cfg, debug=debug, raise_on_empty=False)

    # Phase link frequencyB right after frequencyA, whichever ionosphere workflow
    # follows: both frequencies' compressed SLCs are stored in the products.
    # Unwrapping/inversion of freqB stay where each workflow runs them.
    ionosphere_workflow = _ionosphere_workflow(pge_runconfig, main_diff_options)
    cfg_freqB = _setup_freq_b_workflow(
        cfg, pge_runconfig, ionosphere_workflow, use_qfsp_mask, layover_shadow_mask_file
    )
    # Only phase linking + stitching: dolphin returns before unwrapping.
    unwrap_freqB = cfg_freqB.unwrap_options.run_unwrap
    inversion_freqB = cfg_freqB.timeseries_options.run_inversion
    velocity_freqB = cfg_freqB.timeseries_options.run_velocity
    cfg_freqB.unwrap_options.run_unwrap = False
    cfg_freqB.timeseries_options.run_inversion = False
    cfg_freqB.timeseries_options.run_velocity = False
    logger.info(f"Phase linking frequencyB in {cfg_freqB.work_directory}")
    out_paths_freqB_pl = run_displacement(
        cfg=cfg_freqB, debug=debug, raise_on_empty=False
    )
    # Back to what the ionosphere workflow asked for
    cfg_freqB.unwrap_options.run_unwrap = unwrap_freqB
    cfg_freqB.timeseries_options.run_inversion = inversion_freqB
    cfg_freqB.timeseries_options.run_velocity = velocity_freqB
    comp_slc_dict_freqB = out_paths_freqB_pl.comp_slc_dict

    assert out_paths.timeseries_paths is not None
    assert out_paths.timeseries_residual_paths is not None

    # The block outputs have been stitched into full-frame rasters; everything
    # downstream (timeseries, ionosphere, create_products) reads those.
    # _prune_block_dirs(cfg.work_directory)

    # Handle forward mode re-referencing
    is_forward = pge_runconfig.primary_executable.product_type == "DISP_NISAR_FORWARD"
    # `forward_redo_reference: false` arrives here as dolphin's anchor flag.
    anchored = getattr(cfg.interferogram_network, "compressed_reference_anchor", False)
    if is_forward and anchored:
        logger.info("Keeping the time series referenced to the compressed SLC epoch")
    elif is_forward:
        from dolphin.timeseries import _redo_reference

        logger.info(f"Re-referencing time series rasters {out_paths.timeseries_paths}")
        logger.info(f"Setting output reference to {second_to_last_date}")
        final_ts_paths, final_residual_paths = _redo_reference(
            out_paths.timeseries_paths,
            out_paths.timeseries_residual_paths,
            second_to_last_date,
            bad_pixel_mask=np.ma.nomask,
        )
        out_paths.timeseries_paths = final_ts_paths
        out_paths.timeseries_residual_paths = final_residual_paths

    # Preserve the full network before product-date filtering.
    full_out_paths = out_paths

    # Filter by last processed date
    if last_processed := pge_runconfig.input_file_group.last_processed:
        logger.info(f"Filtering outputs before {last_processed}")
        logger.info(f"Before filtering: {len(out_paths.timeseries_paths)} outputs")
        out_paths = _filter_before_last_processed(out_paths, last_processed)
        logger.info(f"After filtering: {len(out_paths.timeseries_paths)} outputs")

    # Obtain wavelength based on frequency
    wavelength = _frequency_to_wavelength(
        pge_runconfig.input_file_group.frequency, first_non_compressed
    )

    # IONOSPHERE
    if main_diff_options is not None:
        out_paths.ionospheric_corrections = _run_main_diff_workflow(
            cfg,
            cfg_freqB,
            full_out_paths,
            out_paths_freqB_pl,
            out_paths.timeseries_paths,
            main_diff_options,
        )
    elif not pge_runconfig.dynamic_ancillary_file_group.gunw_files:
        from disp_nisar.ionosphere import (
            get_center_frequencies,
            run_ionosphere_estimation,
        )

        # if GUNW are not specified, run splitspectrum based on freq.A/B
        # (cfg_freqB was set up, and phase linked, right after freqA)
        # Phase linking and stitching are done: dolphin skips them when it finds
        # their outputs, and runs the unwrapping and timeseries here.
        out_paths_freqB = run_displacement(
            cfg=cfg_freqB, debug=debug, raise_on_empty=False
        )

        assert out_paths_freqB.timeseries_paths is not None
        assert out_paths_freqB.timeseries_residual_paths is not None

        if pge_runconfig.primary_executable.product_type == "DISP_NISAR_FORWARD":
            from dolphin.timeseries import _redo_reference

            logger.info(
                f"Re-referencing time series rasters {out_paths_freqB.timeseries_paths}"
            )
            logger.info(f"Setting output reference to {second_to_last_date}")
            _redo_reference(
                out_paths_freqB.timeseries_paths,
                out_paths_freqB.timeseries_residual_paths,
                second_to_last_date,
                bad_pixel_mask=np.ma.nomask,
            )

        # freqB's compressed SLCs are saved in the products, so any pruning of its
        # per-block trees has to keep `comp_slc_dict_freqB`.
        # _prune_block_dirs(cfg_freqB.work_directory, comp_slc_dict_freqB files)

        # Run split-spectrum ionosphere estimation for freq.B and freq.A
        # use runconfigs as input to run_ionosphere_estimation.
        f_A, f_B = get_center_frequencies(first_non_compressed)
        out_paths.ionospheric_corrections = [
            iono_path
            for _, iono_path, _ in run_ionosphere_estimation(
                ts_dir_A=cfg.work_directory / "timeseries",  # TODO: use out_paths
                ts_dir_B=cfg_freqB.work_directory / "timeseries",
                out_dir=cfg.work_directory / "ionosphere",
                output_timeseries_paths=out_paths.timeseries_paths,
                f_A=f_A,
                f_B=f_B,
                smooth_sigma=5.0,  # expose smoothing as a parameter.
            )
        ]
    else:
        # Read the ionosphere phase screen for timeseries from GUNW files
        out_paths.ionospheric_corrections = get_ionosphere_phase_screen(
            pge_runconfig.dynamic_ancillary_file_group.gunw_files,
            out_paths.timeseries_paths,
            frequency=pge_runconfig.input_file_group.frequency,
            polarization=pge_runconfig.input_file_group.polarization,
        )

    # The displacement workflows (freqA above, and freqB for split-spectrum)
    # have now consumed the input SLC arrays. create_products only reads
    # metadata/coordinates, so reclaim disk by stripping the heavy SLC pixel
    # arrays from any GSLCs we staged (user-provided originals are left alone).
    polarization = pge_runconfig.input_file_group.polarization
    if not isinstance(polarization, str):
        polarization = polarization.value
    trim_staged_slc_arrays(
        cfg.cslc_file_list,
        stage_dir=pge_runconfig.product_path_group.scratch_path / "stage_inputs",
        frequencies=("frequencyA", "frequencyB"),
        polarization=polarization,
    )

    # Note: move correcting nominal displacement with ionosphere inside the
    # create_products function, or just pulling it out from iono_corrected dir
    create_products(
        out_paths=out_paths,
        cfg=cfg,
        pge_runconfig=pge_runconfig,
        wavelength=wavelength,
        processing_start_datetime=processing_start_datetime,
        comp_slc_dict_freqB=comp_slc_dict_freqB,
    )

    logger.info(f"Product type: {pge_runconfig.primary_executable.product_type}")
    logger.info(f"Product version: {pge_runconfig.product_path_group.product_version}")
    max_mem = get_max_memory_usage(units="GB")
    logger.info(f"Maximum memory usage: {max_mem:.2f} GB")
    logger.info(f"Config file dolphin version: {cfg._dolphin_version}")
    logger.info(f"Current running disp_nisar version: {__version__}")


def _ionosphere_workflow(
    pge_runconfig: RunConfig, main_diff_options: IonosphereOptions | None
) -> str:
    """Name the ionosphere workflow of this run: main_diff, main_side or gunw."""
    if main_diff_options is not None:
        return "main_diff"
    if pge_runconfig.dynamic_ancillary_file_group.gunw_files:
        return "gunw"
    return "main_side"


# Scratch folder suffix of the frequencyB workflow, per ionosphere workflow
_FREQB_SCRATCH_SUFFIX = {
    "main_diff": "_freqB_main_diff",
    "main_side": "_freqB",
    "gunw": "_freqB_gunw",
}


def _setup_freq_b_workflow(
    cfg: DisplacementWorkflow,
    pge_runconfig: RunConfig,
    ionosphere_workflow: str,
    use_qfsp_mask: bool,
    layover_shadow_mask: Path | None = None,
) -> DisplacementWorkflow:
    """Build the frequencyB workflow, on the same area as `cfg` (frequencyA)."""
    cfg_freqB = pge_runconfig.to_workflow(
        frequency="frequencyB",
        scratch_suffix=_FREQB_SCRATCH_SUFFIX[ionosphere_workflow],
    )
    # Mirror freqA spatial extent so freqB processes the same area
    # pge_runconfig.py:521-523 always overwrites bounds from the frame_id lookup
    cfg_freqB.output_options.bounds = cfg.output_options.bounds
    cfg_freqB.output_options.bounds_epsg = cfg.output_options.bounds_epsg
    cfg_freqB.output_options.epsg = cfg.output_options.epsg
    # Do NOT pass the freqA (row, col) to freqB: freqB is on a different grid
    # (different stride/posting), so the same indices point to a different
    # place on the ground (and can land on an all-NaN area, which zeroes the
    # whole freqB timeseries). Let dolphin pick a valid freqB reference;
    # `estimate_pair_ionosphere` re-references freqB to the freqA reference
    # point geographically after resampling onto the freqA grid.
    cfg_freqB.timeseries_options.reference_point = None

    if ionosphere_workflow == "main_side":
        # Build the GSLC/QFSP/water masks on the freqB grid (same steps as freqA).
        # main_diff builds its own masks, and the GUNW run never unwraps freqB.
        _prepare_masks(
            cfg_freqB,
            pge_runconfig,
            frequency="frequencyB",
            use_qfsp_mask=use_qfsp_mask,
            layover_shadow_mask=layover_shadow_mask,
        )

    # One nodata mask for the whole frequencyB stack (its own grid)
    _prepare_nodata_mask(cfg_freqB)

    if any("compressed" in f.name.lower() for f in cfg_freqB.cslc_file_list):
        # Same as freqA: combine the old amplitudes (stored in the freqB group of
        # the compressed SLCs) with the current real SLCs.
        logger.info("Combining old frequencyB amplitudes with current SLCs")
        combined_dispersion_files, combined_mean_files = precompute_ps(cfg=cfg_freqB)
        cfg_freqB.amplitude_dispersion_files = combined_dispersion_files
        cfg_freqB.amplitude_mean_files = combined_mean_files
    return cfg_freqB


def _prepare_nodata_mask(cfg: DisplacementWorkflow, buffer_pixels: int = 1) -> None:
    """Make the nodata mask of the input stack from the GSLC mask of the work directory.

    `_prepare_masks` already wrote `gslc_mask.tif`: the validity mask of all the
    inputs (GSLCs and compressed SLCs) combined, on the strided output grid. It is
    resampled (nearest neighbor) onto the grid of the SLC stack and written as
    `STACK_NODATA_MASK_NAME` in the work directory. dolphin finds it there, and uses
    it for the PS selection and the phase linking of every block, instead of reading
    the data of every input to make a mask. Pixels which are 0 or NaN in the data
    are still ignored by phase linking, block by block.

    The strided mask holds one sample out of each block of `strides` pixels, so its
    edge can be up to one of its pixels away from the true edge of the valid area.
    Its valid area is grown by `buffer_pixels` of its own pixels before resampling,
    so that no valid pixel of the stack is masked. The pixels this adds which have
    no data are ignored by phase linking.

    The GSLC `mask` is taken as authoritative: pixels it marks invalid (0) stay
    masked even where the SLC has data. On the historical test frame this is about
    6% of the pixels with data, the same ones on every date. They are not an effect
    of the decimation, so the buffer does not bring them back.

    If there is no `gslc_mask.tif` (or the stack can't be opened), nothing is written
    and each block makes its own mask.
    """
    gslc_mask = cfg.work_directory / "gslc_mask.tif"
    output = cfg.work_directory / STACK_NODATA_MASK_NAME
    if not gslc_mask.exists():
        logger.warning(
            f"No {gslc_mask.name} in {cfg.work_directory}: each block will make its"
            " own nodata mask"
        )
        output.unlink(missing_ok=True)
        return
    try:
        stack = VRTStack(
            cfg.cslc_file_list,
            subdataset=cfg.input_options.subdataset,
            outfile=cfg.work_directory / "frame_slc_stack.vrt",
        )
        # Made again each run: a mask of an earlier run may come from other inputs
        output.unlink(missing_ok=True)
        _warp_mask_to_grid(
            gslc_mask,
            match_file=stack.outfile,
            output_file=output,
            buffer_pixels=buffer_pixels,
        )
        logger.info(
            f"Stack nodata mask {output} made from {gslc_mask.name}"
            f" (valid area grown by {buffer_pixels} pixel(s) of it)"
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(
            f"Could not make the nodata mask of the stack: {e}; each block will make"
            " its own"
        )
        output.unlink(missing_ok=True)


def _grow_valid_area(mask_file: Path, output_file: Path, buffer_pixels: int) -> None:
    """Write `mask_file` with its valid (1) area grown by `buffer_pixels` pixels."""
    from osgeo import gdal
    from scipy import ndimage

    src = gdal.Open(str(mask_file))
    valid = src.GetRasterBand(1).ReadAsArray() != 0
    # 8-connected, so the area grows by `buffer_pixels` also along the diagonals
    grown = ndimage.binary_dilation(
        valid, structure=np.ones((3, 3), dtype=bool), iterations=buffer_pixels
    )
    dst = gdal.GetDriverByName("GTiff").Create(
        str(output_file),
        src.RasterXSize,
        src.RasterYSize,
        1,
        gdal.GDT_Byte,
        options=["COMPRESS=LZW"],
    )
    dst.SetGeoTransform(src.GetGeoTransform())
    dst.SetProjection(src.GetProjection())
    dst.GetRasterBand(1).WriteArray(grown.astype(np.uint8))
    src = dst = None


def _warp_mask_to_grid(
    mask_file: Path, match_file: Path, output_file: Path, buffer_pixels: int = 0
) -> None:
    """Resample the binary `mask_file` onto the grid of `match_file` (nearest).

    If `buffer_pixels` > 0, the valid (1) area of `mask_file` is first grown by that
    many of its own pixels, so the coarse mask does not drop valid pixels at its edge.
    """
    from osgeo import gdal

    grown_file = None
    if buffer_pixels > 0:
        grown_file = Path(output_file).with_name(f".{Path(output_file).name}.grown.tif")
        _grow_valid_area(mask_file, grown_file, buffer_pixels)
        mask_file = grown_file

    bounds = io.get_raster_bounds(match_file)
    crs_wkt = io.get_raster_crs(match_file).to_wkt()
    gt = io.get_raster_gt(match_file)
    xsize, ysize = io.get_raster_xysize(match_file)
    ds = gdal.Warp(
        str(output_file),
        str(mask_file),
        options=gdal.WarpOptions(
            format="GTiff",
            dstSRS=crs_wkt,
            outputBounds=bounds,
            outputBoundsSRS=crs_wkt,
            width=xsize,
            height=ysize,
            resampleAlg="near",
            outputType=gdal.GDT_Byte,
            # No nodata value: 0 is a real value (invalid). Pixels outside the input
            # are left at the initial 0 of the new raster.
            creationOptions=[
                "COMPRESS=LZW",
                "TILED=YES",
                "BLOCKXSIZE=256",
                "BLOCKYSIZE=256",
                "BIGTIFF=IF_SAFER",
            ],
        ),
    )
    if grown_file is not None:
        grown_file.unlink(missing_ok=True)
    if ds is None:
        msg = f"Could not warp {mask_file} onto the grid of {match_file}"
        raise RuntimeError(msg)
    ds = None
    # The grid of the output must be the one of the stack
    out_gt = io.get_raster_gt(output_file)
    if not np.allclose(out_gt, gt, atol=1e-6):
        msg = f"Warped mask grid {out_gt} does not match the stack grid {gt}"
        raise RuntimeError(msg)


def _prepare_masks(
    cfg: DisplacementWorkflow,
    pge_runconfig: RunConfig,
    frequency: str,
    use_qfsp_mask: bool,
    layover_shadow_mask: Path | None = None,
) -> None:
    """Build the GSLC/QFSP/water/layover-shadow masks and set `cfg.mask_file`.

    `cfg.mask_file` is used for unwrapping (and timeseries); the layover/shadow
    mask is deliberately kept out of phase linking.

    The masks are created on the grid of `frequency` (using the strides of
    `cfg.output_options`) and written in `cfg.work_directory`.
    """
    cfg.work_directory.mkdir(exist_ok=True, parents=True)

    # Create GSLC mask first (in native GSLC CRS - UTM).
    # The mask differs between acquisitions, so combine the masks of all the inputs
    # (real GSLCs, and the compressed SLCs, which store the mask of what they cover).
    gslc_mask_file = cfg.work_directory / "gslc_mask.tif"

    # Real GSLCs first: the first one sets the grid of the combined masks
    mask_inputs = sorted(
        cfg.cslc_file_list, key=lambda f: "compressed" in f.name.lower()
    )
    strides_dict = cfg.output_options.strides.model_dump()
    mask_frequency = frequency
    mask_strides = (strides_dict["y"], strides_dict["x"])

    try:
        logger.info(f"Creating GSLC mask from {len(mask_inputs)} inputs")
        gslc_mask_strided = combine_gslc_masks(
            mask_inputs, frequency=mask_frequency, strides=mask_strides
        )
        # Save the xarray DataArray as GeoTIFF in native GSLC CRS
        gslc_mask_strided.rio.to_raster(
            gslc_mask_file, compress="LZW", tiled=True, blockxsize=256, blockysize=256
        )
        logger.info(f"GSLC mask created at {gslc_mask_file} in native CRS")
    except Exception as e:
        logger.warning(f"Failed to create GSLC mask: {e}; continuing without it")
        gslc_mask_file = None

    # Separate QFSP mask (`inputDataExceptionMask`, 0 = invalid), combined over all
    # the inputs (the compressed SLCs store the combined QFSP mask of what they cover)
    qfsp_mask_file: Path | None = None
    if use_qfsp_mask:
        qfsp_mask_file = cfg.work_directory / "qfsp_mask.tif"
        try:
            qfsp_mask_strided = combine_gslc_masks(
                mask_inputs,
                frequency=mask_frequency,
                strides=mask_strides,
                reader=read_gslc_exception_mask,
            )
            qfsp_mask_strided.rio.to_raster(
                qfsp_mask_file,
                compress="LZW",
                tiled=True,
                blockxsize=256,
                blockysize=256,
            )
            logger.info(f"QFSP mask created at {qfsp_mask_file} in native CRS")
        except Exception as e:
            logger.warning(f"Failed to create QFSP mask: {e}; continuing without it")
            qfsp_mask_file = None
    else:
        logger.info("Not using the QFSP mask (`use_qfsp_mask` is false)")

    # Setup the water mask and warp to match GSLC CRS
    if pge_runconfig.dynamic_ancillary_file_group.mask_file:
        water_binary_mask_latlon = cfg.work_directory / "water_binary_mask_latlon.tif"
        create_mask_from_distance(
            water_distance_file=pge_runconfig.dynamic_ancillary_file_group.mask_file,
            output_file=water_binary_mask_latlon,
            # Set a little conservative for the general processing
            land_buffer=1,
            ocean_buffer=1,
        )

        # Warp water mask to match GSLC CRS if GSLC mask exists
        if gslc_mask_file is not None:
            water_binary_mask = cfg.work_directory / "water_binary_mask.tif"
            logger.info("Warping water mask to match GSLC native CRS")
            stitching.warp_to_match(
                input_file=water_binary_mask_latlon,
                match_file=gslc_mask_file,
                output_file=water_binary_mask,
            )
        else:
            water_binary_mask = water_binary_mask_latlon
    else:
        water_binary_mask = None

    # Layover/shadow mask: warp onto the (strided) GSLC mask grid
    layover_mask_matched: Path | None = None
    if layover_shadow_mask is not None:
        if gslc_mask_file is not None:
            layover_mask_matched = (
                cfg.work_directory / "layover_shadow_mask_matched.tif"
            )
            logger.info("Warping layover/shadow mask to match GSLC mask grid")
            stitching.warp_to_match(
                input_file=layover_shadow_mask,
                match_file=gslc_mask_file,
                output_file=layover_mask_matched,
            )
        else:
            layover_mask_matched = Path(layover_shadow_mask)

    # Combine masks for unwrapping (all in GSLC native CRS)
    masks_to_combine = [
        f
        for f in (
            gslc_mask_file,
            qfsp_mask_file,
            water_binary_mask,
            layover_mask_matched,
        )
        if f is not None
    ]
    if len(masks_to_combine) > 1:
        combined_mask_file = cfg.work_directory / "water_gslc_combined_mask.tif"
        logger.info(
            "Combining GSLC, QFSP and water masks for unwrapping: %s",
            [f.name for f in masks_to_combine],
        )
        _intersect_masks(
            mask_filenames=masks_to_combine,
            output_filename=combined_mask_file,
        )
        cfg.mask_file = combined_mask_file
    elif masks_to_combine:
        cfg.mask_file = masks_to_combine[0]
        logger.info("Using %s for unwrapping", masks_to_combine[0].name)


def _get_main_diff_options(pge_runconfig: RunConfig) -> IonosphereOptions | None:
    """Return the options when this run uses main_diff, otherwise None.

    Runs with GUNW inputs read the phase screen from those products, and
    ``method: main_side`` keeps the split-spectrum workflow.

    Raises
    ------
    ValueError
        If main_diff was requested for a run it does not support.

    """
    if pge_runconfig.dynamic_ancillary_file_group.gunw_files:
        return None
    options = pge_runconfig.get_ionosphere_options()
    if options.method != "main_diff":
        return None
    if pge_runconfig.input_file_group.frequency != "frequencyA":
        raise ValueError("main_diff requires a nominal frequencyA workflow")
    if (
        pge_runconfig.dynamic_ancillary_file_group.ionosphere_algorithm_parameters_file
        is None
    ):
        raise ValueError("main_diff requires an explicit frequencyB algorithm file")
    return options


def _run_main_diff_workflow(
    cfg: DisplacementWorkflow,
    cfg_b: DisplacementWorkflow,
    full_outputs: OutputPaths,
    out_b: OutputPaths,
    product_paths: list[Path],
    options: IonosphereOptions,
) -> list[Path]:
    """Estimate A/(A-B) corrections from the stitched IFGs of both frequencies.

    `cfg_b` and `out_b` are the frequencyB workflow and its outputs, which already
    ran phase linking and stitching (the unwrapping is done per pair here).
    """
    from disp_nisar.ionosphere.gslc import get_center_frequencies
    from disp_nisar.ionosphere.main_diff import BandInputs, run_main_diff_estimation

    if not product_paths:
        return []
    method = getattr(
        cfg_b.unwrap_options.unwrap_method, "value", cfg_b.unwrap_options.unwrap_method
    )
    if method not in ("snaphu", "whirlwind"):
        raise ValueError(
            "main_diff requires snaphu or whirlwind in the frequencyB "
            f"algorithm file; received {method!r}"
        )
    gslc_by_date = {}
    frequencies = None
    for path in cfg.cslc_file_list:
        date = get_dates(path)[0].replace(hour=0, minute=0, second=0, microsecond=0)
        if date in gslc_by_date:
            raise ValueError(f"Duplicate GSLC acquisition: {date}")
        gslc_by_date[date] = path
        current = get_center_frequencies(path)
        if frequencies is not None and not np.allclose(
            current, frequencies, rtol=0, atol=1
        ):
            raise ValueError("Center frequencies change within the GSLC stack")
        frequencies = current
    if frequencies is None:
        raise ValueError("No GSLC inputs for main_diff")
    ref = read_reference_point(product_paths[0].parent)
    result = run_main_diff_estimation(
        band_a=BandInputs(
            full_outputs.stitched_ifg_paths,
            full_outputs.stitched_cor_paths,
            full_outputs.stitched_similarity_file,
        ),
        band_b=BandInputs(
            out_b.stitched_ifg_paths,
            out_b.stitched_cor_paths,
            out_b.stitched_similarity_file,
        ),
        gslc_by_date=gslc_by_date,
        output_timeseries_paths=product_paths,
        reference_a=(ref.row, ref.col),
        f_A=frequencies[0],
        f_B=frequencies[1],
        out_dir=cfg.work_directory / "ionosphere_main_diff",
        unwrap_options=cfg_b.unwrap_options,
        options=options,
    )
    # _prune_block_dirs(cfg_b.work_directory)
    return result


def _prune_block_dirs(work_directory: Path, keep_files: Iterable[Path] = ()) -> int:
    """Remove per-azimuth-block intermediate files after stitching.

    When ``azimuth_blocks > 1``, dolphin splits the frame into synthetic-burst
    ``block_NN`` directories (see dolphin's ``split_frame_into_blocks``) and
    stitches their wrapped-phase outputs into full-frame rasters. Once stitched
    (and unwrapped/inverted), the per-block contents are dead weight -- except
    the compressed SLCs, which are full-extent and feed forward/historical mode
    and ``create_products``'s ``compressed_slcs`` output.

    Everything under ``block_*`` is deleted except the paths in ``keep_files``
    (pass the run's ``comp_slc_dict`` values to preserve compressed SLCs; pass
    nothing to clear the block trees entirely, e.g. for freqB). Emptied
    directories are pruned. Returns the number of bytes reclaimed.
    """
    import os

    keep: set[Path] = set()
    for f in keep_files:
        try:
            keep.add(Path(f).resolve())
        except OSError:
            continue

    reclaimed = 0
    for block_dir in sorted(work_directory.glob("block_*")):
        if not block_dir.is_dir():
            continue
        # Walk bottom-up so child dirs are emptied before we prune their parent.
        for root, _dirs, files in os.walk(block_dir, topdown=False):
            root_path = Path(root)
            for name in files:
                path = root_path / name
                try:
                    if path.resolve() in keep:
                        continue
                    size = path.stat().st_size
                    path.unlink()
                    reclaimed += size
                except OSError as e:
                    logger.warning(f"Could not remove {path}: {e}")
            try:
                if not any(root_path.iterdir()):
                    root_path.rmdir()
            except OSError:
                pass
    if reclaimed:
        logger.info(
            f"Pruned {reclaimed / 1e6:.1f} MB of per-block intermediates in "
            f"{work_directory} (kept {len(keep)} compressed SLCs)"
        )
    return reclaimed


def create_products(
    out_paths: OutputPaths,
    cfg: DisplacementWorkflow,
    pge_runconfig: RunConfig,
    wavelength: float,
    processing_start_datetime: datetime | None = None,
    comp_slc_dict_freqB: Mapping[str, Sequence[Path]] | None = None,
):
    """Create NetCDF products from the outputs of dolphin's displacement workflow.

    Parameters
    ----------
    out_paths: [dolphin.workflows.displacement.OutputPaths][]
        Output files of the `dolphin.workflows.DisplacementWorkflow`.
    cfg : DisplacementWorkflow
        `DisplacementWorkflow` object for controlling the workflow.
    pge_runconfig : disp_nisar.pge_config.RunConfig
        PGE-specific metadata for the output product.
    wavelength : float
        The wavelength in which the data is acquired
    processing_start_datetime : datetime.datetime, optional
        The processing start datetime. If not provided, datetime.now() is used.
    comp_slc_dict_freqB : dict[str, list[Path]], optional
        Compressed SLCs of frequencyB. When given, they are stored in the same
        compressed SLC products as frequencyA's, as a `frequencyB` group.


    """
    if processing_start_datetime is None:
        processing_start_datetime = datetime.now(timezone.utc)
    # Read the reference point
    assert out_paths.timeseries_paths is not None
    ref_point = read_reference_point(out_paths.timeseries_paths[0].parent)

    # Find the geometry files, if created
    if len(cfg.correction_options.geometry_files) > 0:
        los_east_file = cfg.correction_options.geometry_files[1]
        los_north_file = cfg.correction_options.geometry_files[2]
    else:
        los_east_file = los_north_file = None

    # Finalize the output as an HDF5 product
    out_dir = pge_runconfig.product_path_group.output_directory
    out_dir.mkdir(exist_ok=True, parents=True)
    logger.info(f"Creating {len(out_paths.timeseries_paths)} outputs in {out_dir}")

    # Check for a network unwrapping approach:
    grouped_timeseries_paths = group_by_date(out_paths.timeseries_paths)
    disp_date_keys = set(grouped_timeseries_paths.keys())

    # Check ionospheric corrections
    if out_paths.ionospheric_corrections is not None:
        _assert_dates_match(
            disp_date_keys, out_paths.ionospheric_corrections, "ionosphere"
        )
    matching_water_binary_mask = None

    combined_mask_file = cfg.work_directory / "combined_water_nodata_mask.tif"

    water_gslc_mask_file = cfg.work_directory / "water_gslc_combined_mask.tif"
    water_gslc_mask_warped = cfg.work_directory / "water_gslc_combined_mask_warped.tif"

    try:
        # Warp to match the output UTM files
        stitching.warp_to_match(
            input_file=water_gslc_mask_file,
            match_file=out_paths.timeseries_paths[0],
            output_file=water_gslc_mask_warped,
        )
    except Exception as e:
        logger.warning(f"Failed to create GSLC mask: {e}; continuing without it")
        water_gslc_mask_warped = None

    # Combine masks: water + GSLC + nodata. A validity mask is required even
    # without an ancillary water mask, since conncomp regrowth reads it.
    if (
        pge_runconfig.dynamic_ancillary_file_group.mask_file
        and water_gslc_mask_warped is not None
    ):
        matching_water_binary_mask = water_gslc_mask_warped
        create_combined_mask(
            mask_filename=matching_water_binary_mask,
            image_filename=out_paths.timeseries_paths[0],
            output_filename=combined_mask_file,
        )
    else:
        _create_nodata_mask(
            filename=out_paths.timeseries_paths[0],
            output_filename=combined_mask_file,
        )

    ## TODO: remove stitched from naming in run_displacement
    # Check and update correlation paths
    if set(group_by_date(out_paths.stitched_cor_paths).keys()) != disp_date_keys:
        out_paths.stitched_cor_paths = _create_correlation_images(
            out_paths.timeseries_paths,
            wavelength=wavelength,
            window_size=(11, 11),
        )
    # if set(group_by_date(out_paths.cor_paths).keys()) != disp_date_keys:
    #     out_paths.cor_paths = _create_correlation_images(
    #         out_paths.timeseries_paths,
    #         window_size=(11, 11),
    #     )

    # Check and update connected components paths
    assert out_paths.conncomp_paths is not None
    if set(group_by_date(out_paths.conncomp_paths).keys()) != disp_date_keys:
        # TODO: need to set the frequency properly based on input data or config
        logger.info("Converting timeseries rasters to radians")
        timeseries_rad_paths = _convert_meters_to_radians(
            out_paths.timeseries_paths, wavelength=wavelength
        )
        method = cfg.unwrap_options.unwrap_method
        if method in ("snaphu", "phass", "whirlwind"):
            row_looks, col_looks = cfg.phase_linking.half_window.to_looks()
            nlooks = row_looks * col_looks

            out_paths.conncomp_paths = _update_snaphu_conncomps(
                timeseries_paths=timeseries_rad_paths,
                stitched_cor_paths=out_paths.stitched_cor_paths,
                mask_filename=combined_mask_file,
                unwrap_options=cfg.unwrap_options,
                nlooks=nlooks,
            )
        elif method == "spurt":
            out_paths.conncomp_paths = _update_spurt_conncomps(
                # We don't need the scaled-to-radians version here:
                timeseries_paths=out_paths.timeseries_paths,
                template_conncomp_path=out_paths.conncomp_paths[0],
            )
        else:
            raise NotImplementedError(
                f"Regrowing connected components not implemented for {method}"
            )

    # Get the incidence angles for /identification metadata
    if len(cfg.correction_options.geometry_files) > 0:
        near_far_incidence_angles = _get_near_far_incidence_angles(
            cfg.correction_options.geometry_files[0]
        )
    else:
        logger.warning("Using approximate incidence angles")
        near_far_incidence_angles = 33.0, 47.0

    algorithm_parameters = AlgorithmParameters.from_yaml(
        pge_runconfig.dynamic_ancillary_file_group.algorithm_parameters_file
    )

    logger.info(f"Creating {len(out_paths.timeseries_paths)} outputs in {out_dir}")
    # Group all the CSLCs by date to pick out ref/secondaries
    date_to_cslc_files = group_by_date(cfg.cslc_file_list, date_idx=0)
    create_displacement_products(
        out_paths,
        out_dir=out_dir,
        date_to_cslc_files=date_to_cslc_files,
        pge_runconfig=pge_runconfig,
        dolphin_config=cfg,
        wavelength=wavelength,
        processing_start_datetime=processing_start_datetime,
        reference_point=ref_point,
        los_east_file=los_east_file,
        los_north_file=los_north_file,
        near_far_incidence_angles=near_far_incidence_angles,
        water_mask=matching_water_binary_mask,
        max_workers=algorithm_parameters.num_parallel_products,
    )
    logger.info("Finished creating output products.")

    if pge_runconfig.product_path_group.save_compressed_slc:
        logger.info(f"Saving {len(out_paths.comp_slc_dict.items())} compressed SLCs")
        output_dir = out_dir / "compressed_slcs"
        output_dir.mkdir(exist_ok=True)
        product.create_compressed_products(
            comp_slc_dict=out_paths.comp_slc_dict,
            output_dir=output_dir,
            cslc_file_list=cfg.cslc_file_list,
            subdataset=cfg.input_options.subdataset,
            use_qfsp_mask=algorithm_parameters.use_qfsp_mask,
            extra_comp_slc_dicts=(
                {"frequencyB": comp_slc_dict_freqB} if comp_slc_dict_freqB else None
            ),
        )


def _assert_dates_match(
    disp_date_keys: set[tuple[datetime, ...]], test_paths: Iterable[Path], name: str
) -> None:
    """Assert that the dates in `paths_to_check` match the reference dates.

    Parameters
    ----------
    disp_date_keys : list[str]
        list of reference dates to compare against.
    test_paths : list[Path]
        list of paths to check for date consistency.
    name : str
        Description of the paths being checked (for error message).

    Raises
    ------
    AssertionError
        If the dates in the paths to check do not match the reference dates.

    """
    if set(group_by_date(test_paths).keys()) != disp_date_keys:
        msg = f"Mismatch of dates found for {name}:"
        msg += f"{disp_date_keys = }, but {name} has {test_paths}"
        raise ValueError(msg)


def _filter_before_last_processed(
    out_paths: OutputPaths, last_processed: datetime
) -> OutputPaths:
    """Filter `out_paths` to products with secondary datetime > `last_processed`."""
    # For the following attributes, filter based on last_processed
    out_dict = asdict(out_paths)
    # We can add a time buffer of a day, since the minimum repeat is 12 days for NISAR
    time_buffer = timedelta(days=1)
    for attr in [
        "stitched_ifg_paths",
        "stitched_cor_paths",
        "conncomp_paths",
        "timeseries_paths",
        "timeseries_residual_paths",
    ]:
        cur_files = getattr(out_paths, attr)
        if cur_files is None:
            continue
        # Overwrite the attribute with the filtered files
        out_dict[attr] = [
            p for p in cur_files if get_dates(p)[1] > (last_processed + time_buffer)
        ]
    return OutputPaths(**out_dict)


def _build_frame_template(
    gslc_path: Path,
    frequency: str,
    output_path: Path,
) -> Path:
    """Write a sparse GeoTIFF matching the NISAR GSLC frame for use as a template.

    ``prepare_geometry_layers`` needs a raster that defines the target CRS,
    bounds, and full-frame shape. NISAR GSLCs don't ship one, so we build it
    from the HDF5 grid metadata. ``SPARSE_OK=YES`` means GDAL records only
    the metadata — no pixel storage is allocated.
    """
    from osgeo import gdal, osr

    from ._streaming import open_h5_file

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return output_path

    with open_h5_file(gslc_path, "r") as f:
        grid = f[f"science/LSAR/GSLC/grids/{frequency}"]
        x = grid["xCoordinates"][:]
        y = grid["yCoordinates"][:]
        dx = float(grid["xCoordinateSpacing"][()])
        dy = float(grid["yCoordinateSpacing"][()])
        epsg = int(grid["projection"].attrs["epsg_code"])

    nx, ny = len(x), len(y)
    left = float(x.min()) - abs(dx) / 2
    top = float(y.max()) + abs(dy) / 2
    gt = (left, abs(dx), 0.0, top, 0.0, -abs(dy))

    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(
        str(output_path),
        nx,
        ny,
        1,
        gdal.GDT_Byte,
        options=["COMPRESS=LZW", "SPARSE_OK=YES", "TILED=YES", "BIGTIFF=YES"],
    )
    ds.SetGeoTransform(gt)
    sr = osr.SpatialReference()
    sr.ImportFromEPSG(epsg)
    ds.SetProjection(sr.ExportToWkt())
    ds.FlushCache()
    ds = None
    return output_path


def _assert_no_duplicate_dates(input_file_list: Sequence[Path]) -> None:
    """Assert that for each frame ID, there is only one real SLC passed per date."""
    is_compressed = ["compressed" in str(f).lower() for f in input_file_list]

    non_compressed_slcs = [
        f for f, is_comp in zip(input_file_list, is_compressed) if not is_comp
    ]
    sensing_date_list = [get_dates(f)[0] for f in non_compressed_slcs]
    # Use a set to check for duplicate dates
    if len(sensing_date_list) > len(set(sensing_date_list)):
        msg = "Duplicate dates passed:\n"
        file_string = "\n".join(str(d) for d in sensing_date_list)
        msg += file_string
        raise ValueError(msg)


def _assert_compressed_slcs_consecutive(input_file_list: Sequence[Path]) -> None:
    """Assert that compressed SLCs form a gapless chain when sorted by their end date.

    Each compressed SLC covers [start_date, end_date].  For a valid stack the
    end_date of compressed SLC N must equal the start_date of compressed SLC N+1.
    A gap means a ministack was skipped and the phase history is broken.
    """
    from dolphin.stack import CompressedSlcInfo

    compressed = [f for f in input_file_list if "compressed" in str(f).lower()]
    if len(compressed) < 2:
        return

    infos = sorted(
        [CompressedSlcInfo.from_filename(f) for f in compressed],
        key=lambda x: x.end_date,
    )

    for prev, curr in zip(infos, infos[1:]):
        if prev.end_date != curr.start_date:
            raise ValueError(
                f"Gap in compressed SLC chain: {prev.end_date} → {curr.start_date}. "
                f"Ministack between {prev.end_date} and {curr.start_date} is missing. "
                f"Files:\n  {prev.output_folder}\n  {curr.output_folder}"
            )


def _assert_no_large_temporal_gaps(
    input_file_list: Sequence[Path],
    max_gap_days: float = 2 * 365.25,
) -> None:
    """Assert no gap larger than ~2 years between consecutive real GSLC dates.

    A multi-year gap in the input stack destroys interferometric coherence and
    almost always indicates a malformed input list, so we fail fast. Compressed
    SLCs are excluded here; only the real-GSLC acquisition dates are checked.

    Raises
    ------
    InputValidationError
        If any consecutive pair of real GSLC dates is more than ``max_gap_days``
        apart (error_code=1000).

    """
    non_compressed = [f for f in input_file_list if "compressed" not in str(f).lower()]
    real_dates = sorted({get_dates(f)[0] for f in non_compressed})

    messages = []
    for earlier, later in zip(real_dates, real_dates[1:]):
        gap_days = (later - earlier).total_seconds() / 86400
        if gap_days > max_gap_days:
            messages.append(
                f"{gap_days:.0f}-day ({gap_days / 365.25:.2f}-year) gap between"
                f" {earlier:%Y-%m-%d} and {later:%Y-%m-%d}"
            )
    if messages:
        # Render the limit in whichever unit reads sensibly
        limit = (
            f"{max_gap_days / 365.25:.0f}-year"
            if max_gap_days >= 365.25
            else f"{max_gap_days:.0f}-day"
        )
        raise InputValidationError(
            f"Temporal gap(s) exceeding the {limit} limit for input GSLCs:\n"
            + "\n".join(messages),
            error_code=1000,
        )


def _assert_no_compressed_slc_conflicts(
    input_file_list: Sequence[Path],
    product_type: str = "DISP_NISAR_HISTORICAL",
) -> None:
    """Assert compressed SLCs don't conflict with the real GSLC dates.

    Applies in every processing mode, whenever compressed SLCs (CCSLCs) are
    present. A CCSLC's reference date must not collide with a real GSLC's
    acquisition date, and must not reach past the real GSLCs it is paired with.
    Both would otherwise crash deep in the workflow with a pydantic
    ValidationError from dolphin's ministack construction.
    No-ops if there are no compressed SLCs in `input_file_list`.

    A compressed SLC is named ``compressed_<ref>_<start>_<end>``, so
    ``get_dates`` returns ``(reference_date, start_date, end_date)``.

    Parameters
    ----------
    input_file_list : Sequence[Path]
        The input GSLC file list (``cfg.cslc_file_list``).
    product_type : str
        ``pge_runconfig.primary_executable.product_type``. Forward mode only
        outputs a product for the latest date, so the CCSLC need only predate
        that date. Any other value gets the stricter (historical) behavior: the
        CCSLC must predate the *earliest* real date.

    Raises
    ------
    InputValidationError
        If a real GSLC shares a date with the most recent compressed SLC
        reference date (1001), or a compressed SLC's reference date is later than
        allowed for `product_type` (1002).

    """
    is_compressed = ["compressed" in str(f).lower() for f in input_file_list]
    compressed = [f for f, c in zip(input_file_list, is_compressed) if c]
    if not compressed:
        return
    non_compressed = [f for f, c in zip(input_file_list, is_compressed) if not c]

    # A path that merely contains "compressed" (e.g. a real GSLC staged under a
    # directory of that name) yields fewer than 3 dates; it isn't a CCSLC to
    # validate, and must not crash this check with an uncoded IndexError.
    ranges = [
        dates[:3] for dates in (get_dates(f) for f in compressed) if len(dates) >= 3
    ]
    real_dates = {get_dates(f)[0] for f in non_compressed}
    if not ranges or not real_dates:
        return
    ref_date, _start_date, _end_date = max(ranges, key=lambda r: r[2])

    if ref_date in real_dates:
        raise InputValidationError(
            f"Input GSLC list has a real GSLC on {ref_date:%Y-%m-%d}, the same date"
            " as the most recent CCSLC reference date. The CCSLC already represents"
            " that epoch, so no real GSLC for the same date should also be"
            " included.",
            error_code=1001,
        )

    is_forward = product_type == "DISP_NISAR_FORWARD"
    boundary_date = max(real_dates) if is_forward else min(real_dates)
    if ref_date > boundary_date:
        if is_forward:
            summary = (
                "CCSLC reference date is later than the latest real GSLC (the"
                " latest acquisition must always be real)"
            )
        else:
            summary = (
                "CCSLC reference date is later than the earliest real GSLC"
                " (historical mode outputs a product for every real date, so"
                " CCSLCs must cover only prior history)"
            )
        raise InputValidationError(
            f"{summary}: CCSLC reference date {ref_date:%Y-%m-%d}, "
            f"real GSLC date {boundary_date:%Y-%m-%d}",
            error_code=1002,
        )


def _assert_forward_mode_compressed(input_file_list: Sequence[Path]) -> None:
    """Assert forward-mode inputs include at least one compressed SLC.

    Forward mode is incremental, so it must be passed a compressed SLC (CCSLC)
    summarizing the prior ministack. Historical mode has no such requirement.

    Raises
    ------
    InputValidationError
        If no compressed SLC is present (error_code=2000).

    """
    if not any("compressed" in str(f).lower() for f in input_file_list):
        raise InputValidationError(
            "Forward mode requires at least one compressed GSLC (CCSLC) in the"
            " input GSLC list, but none was found.",
            error_code=2000,
        )


def _assert_compressed_slcs_have_frequency_b(input_file_list: Sequence[Path]) -> None:
    """Assert every compressed SLC stores a frequencyB group.

    frequencyB is phase linked in every run, and its compressed SLCs are read back
    in the next one, so compressed SLCs made before frequencyB was stored (with a
    `frequencyA` group only) cannot be used as input.

    Raises
    ------
    InputValidationError
        If a compressed SLC has no frequencyB SLC dataset (error_code=2002).

    """
    import h5py

    missing = []
    for f in input_file_list:
        if "compressed" not in Path(f).name.lower() or is_remote_url(f):
            continue
        try:
            with h5py.File(f, "r") as hf:
                has_b = "science/LSAR/GSLC/grids/frequencyB" in hf
        except OSError:
            continue  # not an HDF5 file we can inspect; let the workflow report it
        if not has_b:
            missing.append(Path(f).name)
    if missing:
        raise InputValidationError(
            "Compressed SLC(s) without a frequencyB group (made before frequencyB"
            " was stored): "
            + ", ".join(missing)
            + ". Reprocess them to get both frequencies.",
            error_code=2002,
        )


def _get_near_far_incidence_angles(geometry_file: Path) -> tuple[float, float]:
    import numpy as np

    incidence_angle = io.load_gdal(geometry_file, masked=True)

    near_incidence = np.nanmin(incidence_angle).round(1)
    far_incidence = np.nanmax(incidence_angle).round(1)

    return near_incidence, far_incidence


class ProductFiles(NamedTuple):
    """Named tuple to hold the files for each NetCDF product."""

    unwrapped: Path
    conncomp: Path
    temp_coh: Path
    correlation: Path
    shp_counts: Path
    ps_mask: Path
    ionosphere: Path | None
    similarity: Path
    residual: Path
    water_mask: Path | None
    # TODO: what should we add for nisar:
    # solid earth tides?: included in GUNW, for each ifg. needs inversion ?


def process_product(
    files: ProductFiles,
    out_dir: Path,
    date_to_cslc_files: Mapping[tuple[datetime], list[Path]],
    pge_runconfig: RunConfig,
    dolphin_config: DisplacementWorkflow,
    wavelength: float,
    processing_start_datetime: datetime,
    reference_point: ReferencePoint | None = None,
    los_east_file: Path | None = None,
    los_north_file: Path | None = None,
    near_far_incidence_angles: tuple[float, float] = (33.0, 47.0),
) -> Path:
    """Create a single displacement product.

    Parameters
    ----------
    files : ProductFiles
        NamedTuple containing paths for all displacement-related files.
    out_dir : Path
        Output directory for the product.
    date_to_cslc_files: Mapping[tuple[datetime], list[Path]]
        Dictionary mapping dates to real/compressed SLC files.
    pge_runconfig : RunConfig
        Configuration object for the PGE run.
    dolphin_config : dolphin.workflows.DisplacementWorkflow
        Configuration object run by `dolphin`.
    wavelength : float
        The wavelength in which data is acquired.
    processing_start_datetime : datetime.datetime
        The processing start datetime.
    reference_point : ReferencePoint, optional
        Reference point recorded from dolphin after unwrapping.
        If None, leaves product attributes empty.
    los_east_file : Path, optional
        Path to the east component of line of sight unit vector
    los_north_file : Path, optional
        Path to the north component of line of sight unit vector
    near_far_incidence_angles : tuple[float, float]
        Tuple of near range incidence angle, far range incidence angle.
        If not specified, uses approximate Sentinel-1 values of (30.0, 45.0)

    Returns
    -------
    Path
        Path to the processed output.

    """
    output_name = files.unwrapped.name.replace(full_suffix(files.unwrapped), ".nc")
    # Extra logging for product creation
    product_filename = files.unwrapped.parent / f"log_{output_name}.log"
    setup_logging(logger_name="disp_nisar", debug=True, filename=product_filename)
    setup_logging(logger_name="disp_nisar", debug=True, filename=pge_runconfig.log_file)

    corrections = {}
    if files.ionosphere is not None:
        warped_iono = stitching.warp_to_match(
            files.ionosphere,
            files.unwrapped,
            resample_alg="bilinear",
        )
        corrections["ionosphere"] = _ionosphere_to_meters(
            files.ionosphere, io.load_gdal(warped_iono), wavelength
        )
    else:
        logger.warning(
            "Missing ionospheric correction for %s. Creating empty layer.",
            files.unwrapped,
        )

    output_path = out_dir / output_name
    ref_date, secondary_date = get_dates(output_name)[:2]
    # The reference one could be compressed, or real
    # Also possible to have multiple compressed files with same reference date
    ref_slc_files = date_to_cslc_files[ref_date,]
    logger.info(f"Found {len(ref_slc_files)} for reference date {ref_date}")
    secondary_slc_files = date_to_cslc_files[secondary_date,]
    logger.info(f"Found {len(secondary_slc_files)} for secondary date {secondary_date}")

    product.create_output_product(
        output_name=output_path,
        unw_filename=files.unwrapped,
        conncomp_filename=files.conncomp,
        temp_coh_filename=files.temp_coh,
        ifg_corr_filename=files.correlation,
        ps_mask_filename=files.ps_mask,
        shp_count_filename=files.shp_counts,
        similarity_filename=files.similarity,
        timeseries_residual_filename=files.residual,
        water_mask_filename=files.water_mask,
        los_east_file=los_east_file,
        los_north_file=los_north_file,
        near_far_incidence_angles=near_far_incidence_angles,
        pge_runconfig=pge_runconfig,
        dolphin_config=dolphin_config,
        radar_wavelength=wavelength,
        reference_cslc_files=ref_slc_files,
        secondary_cslc_files=secondary_slc_files,
        corrections=corrections,
        reference_point=reference_point,
        processing_start_datetime=processing_start_datetime,
    )

    return output_path


def create_displacement_products(
    out_paths: OutputPaths,
    out_dir: Path,
    date_to_cslc_files: Mapping[tuple[datetime], list[Path]],
    pge_runconfig: RunConfig,
    dolphin_config: DisplacementWorkflow,
    wavelength: float,
    processing_start_datetime: datetime,
    reference_point: ReferencePoint | None = None,
    los_east_file: Path | None = None,
    los_north_file: Path | None = None,
    near_far_incidence_angles: tuple[float, float] = (30.0, 45.0),
    water_mask: Path | None = None,
    max_workers: int = 3,
) -> None:
    """Run parallel processing for all interferograms.

    Parameters
    ----------
    out_paths : OutputPaths
        Object containing paths for various output files.
    out_dir : Path
        Output directory for the products.
    date_to_cslc_files: Mapping[tuple[datetime], list[Path]]
        Dictionary mapping dates to real/compressed SLC files.
    pge_runconfig : RunConfig
        Configuration object for the PGE run.
    dolphin_config : dolphin.workflows.DisplacementWorkflow
        Configuration object run by `dolphin`.
    wavelength : float
        The wavelength in which data is acquired.
    processing_start_datetime : datetime.datetime
        The processing start datetime.
    reference_point : ReferencePoint, optional
        Named tuple with (row, col, lat, lon) of selected reference pixel
        recorded from dolphin after unwrapping.
        If none, leaves product attributes empty.
    los_east_file : Path, optional
        Path to the east component of line of sight unit vector
    los_north_file : Path, optional
        Path to the north component of line of sight unit vector
    near_far_incidence_angles : tuple[float, float]
        Tuple of near range incidence angle, far range incidence angle.
        If not specified, uses approximate Sentinel-1 values of (33.0, 47.0)
    water_mask : Path, optional
        Binary water mask to use for output product.
        If provided, is used in the `recommended_mask`.
    max_workers : int
        Number of parallel products to process.
        Default is 3.

    """
    iono_files = out_paths.ionospheric_corrections or [None] * len(
        out_paths.timeseries_paths
    )
    residual_files = out_paths.timeseries_residual_paths or [None] * len(
        out_paths.timeseries_paths
    )

    files = [
        ProductFiles(
            unwrapped=unw,
            conncomp=cc,
            temp_coh=out_paths.stitched_temp_coh_file,
            correlation=cor,
            ps_mask=out_paths.stitched_ps_file,
            shp_counts=out_paths.stitched_shp_count_file,
            ionosphere=iono,
            similarity=out_paths.stitched_similarity_file,
            residual=resid,
            water_mask=water_mask,
        )
        for unw, cc, cor, resid, iono in zip(
            out_paths.timeseries_paths,
            out_paths.conncomp_paths,
            out_paths.stitched_cor_paths,
            residual_files,
            iono_files,
        )
    ]

    executor_class = (
        ProcessPoolExecutor if max_workers > 1 else DummyProcessPoolExecutor
    )
    ctx = get_context("spawn")
    with executor_class(max_workers=max_workers, mp_context=ctx) as executor:
        list(  # Force evaluation to retrieve results/raise exceptions
            executor.map(
                process_product,
                files,
                repeat(out_dir),
                repeat(date_to_cslc_files),
                repeat(pge_runconfig),
                repeat(dolphin_config),
                repeat(wavelength),
                repeat(processing_start_datetime),
                repeat(reference_point),
                repeat(los_east_file),
                repeat(los_north_file),
                repeat(near_far_incidence_angles),
            )
        )


def _ionosphere_to_meters(
    iono_file: PathOrStr, iono: np.ndarray, wavelength: float
) -> np.ndarray:
    """Return a correction in meters, converting only if it declares otherwise.

    Raises
    ------
    ValueError
        If a main_diff correction does not declare meters.

    """
    units = (io.get_raster_units(iono_file) or "").strip().lower()
    is_meters = units in ("m", "meter", "meters", "metre", "metres")
    method = io.get_raster_metadata(iono_file).get("ionosphere_method")
    if method == "main_diff" and not is_meters:
        raise ValueError(f"main_diff correction must declare meters; got {units!r}")
    return iono if is_meters else iono * (wavelength / (4.0 * np.pi))


def _create_nodata_mask(
    filename: PathOrStr,
    output_filename: PathOrStr,
) -> None:
    """Write 1 for valid finite pixels and 0 for invalid pixels."""
    image = io.load_gdal(filename, masked=True)

    valid = ~np.ma.getmaskarray(image) & np.isfinite(np.ma.getdata(image))

    io.write_arr(
        like_filename=filename,
        arr=valid.astype(np.uint8),
        nodata=255,
        output_name=output_filename,
    )
