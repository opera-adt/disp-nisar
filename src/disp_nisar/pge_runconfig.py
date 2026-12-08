"""Module for creating PGE-compatible run configuration files."""

from __future__ import annotations

import datetime
import json
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar, List, Literal, Optional, Union

from dolphin._types import Bbox
from dolphin.stack import CompressedSlcPlan
from dolphin.workflows.config import (
    CorrectionOptions,
    DisplacementWorkflow,
    InterferogramNetwork,
    OutputOptions,
    PhaseLinkingOptions,
    PsOptions,
    TimeseriesOptions,
    UnwrapOptions,
    WorkerSettings,
    YamlModel,
)
from dolphin.workflows.config._common import _read_file_list_or_glob
from opera_utils import (
    PathOrStr,
    get_dates,
    sort_files_by_date,
)

try:
    from opera_utils.datasets import fetch_nisar_frame_to_bounds_file
except ImportError:
    import pooch

    _NISAR_FRAME_DB_VERSION = "0.1.0"
    _NISAR_FRAME_TO_BOUNDS_FILENAME = (
        f"opera-nisar-disp-{_NISAR_FRAME_DB_VERSION}-frame-to-bounds.json"
    )
    _NISAR_POOCH = pooch.create(
        path=pooch.os_cache("opera_utils"),
        base_url="https://github.com/opera-adt/disp-nisar/raw/main/configs/static_ancillary_files/",
        version=_NISAR_FRAME_DB_VERSION,
        version_dev="main",
        env="OPERA_UTILS_DATA_DIR",
        registry={
            _NISAR_FRAME_TO_BOUNDS_FILENAME: (
                "f9f2e64f34cedadb9a35d7a792990f684f153eb5463a80d5b26982a942ea1a03"
            ),
        },
    )

    def fetch_nisar_frame_to_bounds_file() -> str:
        """Get the NISAR frame-to-bounds mapping file."""
        return _NISAR_POOCH.fetch(_NISAR_FRAME_TO_BOUNDS_FILENAME)


from pydantic import ConfigDict, Field, field_validator
from pydantic.json_schema import SkipJsonSchema

from ._common import NISAR_DATASET_NAME, gslc_dataset_name
from ._log import InputValidationError
from ._utils import _frequency_to_wavelength, get_nisar_frame_bbox
from .enums import ImagingFrequency, Polarization, ProcessingMode
from .ionosphere.options import IonosphereOptions

logger = logging.getLogger(__name__)


class InputFileGroup(YamlModel):
    """Inputs for A group of input files."""

    gslc_file_list: List[PathOrStr] = Field(
        default_factory=list,
        description="list of paths to GSLC files.",
    )
    frame_id: Optional[int] = Field(
        default=None,
        description="Frame ID of the gslcs contained in `gslc_file_list`.",
    )
    frequency: str = Field(
        default=ImagingFrequency.A.value,
        description="Frequency in which gslcs are acquired.",
    )
    polarization: str = Field(
        default=Polarization.HH.value,
        description="Polarization of the gslcs contained in `gslc_file_list`.",
    )
    last_processed: Optional[datetime.datetime] = Field(
        None,
        description=(
            "(For FORWARD/'Catch up' HISTORICAL processing mode) last processed date"
            " for the frame. If provided, the SAS will only output products whose"
            " secondary datetime is *after* `last_processed`. Otherwise, the SAS will"
            " output all products."
        ),
    )
    azimuth_blocks: int = Field(
        1,
        description=(
            "When the input does not match OPERA-burst naming (e.g. NISAR), split"
            " each input frame into this many azimuth blocks and process each block"
            " as a synthetic burst. Default 1 = no splitting."
        ),
        ge=1,
    )
    halo_rows: Optional[int] = Field(
        None,
        description=(
            "Halo (input rows) on each side of an azimuth block. Default:"
            " max(half_window_y, similarity_search_radius * stride_y,"
            " (corr_window_y // 2) * stride_y) + 5."
        ),
    )
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "required": ["gslc_file_list", "frame_id", "frequency", "polarization"]
        },
    )

    _check_gslc_file_glob = field_validator("gslc_file_list", mode="before")(
        _read_file_list_or_glob
    )


class DynamicAncillaryFileGroup(YamlModel):
    """A group of dynamic ancillary files."""

    algorithm_parameters_file: Path = Field(
        default=...,
        description="Path to file containing SAS algorithm parameters.",
    )
    ionosphere_algorithm_parameters_file: Optional[Path] = Field(
        default=None,
        description=(
            "Path to file containing SAS algorithm parameters for ionosphere from"
            " FreqA/B."
        ),
    )
    mask_file: Optional[Path] = Field(
        None,
        description=(
            "Optional Byte mask file used to ignore low correlation/bad data (e.g water"
            " mask). Convention is 0 for no data/invalid, and 1 for good data. Dtype"
            " must be uint8."
        ),
    )
    dem_file: Optional[Path] = Field(
        default=None,
        description=(
            "Path to the DEM file covering full frame. If none provided, corrections"
            " using DEM are skipped."
        ),
    )
    # Geocoded unwrapped files for ionosphere correction, SET and static geometry layers
    gunw_files: List[PathOrStr] = Field(
        description=(
            "List of paths to GUNW files for ionosphere, SET and static geometry layers"
        ),
    )

    # Troposphere weather model
    # TODO: This has to be correction layers provided by tropo SAS separately
    troposphere_files: Optional[List[PathOrStr]] = Field(
        default=None,
        description=(
            "List of paths to troposphere weather model files (1 per date). If none"
            " provided, troposphere corrections are skipped."
        ),
    )
    model_config = ConfigDict(extra="forbid")

    _check_gunw_file_glob = field_validator("gunw_files", mode="before")(
        _read_file_list_or_glob
    )


class StaticAncillaryFileGroup(YamlModel):
    """Group for files which remain static over time."""

    algorithm_parameters_overrides_json: Union[Path, None] = Field(
        None,
        description=(
            "JSON file containing frame-specific algorithm parameters to override the"
            " defaults passed in the `algorithm_parameters.yaml`."
        ),
    )
    frame_to_bounds_json: Union[Path, None] = Field(
        None,
        description=(
            "JSON file containing the mapping from frame_id to bounds information"
        ),
    )
    reference_date_database_json: Union[Path, None] = Field(
        None,
        description=(
            "JSON file containing list of reference date changes for each frame"
        ),
    )


class StaticLayersDynamicAncillaryFileGroup(YamlModel):
    """Dynamic ancillary files for static layers workflow."""

    gslc_file: Optional[Path] = Field(
        None,
        description=(
            "Path to a single NISAR GSLC HDF5 file for radar grid metadata. If not"
            " provided and frame_to_bounds_json is a GeoPackage, will auto-download."
        ),
    )
    dem_file: Optional[Path] = Field(
        None,
        description=(
            "Path to DEM file covering the frame (EPSG:4326). "
            "If not provided and frame_to_bounds_json is provided, will auto-download."
        ),
    )
    mask_file: Optional[Path] = Field(
        None,
        description="Optional water/land mask file (0=masked, 1=good, uint8).",
    )
    model_config = ConfigDict(extra="forbid")


class PrimaryExecutable(YamlModel):
    """Group describing the primary executable."""

    product_type: Literal[
        "DISP_NISAR_FORWARD", "DISP_NISAR_HISTORICAL", "DISP_NISAR_STATIC"
    ] = Field(
        default="DISP_NISAR_FORWARD",
        description="Product type of the PGE.",
    )
    model_config = ConfigDict(extra="forbid")


class ProductPathGroup(YamlModel):
    """Group describing the product paths."""

    product_path: Path = Field(
        default=...,
        description="Directory where PGE will place results",
    )
    scratch_path: Path = Field(
        default=Path("./scratch"),
        description="Path to the scratch directory.",
    )
    output_directory: Path = Field(
        default=Path("./output"),
        description="Path to the SAS output directory.",
        # The alias means that in the YAML file, the key will be "sas_output_path"
        # instead of "output_directory", but the python instance attribute is
        # "output_directory" (to match DisplacementWorkflow)
        alias="sas_output_path",
    )
    product_version: str = Field(
        default="0.1",
        description="Version of the product, in <major>.<minor> format.",
    )
    save_compressed_slc: bool = Field(
        default=False,
        description=(
            "Whether the SAS should output and save the Compressed SLCs in addition to"
            " the standard product output."
        ),
    )
    model_config = ConfigDict(extra="forbid")


# dolphin releases before the forward-mode fixes lack the anchor option.
_DOLPHIN_HAS_ANCHOR = "compressed_reference_anchor" in InterferogramNetwork.model_fields


class _InterferogramNetwork(InterferogramNetwork):
    """dolphin's network options; the anchor is set from `forward_redo_reference`."""

    compressed_reference_anchor: SkipJsonSchema[bool] = Field(False, exclude=True)

    @field_validator("compressed_reference_anchor")
    @classmethod
    def _not_settable(cls, v: bool) -> bool:
        if v:
            msg = "Set `forward_redo_reference: false` instead"
            raise ValueError(msg)
        return v


class AlgorithmParameters(YamlModel):
    """Class containing all the other `DisplacementWorkflow` classes."""

    ionosphere_options: IonosphereOptions = Field(default_factory=IonosphereOptions)

    # Options for each step in the workflow
    ps_options: PsOptions = Field(default_factory=PsOptions)
    phase_linking: PhaseLinkingOptions = Field(default_factory=PhaseLinkingOptions)
    interferogram_network: _InterferogramNetwork = Field(
        default_factory=_InterferogramNetwork
    )
    unwrap_options: UnwrapOptions = Field(default_factory=UnwrapOptions)
    timeseries_options: TimeseriesOptions = Field(default_factory=TimeseriesOptions)
    output_options: OutputOptions = Field(default_factory=OutputOptions)

    subdataset: str = Field(
        default=NISAR_DATASET_NAME,
        description="Name of the subdataset to use in the input NetCDF files.",
    )

    forward_redo_reference: bool = Field(
        True,
        description=(
            "Forward mode only. True: re-reference the product to the second-to-last"
            " date (single-step increment). False: keep the compressed SLC epoch as"
            " the reference, as historical does, and add one interferogram from that"
            " epoch at every run so it is a node of the unwrapped network."
        ),
    )
    recommended_temporal_coherence_threshold: float = Field(
        0.6,
        description=(
            "When creating `recommended_mask`, pixels with temporal coherence below"
            " this threshold and with similarity below"
            " `recommended_similarity_threshold` are masked."
        ),
    )
    recommended_similarity_threshold: float = Field(
        0.5,
        description=(
            "When creating `recommended_mask`, pixels with similarity below this"
            " threshold and with temporal coherence below"
            " `recommended_temporal_coherence_threshold` are masked."
        ),
    )
    recommended_use_conncomp: bool = Field(
        False,
        description=(
            "When creating `recommended_mask`, use the `connected_component_label`"
            " layer to hide pixels whose label == 0."
        ),
    )
    # Extra product creation options
    spatial_wavelength_cutoff: float = Field(
        25_000,
        description=(
            "Spatial wavelength cutoff (in meters) for the spatial filter. Used to"
            " create the short wavelength displacement layer"
        ),
    )
    browse_image_vmin_vmax: tuple[float, float] = Field(
        (-0.10, 0.10),
        description=(
            "`vmin, vmax` matplotlib arguments (in meters) passed to browse image"
            " creator."
        ),
    )
    num_parallel_products: int = Field(
        3, description="Number of output products to create in parallel."
    )
    use_qfsp_mask: bool = Field(
        False,
        description=(
            "Whether to use the QFSP mask (`inputDataExceptionMask` in each GSLC,"
            " where 0 marks an invalid pixel). If true, the layer is kept when"
            " staging remote GSLCs, combined over all inputs and intersected with"
            " the GSLC and water masks for processing, and stored in the compressed"
            " SLCs. If false, it is ignored everywhere."
        ),
    )
    forward_mode_network_size: int = Field(
        3,
        ge=3,
        le=4,
        description=(
            "When running forward mode, size of the interferogram network to form with"
            " the latest date. Valid choices are 3 (default) and 4"
        ),
    )

    model_config = ConfigDict(extra="forbid")

    def model_post_init(self, context: Any) -> None:  # noqa: ARG002, D102
        # The DISP-NISAR SAS does not use these aux. rasters
        if hasattr(self.phase_linking, "write_closure_phase"):
            self.phase_linking.write_closure_phase = False
        if hasattr(self.phase_linking, "write_crlb"):
            self.phase_linking.write_crlb = False


class RunConfig(YamlModel):
    """A PGE run configuration."""

    # Used for the top-level key
    name: ClassVar[str] = "disp_nisar_workflow"

    input_file_group: InputFileGroup
    dynamic_ancillary_file_group: DynamicAncillaryFileGroup
    static_ancillary_file_group: StaticAncillaryFileGroup
    primary_executable: PrimaryExecutable = Field(default_factory=PrimaryExecutable)
    product_path_group: ProductPathGroup

    # General workflow metadata
    worker_settings: WorkerSettings = Field(default_factory=WorkerSettings)

    log_file: Optional[Path] = Field(
        default=Path("output/disp_nisar_workflow.log"),
        description="Path to the output log file in addition to logging to stderr.",
    )

    run_input_prechecks: bool = Field(
        True,
        description=(
            "Run the numbered input-validation prechecks (error codes 1000-2001)"
            " on the input GSLC list before processing. Leave this on: they turn"
            " a malformed input list into a clear, coded failure in seconds,"
            " where the same input would otherwise fail deep inside dolphin, or"
            " not at all. Set false only to force a run whose inputs a precheck"
            " rejects. The duplicate-date check is always run regardless."
        ),
    )
    model_config = ConfigDict(extra="forbid")

    @classmethod
    def model_construct(cls, **kwargs):
        """Recursively use model_construct without validation."""
        if "input_file_group" not in kwargs:
            kwargs["input_file_group"] = InputFileGroup.model_construct()
        if "dynamic_ancillary_file_group" not in kwargs:
            kwargs["dynamic_ancillary_file_group"] = (
                DynamicAncillaryFileGroup.model_construct()
            )
        if "static_ancillary_file_group" not in kwargs:
            kwargs["static_ancillary_file_group"] = (
                StaticAncillaryFileGroup.model_construct()
            )
        if "product_path_group" not in kwargs:
            kwargs["product_path_group"] = ProductPathGroup.model_construct()
        return super().model_construct(
            **kwargs,
        )

    def to_workflow(
        self,
        frequency: str | None = None,
        scratch_suffix: str | None = None,
    ):
        """Convert to a `DisplacementWorkflow` object.

        Parameters
        ----------
        frequency : str, optional
            Frequency band override (e.g. ``"frequencyB"``).  Defaults to the
            frequency set in ``input_file_group``.
        scratch_suffix : str, optional
            Suffix appended to ``scratch_path`` to keep separate work directories.
            Defaults to ``""`` for the configured frequency, or ``"_<frequency>"``
            when ``frequency`` overrides the configured value.

        """
        configured_freq = str(self.input_file_group.frequency)
        freq: str = frequency if frequency is not None else configured_freq
        if scratch_suffix is None:
            scratch_suffix = f"_{freq}" if freq != configured_freq else ""
        iono_params_file = (
            self.dynamic_ancillary_file_group.ionosphere_algorithm_parameters_file
        )
        if freq != configured_freq and iono_params_file is not None:
            algo_file = iono_params_file
        else:
            algo_file = self.dynamic_ancillary_file_group.algorithm_parameters_file
        return self._build_workflow(
            algorithm_parameters_file=algo_file,
            frequency=freq,
            scratch_suffix=scratch_suffix,
        )

    def get_ionosphere_options(self) -> IonosphereOptions:
        """Read DISP estimator options from the main parameters and overrides."""
        params = AlgorithmParameters.from_yaml(
            self.dynamic_ancillary_file_group.algorithm_parameters_file
        )
        frame_id = self.input_file_group.frame_id
        if frame_id is not None:
            params = _override_parameters(
                params,
                self.static_ancillary_file_group.algorithm_parameters_overrides_json,
                frame_id,
            )
        return params.ionosphere_options

    def to_ionosphere_workflow(self):
        """Convert to a `DisplacementWorkflow` for the ionosphere (freqB) workflow.

        Loads ``ionosphere_algorithm_parameters_file`` from the dynamic ancillary
        group and switches the input frequency to ``frequencyB``.  Returns ``None``
        if ``ionosphere_algorithm_parameters_file`` is not set.

        """
        iono_params_file = (
            self.dynamic_ancillary_file_group.ionosphere_algorithm_parameters_file
        )
        if iono_params_file is None:
            logger.warning(
                "ionosphere_algorithm_parameters_file not set; "
                "skipping ionosphere workflow"
            )
            return None
        return self._build_workflow(
            algorithm_parameters_file=iono_params_file,
            frequency="frequencyB",
            scratch_suffix="_ionosphere",
        )

    def _build_workflow(
        self,
        algorithm_parameters_file: Path,
        frequency: str,
        scratch_suffix: str = "",
    ):
        """Build a `DisplacementWorkflow` from this RunConfig.

        Parameters
        ----------
        algorithm_parameters_file : Path
            Path to the algorithm parameters YAML to load.
        frequency : str
            Frequency band to use (e.g. ``"frequencyA"`` or ``"frequencyB"``).
        scratch_suffix : str
            Suffix appended to ``scratch_path`` to keep freqA and freqB work
            directories separate (e.g. ``"_ionosphere"``).

        """
        # PGE doesn't sort the GSLCs in date order (or any order?)
        gslc_file_list = sort_files_by_date(self.input_file_group.gslc_file_list)[0]
        base_scratch = self.product_path_group.scratch_path
        scratch_directory = (
            base_scratch.with_name(base_scratch.name + scratch_suffix)
            if scratch_suffix
            else base_scratch
        )
        mask_file = self.dynamic_ancillary_file_group.mask_file
        # geometry_files = self.dynamic_ancillary_file_group.geometry_files
        configured_freq = str(self.input_file_group.frequency)
        iono_params_file = (
            self.dynamic_ancillary_file_group.ionosphere_algorithm_parameters_file
        )
        # GUNW-based ionosphere correction applies to the main (freqA) workflow only
        # when no GSLC split-spectrum iono params file is specified.
        # If ionosphere_algorithm_parameters_file is set, the freqB split-spectrum
        # workflow handles ionosphere estimation instead.
        ionosphere_files = (
            self.dynamic_ancillary_file_group.gunw_files
            if frequency == configured_freq and iono_params_file is None
            else []
        )
        # troposphere_files = self.dynamic_ancillary_file_group.troposphere_files
        dem_file = self.dynamic_ancillary_file_group.dem_file
        frame_id = self.input_file_group.frame_id
        if frame_id is None:
            raise ValueError(
                "frame_id is required in input_file_group to build a workflow"
            )
        if not isinstance(frequency, str):
            frequency = frequency.value
        polarization = self.input_file_group.polarization
        if not isinstance(polarization, str):
            polarization = polarization.value
        nisar_dataset_name = gslc_dataset_name(frequency, polarization)

        # Load the algorithm parameters from the file
        algorithm_parameters = AlgorithmParameters.from_yaml(algorithm_parameters_file)
        overrides_file = (
            self.static_ancillary_file_group.algorithm_parameters_overrides_json
        )
        new_parameters = _override_parameters(
            algorithm_parameters, overrides_file=overrides_file, frame_id=frame_id
        )
        # regenerate to ensure all defaults remained in updated version
        algo_params = AlgorithmParameters(**new_parameters.model_dump())
        param_dict = algo_params.model_dump()
        # DISP-specific options must not be passed to Dolphin.
        param_dict.pop("ionosphere_options", None)

        # Convert the frame_id into an output bounding box
        frame_to_bounds_file = self.static_ancillary_file_group.frame_to_bounds_json
        bounds_epsg, bounds = _get_frame_bbox(frame_to_bounds_file, frame_id)

        # TODO: if the frame id is given in config, check for consistency of data
        # and the given frame id by reading frame id from the GSLCs
        # Right now, there is only frame bounds information in the json file
        # If we add modes or polarization, then that could be checked in this section
        # as well

        # The frame check is against a real GSLC; compressed SLCs sort first by date
        first_gslc = next(
            (f for f in gslc_file_list if "compressed" not in Path(f).name.lower()),
            gslc_file_list[0],
        )
        bounds_epsg_gslc, bounds_gslc = get_nisar_frame_bbox(
            first_gslc,
            frequency=frequency,
            polarization=polarization,
        )
        if bounds_epsg_gslc != bounds_epsg:
            raise ValueError(
                f"EPSG mismatch: GSLC has {bounds_epsg_gslc}, but frame"
                f" {frame_id} expects {bounds_epsg}"
            )
        # Allow a tolerance for bounds comparison, since GSLC bounds are
        # derived from pixel coordinates/spacing and may not match exactly.
        atol = 1000  # meters
        if (
            bounds_gslc.left < bounds.left - atol
            or bounds_gslc.bottom < bounds.bottom - atol
            or bounds_gslc.right > bounds.right + atol
            or bounds_gslc.top > bounds.top + atol
        ):
            raise ValueError(
                f"Bounds mismatch: GSLC bounds {bounds_gslc} fall outside"
                f" frame {frame_id} bounds {bounds} (tolerance={atol}m)"
            )

        # Setup the OPERA-specific options to adjust from dolphin's defaults
        try:
            wavelength = _frequency_to_wavelength(frequency, first_gslc)
        except (KeyError, OSError):
            logger.warning(
                "Could not read center frequency from %s; wavelength will not be set"
                " and timeseries will remain in radians.",
                first_gslc,
            )
            wavelength = None
        input_options = {
            "subdataset": nisar_dataset_name,
            "wavelength": wavelength,
            "azimuth_blocks": self.input_file_group.azimuth_blocks,
            "halo_rows": self.input_file_group.halo_rows,
        }  # param_dict.pop("subdataset")}
        param_dict["output_options"]["epsg"] = bounds_epsg
        param_dict["output_options"]["bounds"] = bounds
        param_dict["output_options"]["bounds_epsg"] = bounds_epsg
        # Always turn off overviews (won't be saved in the HDF5 anyway)
        param_dict["output_options"]["add_overviews"] = False
        # Always turn off velocity (not used) in output product
        param_dict["timeseries_options"]["run_velocity"] = False
        # Always use L1 minimization for inverting unwrapped networks
        param_dict["timeseries_options"]["method"] = "L1"
        # Ignore the new parameter to mask outputs
        param_dict["timeseries_options"]["apply_mask_to_timeseries"] = False
        # Always turn off CRLB/closure phase rasters
        param_dict["phase_linking"]["write_crlb"] = False
        param_dict["phase_linking"]["write_closure_phase"] = False

        # Get the current set of expected reference dates
        reference_datetimes = _parse_reference_date_json(
            self.static_ancillary_file_group.reference_date_database_json, frame_id
        )
        # Compute the requested output indexes
        output_reference_idx, extra_reference_date = _compute_reference_dates(
            reference_datetimes,
            gslc_file_list,
            algo_params.phase_linking.compressed_slc_plan,
        )
        param_dict["phase_linking"]["output_reference_idx"] = output_reference_idx
        param_dict["output_options"]["extra_reference_date"] = extra_reference_date

        # Handle forward mode network
        if self.primary_executable.product_type == "DISP_NISAR_FORWARD":
            # Withholding `cslc_file_list` builds the same network but skips the
            # 2001 stack-depth check, which is the only precheck that runs here
            # rather than in `disp_nisar.main.run`.
            param_dict["interferogram_network"] = _create_forward_mode_network(
                algo_params.forward_mode_network_size,
                cslc_file_list=gslc_file_list if self.run_input_prechecks else None,
                redo_reference=algo_params.forward_redo_reference,
            )

        log_file = self.log_file
        if scratch_suffix and log_file is not None:
            log_file = log_file.with_stem(log_file.stem + scratch_suffix)

        # unpacked to load the rest of the parameters for the DisplacementWorkflow
        return DisplacementWorkflow(
            cslc_file_list=gslc_file_list,
            input_options=input_options,
            mask_file=mask_file,
            work_directory=scratch_directory,
            # These ones directly translate
            worker_settings=self.worker_settings,
            correction_options=CorrectionOptions(
                ionosphere_files=ionosphere_files,
                # troposphere_files=troposphere_files,
                # geometry_files=[gunw_files[0]],
                dem_file=dem_file,
            ),
            log_file=log_file,
            # Finally, the rest of the parameters are in the algorithm parameters
            **param_dict,
        )

    @classmethod
    def from_workflow(
        cls,
        workflow: DisplacementWorkflow,
        frame_id: int,
        frequency: str,
        polarization: str,
        processing_mode: ProcessingMode,
        algorithm_parameters_file: Path,
        frame_to_bounds_json: Optional[Path] = None,
        reference_date_json: Optional[Path] = None,
        save_compressed_slc: bool = False,
        output_directory: Optional[Path] = None,
    ):
        """Convert from a `DisplacementWorkflow` object.

        This is the inverse of the to_workflow method, although there are more
        fields in the PGE version, so it's not a 1-1 mapping.

        The arguments, like `frame_id` or `algorithm_parameters_file`, are not in the
        `DisplacementWorkflow` object, so we need to pass
        those in as arguments.

        This is can be used as preliminary setup to further edit the fields, or as a
        complete conversion.
        """
        if output_directory is None:
            # Take the output as one above the scratch
            output_directory = workflow.work_directory.parent / "output"

        # Load the algorithm parameters from the file
        algo_keys = set(AlgorithmParameters.model_fields.keys())
        alg_param_dict = workflow.model_dump(include=algo_keys)
        # The anchor is how `forward_redo_reference` reaches dolphin.
        alg_param_dict["forward_redo_reference"] = not alg_param_dict[
            "interferogram_network"
        ].pop("compressed_reference_anchor", False)
        AlgorithmParameters(**alg_param_dict).to_yaml(algorithm_parameters_file)
        # unpacked to load the rest of the parameters for the DisplacementWorkflow
        # TODO: check correction options here: iono, tropo, geometry
        return cls(
            input_file_group=InputFileGroup(
                gslc_file_list=workflow.cslc_file_list,
                frame_id=frame_id,
                frequency=frequency,
                polarization=polarization,
                azimuth_blocks=workflow.input_options.azimuth_blocks,
                halo_rows=workflow.input_options.halo_rows,
            ),
            dynamic_ancillary_file_group=DynamicAncillaryFileGroup(
                algorithm_parameters_file=algorithm_parameters_file,
                mask_file=workflow.mask_file,
                # troposphere_files=workflow.correction_options.troposphere_files,
                dem_file=workflow.correction_options.dem_file,
                gunw_files=workflow.correction_options.ionosphere_files,
            ),
            static_ancillary_file_group=StaticAncillaryFileGroup(
                frame_to_bounds_json=frame_to_bounds_json,
                reference_date_database_json=reference_date_json,
            ),
            primary_executable=PrimaryExecutable(
                product_type=f"DISP_NISAR_{processing_mode.upper()}",
            ),
            product_path_group=ProductPathGroup(
                product_path=output_directory,
                scratch_path=workflow.work_directory,
                sas_output_path=output_directory,
                save_compressed_slc=save_compressed_slc,
            ),
            worker_settings=workflow.worker_settings,
            log_file=workflow.log_file,
        )


def _override_parameters(
    algorithm_parameters: AlgorithmParameters,
    overrides_file: Path | None,
    frame_id: int,
) -> AlgorithmParameters:
    param_dict = algorithm_parameters.model_dump()
    # Load any overrides for this frame
    override_params = _parse_algorithm_overrides(
        overrides_file=overrides_file, frame_id=frame_id
    )

    # Override the dict with the new options
    param_dict = _nested_update(param_dict, override_params)
    return AlgorithmParameters(**param_dict)


def _get_first_after_selected(
    input_dates: Sequence[datetime.datetime | datetime.date],
    selected_date: datetime.datetime | datetime.date,
) -> int:
    """Find the first index of `input_dates` which falls after `selected_date`."""
    for idx, d in enumerate(input_dates):
        if d >= selected_date:
            return idx
    else:
        return -1


def _compute_reference_dates(
    reference_datetimes: Iterable[datetime.datetime],
    gslc_file_list: Iterable[PathOrStr],
    compressed_slc_plan: CompressedSlcPlan,
) -> tuple[int, datetime.datetime | None]:
    # Get the dates of the base phase (works for either compressed, or regular gslc)
    cur_files = sort_files_by_date(gslc_file_list)[0]
    # Mark any files beginning with "compressed" as compressed
    is_compressed = ["compressed" in str(Path(f).stem).lower() for f in cur_files]
    input_dates = [get_dates(f)[0].date() for f in cur_files]
    num_cgslc = sum(is_compressed)

    # If we have set the compressed_slc_plan to be the last per ministack,
    # we want to make the shortest baseline interferograms.
    # So we should make the output index relative to the most recent compressed SLC
    # https://github.com/isce-framework/dolphin/blob/14ac66e49a8e8e66e9b74fc9eb4f0d232ab0924c/src/dolphin/stack.py#L488
    if compressed_slc_plan == CompressedSlcPlan.LAST_PER_MINISTACK:
        output_reference_idx = max(0, num_cgslc - 1)
        # No extra reference date: this would need dolphin , as currently (2026-02-10)
        # the `sequential` workflow uses the extra date to decide what
        # `new_compressed_slc_reference_idx` should be.
        return output_reference_idx, None

    output_reference_idx = 0
    extra_reference_date: datetime.datetime | None = None
    reference_dates = sorted({d.date() for d in reference_datetimes})

    for ref_date in reference_dates:
        # Find the nearest index that is greater than or equal to the reference date
        candidate_dates = [d for d in input_dates if d >= ref_date]
        if not candidate_dates:
            continue
        nearest_idx = _get_first_after_selected(input_dates, ref_date)

        if nearest_idx == 0:
            # We're only making a change if it's after the first date
            # (we're looking for mid-stack changes)
            continue
        elif is_compressed[nearest_idx]:
            # Update the output_reference_idx for compressed SLCs
            output_reference_idx = nearest_idx
            # But if it's a compressed SLC, it's not an "extra" reference date
            # This will move forward in time as we iterate over the reference dates
        else:
            # Set extra_reference_date for non-compressed SLCs
            inp_date = input_dates[nearest_idx]
            # Don't use this SLC if it's before the requested changeover; only after
            if inp_date >= ref_date:
                extra_reference_date = inp_date

    return output_reference_idx, extra_reference_date


def _parse_reference_date_json(
    reference_date_json: Path | str | None, frame_id: int | str
):
    reference_datetimes: list[datetime.datetime] = []
    if reference_date_json is not None:
        with open(reference_date_json) as f:
            reference_data = json.load(f)
            if "data" in reference_data:
                reference_date_strs = reference_data["data"].get(str(frame_id), [])
            else:
                reference_date_strs = reference_data.get(str(frame_id), [])
            reference_datetimes = [
                datetime.datetime.fromisoformat(s) for s in reference_date_strs
            ]
    else:
        reference_datetimes = []
    return reference_datetimes


def _get_frame_bbox(
    frame_to_bounds_json: Path | str | None, frame_id: int | str
) -> tuple[int, Bbox]:
    """Look up the EPSG and bounding box for a frame from the frame-to-bounds JSON."""
    if frame_to_bounds_json is None:
        frame_to_bounds_json = fetch_nisar_frame_to_bounds_file()
    with open(frame_to_bounds_json) as f:
        frame_data = json.load(f)
    if "data" in frame_data:
        frame_data = frame_data["data"]
    key = str(frame_id)
    if key not in frame_data:
        raise ValueError(f"Frame {frame_id} not found in {frame_to_bounds_json}")
    entry = frame_data[key]
    epsg = int(entry["epsg"])
    bounds = Bbox(entry["xmin"], entry["ymin"], entry["xmax"], entry["ymax"])
    return epsg, bounds


def _parse_algorithm_overrides(
    overrides_file: Path | str | None, frame_id: int | str
) -> dict[str, Any]:
    """Find the frame-specific parameters to override for algorithm_parameters."""
    if overrides_file is not None:
        with open(overrides_file) as f:
            overrides = json.load(f)
            if "data" in overrides:
                return overrides["data"].get(str(frame_id), {})
            else:
                return overrides.get(str(frame_id), {})
    return {}


def _nested_update(base: dict, updates: dict):
    for k, v in updates.items():
        if isinstance(v, dict):
            base[k] = _nested_update(base.get(k, {}), v)
        else:
            base[k] = v
    return base


def _create_forward_mode_network(
    nearest_n: int = 3,
    cslc_file_list: Optional[Iterable[PathOrStr]] = None,
    redo_reference: bool = True,
) -> InterferogramNetwork:
    """Create a smaller interferogram network using only the last date.

    For forward mode where we only wish to produce one new product,
    we can unwrap just a subset of the full network (which is,
    for 15 new SLC dates, a network of 42 interferograms).

    Since we use nearest-3 unwrapping, we can just use the last 4 dates,
    create that nearest-3 network, and unwrap it.
    We use dolphin's "manual index" option in the `InterferogramNetwork` to
    select the last 4 dates.

    When ``cslc_file_list`` is given, assert the stack is deep enough: the
    manual indexes reach back ``nearest_n + 1`` positions from the last date,
    so the ministack must contain at least that many *real* GSLCs. Compressed
    SLCs don't count: dolphin builds the manual-index network from the
    phase-linked real-date outputs only. Undercounting produces an `IndexError`
    deep in `dolphin.interferogram._make_ifg_pairs` instead of failing here.

    When ``redo_reference`` is False, the compressed SLC epoch is kept as a node
    of the unwrapped network (dolphin's `compressed_reference_anchor`), so the
    product can stay referenced to it.
    """
    min_slc = nearest_n + 1
    if cslc_file_list is not None:
        num_real_slc = sum(
            1 for f in cslc_file_list if "compressed" not in str(f).lower()
        )
        if num_real_slc < min_slc:
            raise InputValidationError(
                f"Forward mode nearest-{nearest_n} network requires at least"
                f" {min_slc} real GSLCs (CCSLCs don't count toward this depth),"
                f" but found only {num_real_slc}.",
                error_code=2001,
            )

    indexes = [
        (-2, -1),
        (-3, -1),
        (-4, -1),
        (-3, -2),
        (-4, -2),
        (-4, -3),
    ]
    if nearest_n == 4:
        indexes.extend([(-5, -1), (-5, -2), (-5, -3), (-5, -4)])
    if redo_reference:
        return InterferogramNetwork(indexes=indexes)
    # Without re-referencing, the compressed epoch must be a network node.
    if not _DOLPHIN_HAS_ANCHOR:
        msg = (
            "forward_redo_reference: false needs a dolphin version with"
            " InterferogramNetwork.compressed_reference_anchor"
        )
        raise ValueError(msg)
    return InterferogramNetwork(indexes=indexes, compressed_reference_anchor=True)


class StaticLayersRunConfig(RunConfig):
    """Run configuration for NISAR static layers workflow."""

    model_config = ConfigDict(extra="allow")
    dynamic_ancillary_file_group: StaticLayersDynamicAncillaryFileGroup
    create_3band_los: bool = Field(
        False,
        description="Create optional 3-band LOS output (East/North/Up)",
    )
    product_spacing_m: Optional[int] = Field(
        None,
        description=(
            "Resample geometry to this spacing (meters). If None, uses native DEM"
            " resolution."
        ),
    )
