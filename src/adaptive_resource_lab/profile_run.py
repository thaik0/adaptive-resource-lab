"""Focused cProfile workflow for the serial heterogeneous workload.

This module deliberately reuses the benchmark's task construction and the
production serial executor. It is a developer tool for locating time within
the existing simulation path, not a second implementation of that path.
"""

from __future__ import annotations

import cProfile
import io
import pstats
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .benchmark import (
    BENCHMARK_POLICY_NAME,
    build_benchmark_trial_tasks,
    build_stress_benchmark_trial_tasks,
)
from .heterogeneous import WORKLOAD_CLASSES
from .runner import TrialResult, execute_trial_tasks

DEFAULT_PROFILE_REQUEST_COUNT = 60_000
DEFAULT_PROFILE_TRIAL_COUNT = 20
DEFAULT_PROFILE_SERVER_COUNT = 3
PROFILE_WORKER_COUNT = 1
PROFILE_OUTPUT_DIR = Path("profiles")
_STATS_ENTRY_LIMIT = 25
_CALL_COUNT_ENTRY_LIMIT = 10


class ProfileConfigurationError(ValueError):
    """Raised when the focused profiling workload is not well defined."""


@dataclass(frozen=True)
class ProfileFunction:
    """One function entry read from the completed cProfile statistics."""

    filename: str
    line_number: int
    function_name: str
    primitive_calls: int
    total_calls: int
    self_seconds: float
    cumulative_seconds: float

    @property
    def label(self) -> str:
        """Return a compact source-oriented function label."""
        return f"{Path(self.filename).name}:{self.line_number}({self.function_name})"


@dataclass(frozen=True)
class ProfileRunResult:
    """Artifacts and deterministic results from one focused profile run."""

    request_count: int
    trial_count: int
    server_count: int
    worker_count: int
    elapsed_seconds: float
    raw_profile_path: Path
    text_summary_path: Path
    trial_results: tuple[TrialResult, ...]
    cumulative_functions: tuple[ProfileFunction, ...]
    self_time_functions: tuple[ProfileFunction, ...]
    project_functions: tuple[ProfileFunction, ...]
    project_call_count_functions: tuple[ProfileFunction, ...]


def run_profile(
    *,
    request_count: int = DEFAULT_PROFILE_REQUEST_COUNT,
    trial_count: int = DEFAULT_PROFILE_TRIAL_COUNT,
    server_count: int = DEFAULT_PROFILE_SERVER_COUNT,
    output_directory: Path = PROFILE_OUTPUT_DIR,
    print_output: bool = True,
    contextual_backend: str = "python",
) -> ProfileRunResult:
    """Profile serial task construction through ordered result collection.

    The profiled interval begins immediately before the shared benchmark task
    builder and ends after the shared one-worker executor has restored task
    order. It excludes profile artifact writing, pstats formatting, plotting,
    experiment CSV writing, correctness comparisons, and multiprocessing.
    """
    _validate_profile_inputs(request_count, trial_count, server_count)
    output_path = Path(output_directory)
    raw_profile_path = output_path / _profile_filename(
        request_count, trial_count, server_count=server_count, extension="prof"
    )
    text_summary_path = output_path / _profile_filename(
        request_count, trial_count, server_count=server_count, extension="txt"
    )

    profiler = cProfile.Profile()
    started_at = perf_counter()
    profiler.enable()
    try:
        tasks = (
            build_benchmark_trial_tasks(
                request_count, trial_count, contextual_backend=contextual_backend
            )
            if server_count == 3
            else build_stress_benchmark_trial_tasks(
                request_count,
                trial_count,
                server_count,
                contextual_backend=contextual_backend,
            )
        )
        trial_results = tuple(execute_trial_tasks(tasks, workers=PROFILE_WORKER_COUNT))
    finally:
        profiler.disable()
    elapsed_seconds = perf_counter() - started_at

    output_path.mkdir(parents=True, exist_ok=True)
    profiler.dump_stats(str(raw_profile_path))
    all_functions = _load_profile_functions(raw_profile_path)
    cumulative_functions = tuple(
        sorted(
            all_functions,
            key=lambda function: function.cumulative_seconds,
            reverse=True,
        )[:_STATS_ENTRY_LIMIT]
    )
    self_time_functions = tuple(
        sorted(
            all_functions,
            key=lambda function: function.self_seconds,
            reverse=True,
        )[:_STATS_ENTRY_LIMIT]
    )
    all_project_functions = tuple(
        function
        for function in all_functions
        if _is_project_function(function.filename)
    )
    project_functions = tuple(
        sorted(
            all_project_functions,
            key=lambda function: function.cumulative_seconds,
            reverse=True,
        )[:_STATS_ENTRY_LIMIT]
    )
    project_call_count_functions = tuple(
        sorted(
            all_project_functions,
            key=lambda function: function.total_calls,
            reverse=True,
        )[:_CALL_COUNT_ENTRY_LIMIT]
    )

    result = ProfileRunResult(
        request_count=request_count,
        trial_count=trial_count,
        server_count=server_count,
        worker_count=PROFILE_WORKER_COUNT,
        elapsed_seconds=elapsed_seconds,
        raw_profile_path=raw_profile_path,
        text_summary_path=text_summary_path,
        trial_results=trial_results,
        cumulative_functions=cumulative_functions,
        self_time_functions=self_time_functions,
        project_functions=project_functions,
        project_call_count_functions=project_call_count_functions,
    )
    text_summary_path.write_text(_format_text_summary(result), encoding="utf-8")
    if print_output:
        print(format_console_summary(result))
    return result


def format_console_summary(result: ProfileRunResult) -> str:
    """Render the concise command-line completion summary."""
    lines = [
        "Profile complete.",
        "",
        "Workload:",
        f"  {result.request_count:,} requests/trial",
        f"  {result.trial_count} trials",
        f"  {result.server_count} servers",
        f"  {result.worker_count} worker",
        f"  {BENCHMARK_POLICY_NAME}",
        "",
        "Timed/profiled region:",
        "  Task construction -> serial trial execution -> ordered result collection",
        "",
        f"Total elapsed: {result.elapsed_seconds:.2f}s",
        "",
        "Top cumulative-time functions:",
        *_format_console_functions(result.cumulative_functions[:3]),
        "",
        f"Raw profile: {result.raw_profile_path}",
        f"Text summary: {result.text_summary_path}",
    ]
    return "\n".join(lines)


def _validate_profile_inputs(
    request_count: int, trial_count: int, server_count: int
) -> None:
    """Require a positive, balanced workload and a positive trial count."""
    if _is_not_positive_integer(request_count):
        raise ProfileConfigurationError("profile request count must be positive")
    if request_count % len(WORKLOAD_CLASSES) != 0:
        raise ProfileConfigurationError("profile request count must be divisible by three")
    if _is_not_positive_integer(trial_count):
        raise ProfileConfigurationError("profile trial count must be positive")
    if _is_not_positive_integer(server_count):
        raise ProfileConfigurationError("profile server count must be positive")


def _profile_filename(
    request_count: int,
    trial_count: int,
    *,
    server_count: int,
    extension: str,
) -> str:
    """Return the stable local artifact filename for one workload scale."""
    if server_count != 3:
        return f"heterogeneous_{request_count}_{trial_count}_{server_count}_servers.{extension}"
    return f"heterogeneous_{request_count}_{trial_count}.{extension}"


def _load_profile_functions(profile_path: Path) -> tuple[ProfileFunction, ...]:
    """Read function rows from a raw cProfile artifact through pstats."""
    stats = pstats.Stats(str(profile_path))
    return tuple(
        ProfileFunction(
            filename=filename,
            line_number=line_number,
            function_name=function_name,
            primitive_calls=entry[0],
            total_calls=entry[1],
            self_seconds=entry[2],
            cumulative_seconds=entry[3],
        )
        for (filename, line_number, function_name), entry in stats.stats.items()
    )


def _format_text_summary(result: ProfileRunResult) -> str:
    """Build the persistent pstats and project-focused report."""
    sections = [
        "Adaptive Resource Lab serial heterogeneous profile",
        "",
        "Workload:",
        f"  Requests per trial: {result.request_count:,}",
        f"  Trials: {result.trial_count}",
        f"  Servers: {result.server_count}",
        f"  Server-context statistic cells: {result.server_count * len(WORKLOAD_CLASSES)}",
        f"  Workers: {result.worker_count}",
        f"  Policy: {BENCHMARK_POLICY_NAME}",
        f"  Elapsed: {result.elapsed_seconds:.6f}s",
        "",
        "Timed/profiled region:",
        "  task construction -> serial trial execution -> ordered result collection",
        "",
        "Top functions by cumulative time (all code):",
        _format_pstats_section(result.raw_profile_path, pstats.SortKey.CUMULATIVE),
        "",
        "Top functions by total/self time (all code):",
        _format_pstats_section(result.raw_profile_path, pstats.SortKey.TIME),
        "",
        "Project-owned functions by cumulative time:",
        _format_project_function_table(result.project_functions),
        "",
        "Project-owned functions by call count:",
        _format_project_function_table(result.project_call_count_functions),
        "",
    ]
    return "\n".join(sections)


def _format_pstats_section(profile_path: Path, sort_key: pstats.SortKey) -> str:
    """Render one standard pstats view without hiding library functions."""
    stream = io.StringIO()
    stats = pstats.Stats(str(profile_path), stream=stream)
    stats.strip_dirs().sort_stats(sort_key).print_stats(_STATS_ENTRY_LIMIT)
    return stream.getvalue().rstrip()


def _format_project_function_table(
    functions: list[ProfileFunction] | tuple[ProfileFunction, ...],
) -> str:
    """Render project functions with call counts and both timing measures."""
    if not functions:
        return "No project-owned functions were recorded."
    rows = [
        f"{'Function':<62} {'Calls':>12} {'Self(s)':>10} {'Cum(s)':>10}",
        "-" * 100,
    ]
    for function in functions:
        calls = (
            str(function.total_calls)
            if function.primitive_calls == function.total_calls
            else f"{function.total_calls}/{function.primitive_calls}"
        )
        rows.append(
            f"{function.label:<62.62} {calls:>12} "
            f"{function.self_seconds:>10.3f} {function.cumulative_seconds:>10.3f}"
        )
    return "\n".join(rows)


def _format_console_functions(functions: tuple[ProfileFunction, ...]) -> list[str]:
    """Render a few compact cumulative-time entries for the terminal."""
    return [
        f"{index}. {function.label} "
        f"({function.cumulative_seconds:.2f}s cumulative; {function.total_calls} calls)"
        for index, function in enumerate(functions, start=1)
    ]


def _is_project_function(filename: str) -> bool:
    """Return whether a pstats filename identifies this package's source code."""
    return "adaptive_resource_lab" in Path(filename).parts


def _is_not_positive_integer(value: object) -> bool:
    """Return whether a value is not a positive ordinary integer."""
    return isinstance(value, bool) or not isinstance(value, int) or value < 1
