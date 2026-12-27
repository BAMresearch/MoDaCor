# SPDX-License-Identifier: BSD-3-Clause
# /usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modacor.client import RuntimeClient
from modacor.debug.pipeline_tracer import PlainUnicodeRenderer
from modacor.io.io_sinks import IoSinks
from modacor.io.io_sources import IoSources
from modacor.io.runtime_support import build_sinks_from_specs, build_sources_from_specs, write_processing_data_hdf
from modacor.runner import run_pipeline_job

__all__ = ["main"]


def _parse_ref_path(spec: str) -> tuple[str, Path]:
    ref, sep, location = spec.partition("=")
    if sep == "" or not ref.strip() or not location.strip():
        raise argparse.ArgumentTypeError(f"Invalid mapping {spec!r}. Use the form 'reference=/path/to/resource'.")
    return ref.strip(), Path(location.strip())


def _parse_trace_watch(entries: list[str] | None) -> dict[str, list[str]]:
    watch: dict[str, list[str]] = {}
    if not entries:
        return watch

    for item in entries:
        bundle, sep, keys_raw = item.partition(":")
        if sep == "" or not bundle.strip() or not keys_raw.strip():
            raise ValueError(f"Invalid --trace-watch value {item!r}. Use 'bundle:key[,key...]'.")
        keys = [key.strip() for key in keys_raw.split(",") if key.strip()]
        if not keys:
            raise ValueError(f"Invalid --trace-watch value {item!r}: no keys supplied.")
        watch.setdefault(bundle.strip(), []).extend(keys)
    return watch


def _http_request_json(base_url: str, method: str, path: str, payload: dict | None = None) -> dict | list | None:
    return RuntimeClient(base_url).request(method, path, payload=payload)


def _build_sources(
    hdf_sources: list[tuple[str, Path]] | None,
    yaml_sources: list[tuple[str, Path]] | None,
) -> IoSources:
    specs = [{"ref": ref, "type": "hdf", "location": path} for ref, path in hdf_sources or []]
    specs.extend({"ref": ref, "type": "yaml", "location": path} for ref, path in yaml_sources or [])
    return build_sources_from_specs(specs)


def _build_sinks(csv_sinks: list[tuple[str, Path]] | None) -> IoSinks:
    specs = [{"ref": ref, "type": "csv", "location": path} for ref, path in csv_sinks or []]
    return build_sinks_from_specs(specs)


def _add_run_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    run_parser = subparsers.add_parser(
        "run",
        help="Run a MoDaCor pipeline configuration.",
        description=(
            "Run a pipeline YAML once in this process, with the sources and sinks given here, and optionally write"
            " the resulting ProcessingData to HDF5."
        ),
    )
    run_parser.add_argument("--pipeline", required=True, type=Path, help="Path to a pipeline YAML file.")
    run_parser.add_argument(
        "--hdf-source",
        action="append",
        type=_parse_ref_path,
        default=[],
        metavar="REF=PATH",
        help="Register an HDF source (repeatable).",
    )
    run_parser.add_argument(
        "--yaml-source",
        action="append",
        type=_parse_ref_path,
        default=[],
        metavar="REF=PATH",
        help="Register a YAML source (repeatable).",
    )
    run_parser.add_argument(
        "--csv-sink",
        action="append",
        type=_parse_ref_path,
        default=[],
        metavar="REF=PATH",
        help="Register a CSV sink (repeatable).",
    )
    run_parser.add_argument("--trace", action="store_true", help="Enable tracing and attach trace events.")
    run_parser.add_argument(
        "--trace-watch",
        action="append",
        default=[],
        metavar="BUNDLE:KEY[,KEY...]",
        help="Tracer watch spec (repeatable), for example 'sample:signal,Q'.",
    )
    run_parser.add_argument(
        "--trace-snapshot-processing-data",
        action="store_true",
        help="Capture full ProcessingData snapshots after traced steps for HDF output.",
    )
    run_parser.add_argument(
        "--trace-snapshot-step",
        action="append",
        default=[],
        metavar="STEP_ID",
        help="Limit ProcessingData trace snapshots to this step id (repeatable).",
    )
    run_parser.add_argument(
        "--stop-after",
        default=None,
        metavar="STEP_ID",
        help="Stop execution after this step id (inclusive).",
    )
    run_parser.add_argument(
        "--write-hdf",
        default=None,
        type=Path,
        metavar="PATH",
        help="Write selected ProcessingData paths to an HDF5 output file.",
    )
    run_parser.add_argument(
        "--write-path",
        action="append",
        default=[],
        metavar="PROCESSING_PATH",
        help="ProcessingData path to export to HDF (repeatable).",
    )
    run_parser.add_argument(
        "--write-all-processing-data",
        action="store_true",
        help="Export all BaseData entries currently present in ProcessingData to HDF.",
    )
    run_parser.add_argument(
        "--run-name",
        default="default",
        help="Run label written under /processing/<...>/<run-name> in the HDF output.",
    )
    run_parser.add_argument(
        "--trace-report-lines",
        default=0,
        type=int,
        metavar="N",
        help="If tracing is enabled, print the last N trace lines (0 disables report output).",
    )


def _add_serve_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the MoDaCor runtime API service.",
        description=(
            "Start the runtime API service (HTTP; needs the server extras), which keeps pipelines alive in sessions"
            " for repeated and partial reruns. Drive it with 'modacor session' or the Python client."
        ),
    )
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host for the HTTP server.")
    serve_parser.add_argument("--port", default=8000, type=int, help="Bind port for the HTTP server.")
    serve_parser.add_argument("--log-file", type=Path, help="Also write runtime logs to this file.")
    serve_parser.add_argument(
        "--log-level",
        choices=("debug", "info", "warning", "error", "critical"),
        default="info",
        help="Runtime console and file logging level.",
    )
    serve_parser.add_argument(
        "--runtime-policy",
        choices=("trusted", "restricted"),
        default="trusted",
        help="Runtime API trust policy. Use 'restricted' for network-facing/container deployments.",
    )
    serve_parser.add_argument(
        "--read-root",
        action="append",
        type=Path,
        default=[],
        metavar="PATH",
        help="Allowed read root for pipeline YAML paths and file-backed sources. Repeatable.",
    )
    serve_parser.add_argument(
        "--write-root",
        action="append",
        type=Path,
        default=[],
        metavar="PATH",
        help="Allowed write root for file-backed sinks and write_hdf output. Repeatable.",
    )
    serve_parser.add_argument(
        "--max-sessions",
        type=int,
        default=None,
        help="Maximum number of in-memory sessions accepted by this process.",
    )
    serve_parser.add_argument(
        "--max-pipeline-yaml-bytes",
        type=int,
        default=None,
        help="Maximum accepted pipeline YAML payload size in bytes.",
    )
    serve_parser.add_argument(
        "--max-expanded-pipeline-steps",
        type=int,
        default=None,
        help="Maximum number of executable steps after pipeline block expansion.",
    )
    serve_parser.add_argument(
        "--max-buffer-upload-bytes",
        type=int,
        default=None,
        help="Maximum accepted source buffer array upload size in bytes.",
    )


def _add_session_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    session_parser = subparsers.add_parser(
        "session",
        help="Manage runtime service sessions.",
        description=(
            "Manage the sessions of a running runtime service (see 'modacor serve'): create them, register sources"
            " and sinks, process, and inspect runs and errors. Each command prints the service's JSON response."
        ),
    )
    session_parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="Runtime service base URL.",
    )
    session_subparsers = session_parser.add_subparsers(dest="session_command", required=True)

    session_subparsers.add_parser("list", help="List sessions.", description="List sessions.")

    create_parser = session_subparsers.add_parser("create", help="Create a session.", description="Create a session.")
    create_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")
    create_parser.add_argument("--name", default=None, help="Human-readable name of the session.")
    create_parser.add_argument(
        "--source-template",
        default=None,
        help="Optional source template/profile name (for example 'mouse' or 'saxsess').",
    )
    create_group = create_parser.add_mutually_exclusive_group(required=True)
    create_group.add_argument(
        "--pipeline-yaml-path",
        type=Path,
        help="Pipeline YAML path, as the service sees it; refused in restricted policy (use --pipeline-yaml-text).",
    )
    create_group.add_argument("--pipeline-yaml-text", help="The pipeline YAML itself, as text.")
    create_parser.add_argument("--trace", action="store_true", help="Enable tracing of the session's runs.")
    create_parser.add_argument(
        "--trace-watch",
        action="append",
        default=[],
        metavar="BUNDLE:KEY[,KEY...]",
        help="Tracer watch spec (repeatable).",
    )
    create_parser.add_argument(
        "--trace-snapshot-processing-data",
        action="store_true",
        help="Capture full ProcessingData snapshots after traced steps for HDF output.",
    )
    create_parser.add_argument(
        "--trace-snapshot-step",
        action="append",
        default=[],
        metavar="STEP_ID",
        help="Limit ProcessingData trace snapshots to this step id (repeatable).",
    )
    create_parser.add_argument(
        "--no-auto-full-reset-on-partial-error",
        action="store_true",
        help="Disable automatic full reset fallback after partial failures.",
    )

    delete_parser = session_subparsers.add_parser("delete", help="Delete a session.", description="Delete a session.")
    delete_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")

    status_parser = session_subparsers.add_parser(
        "status", help="Get session details.", description="Get session details."
    )
    status_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")

    last_error_parser = session_subparsers.add_parser(
        "last-error", help="Get latest error diagnostics.", description="Get latest error diagnostics."
    )
    last_error_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")

    set_source_parser = session_subparsers.add_parser(
        "set-source", help="Upsert one source registration.", description="Upsert one source registration."
    )
    set_source_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")
    set_source_parser.add_argument("--ref", required=True, help="Reference name the pipeline uses for this source.")
    set_source_parser.add_argument(
        "--type", required=True, dest="source_type", help="Source type, such as hdf, yaml, csv, tiled or buffer."
    )
    set_source_parser.add_argument(
        "--location",
        required=True,
        help="Source path or URI. URI schemes are preserved for remote sources such as Tiled.",
    )
    set_source_parser.add_argument(
        "--kwargs-json",
        default="{}",
        help="JSON object with extra source kwargs (default '{}').",
    )

    set_sink_parser = session_subparsers.add_parser(
        "set-sink", help="Upsert one sink registration.", description="Upsert one sink registration."
    )
    set_sink_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")
    set_sink_parser.add_argument("--ref", required=True, help="Reference name the pipeline uses for this sink.")
    set_sink_parser.add_argument(
        "--type", required=True, dest="sink_type", help="Sink type, such as hdf, csv, plotly_json or tiled."
    )
    set_sink_parser.add_argument(
        "--location",
        required=True,
        help="Sink path or URI. URI schemes are preserved for remote sinks such as Tiled.",
    )
    set_sink_parser.add_argument(
        "--kwargs-json",
        default="{}",
        help="JSON object with extra sink kwargs (default '{}').",
    )

    set_sample_parser = session_subparsers.add_parser(
        "set-sample",
        help="Shortcut to upsert the 'sample' source reference.",
        description="Shortcut to upsert the 'sample' source reference.",
    )
    set_sample_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")
    set_sample_parser.add_argument(
        "--location",
        required=True,
        help="Sample source path or URI. URI schemes are preserved for remote sources such as Tiled.",
    )
    set_sample_parser.add_argument("--type", default="hdf", dest="source_type", help="Source type (default 'hdf').")
    set_sample_parser.add_argument(
        "--kwargs-json",
        default="{}",
        help="JSON object with extra source kwargs (default '{}').",
    )

    del_source_parser = session_subparsers.add_parser(
        "delete-source", help="Delete one source registration.", description="Delete one source registration."
    )
    del_source_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")
    del_source_parser.add_argument("--ref", required=True, help="Reference name of the source to delete.")

    del_sink_parser = session_subparsers.add_parser(
        "delete-sink", help="Delete one sink registration.", description="Delete one sink registration."
    )
    del_sink_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")
    del_sink_parser.add_argument("--ref", required=True, help="Reference name of the sink to delete.")

    process_parser = session_subparsers.add_parser(
        "process", help="Trigger processing.", description="Trigger processing."
    )
    process_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")
    process_parser.add_argument(
        "--mode",
        required=True,
        choices=["partial", "full", "auto"],
        help=(
            "full: rerun everything; partial: rerun only the steps that depend on the changed sources or keys"
            " (a full rerun if there is no previous result); auto: partial if possible, else full."
        ),
    )
    process_parser.add_argument(
        "--changed-source",
        action="append",
        default=[],
        dest="changed_sources",
        help=("Reference of a source whose data changed (repeatable); partial mode needs this or --changed-key."),
    )
    process_parser.add_argument(
        "--changed-key",
        action="append",
        default=[],
        dest="changed_keys",
        help="A changed key, such as 'sample.signal', for a tighter partial rerun (repeatable).",
    )
    process_parser.add_argument("--run-name", default=None, help="Label of this run in its record and HDF output.")
    process_parser.add_argument(
        "--write-hdf-path",
        default=None,
        type=Path,
        help=(
            "Write the run's ProcessingData, pipeline and trace to this HDF5 file (under a --write-root in"
            " restricted policy)."
        ),
    )
    process_parser.add_argument(
        "--write-all-processing-data",
        action="store_true",
        help="With --write-hdf-path: export every BaseData entry in ProcessingData.",
    )
    process_parser.add_argument(
        "--write-path",
        action="append",
        default=[],
        metavar="PROCESSING_PATH",
        help="With --write-hdf-path: a ProcessingData path to export (repeatable).",
    )

    dry_run_parser = session_subparsers.add_parser(
        "dry-run",
        help="Preview dirty-step plan without execution.",
        description="Preview dirty-step plan without execution.",
    )
    dry_run_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")
    dry_run_parser.add_argument(
        "--mode",
        required=True,
        choices=["partial", "full", "auto"],
        help=(
            "full: rerun everything; partial: rerun only the steps that depend on the changed sources or keys"
            " (a full rerun if there is no previous result); auto: partial if possible, else full."
        ),
    )
    dry_run_parser.add_argument(
        "--changed-source",
        action="append",
        default=[],
        dest="changed_sources",
        help=("Reference of a source whose data changed (repeatable); partial mode needs this or --changed-key."),
    )
    dry_run_parser.add_argument(
        "--changed-key",
        action="append",
        default=[],
        dest="changed_keys",
        help="A changed key, such as 'sample.signal', for a tighter partial rerun (repeatable).",
    )

    reset_parser = session_subparsers.add_parser(
        "reset", help="Reset session runtime state.", description="Reset session runtime state."
    )
    reset_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")
    reset_parser.add_argument(
        "--mode",
        required=True,
        choices=["partial", "full"],
        help="partial: return the session to idle, keeping its last result and error; full: also clear those.",
    )

    runs_parser = session_subparsers.add_parser(
        "runs", help="List runs or fetch one run.", description="List runs or fetch one run."
    )
    runs_parser.add_argument("--session-id", required=True, help="Identifier of the session on the service.")
    runs_parser.add_argument("--run-id", default=None, help="Fetch this run only; without it, list the runs.")

    session_subparsers.add_parser(
        "templates",
        help="List available source templates/profiles.",
        description="List available source templates/profiles.",
    )


def _run_command(args: argparse.Namespace) -> int:
    trace_watch = _parse_trace_watch(args.trace_watch)
    sources = _build_sources(hdf_sources=args.hdf_source, yaml_sources=args.yaml_source)
    sinks = _build_sinks(csv_sinks=args.csv_sink)
    snapshot_processing_data = bool(args.trace_snapshot_processing_data or args.trace_snapshot_step)

    result = run_pipeline_job(
        args.pipeline,
        sources=sources,
        sinks=sinks,
        trace=bool(args.trace or snapshot_processing_data),
        trace_watch=trace_watch,
        tracer_kwargs={
            "snapshot_processing_data": snapshot_processing_data,
            "snapshot_step_ids": set(args.trace_snapshot_step),
        },
        stop_after=args.stop_after,
    )

    if args.write_hdf is not None:
        write_processing_data_hdf(
            {
                "path": str(args.write_hdf),
                "data_paths": list(args.write_path),
                "write_all_processing_data": bool(args.write_all_processing_data),
            },
            run_name=args.run_name,
            result=result,
        )
        print(f"Wrote HDF output: {args.write_hdf}")

    print(f"Executed {len(result.executed_steps)} step(s).")
    if result.stopped_after_step is not None:
        print(f"Stopped after step: {result.stopped_after_step}")

    if args.trace and args.trace_report_lines > 0 and result.tracer is not None:
        print(result.tracer.last_report(args.trace_report_lines, renderer=PlainUnicodeRenderer()))

    return 0


def _serve_command(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("uvicorn is not installed. Install server extras: pip install modacor[server].") from exc

    from modacor.server.api import create_app
    from modacor.server.logging_setup import configure_server_logging
    from modacor.server.runtime_policy import RuntimePolicy

    configure_server_logging(log_file=args.log_file, log_level=args.log_level)
    policy_kwargs = {
        "source_read_roots": tuple(args.read_root),
        "pipeline_yaml_read_roots": tuple(args.read_root),
        "sink_write_roots": tuple(args.write_root),
        "max_sessions": args.max_sessions,
        "max_pipeline_yaml_bytes": args.max_pipeline_yaml_bytes,
        "max_expanded_pipeline_steps": args.max_expanded_pipeline_steps,
        "max_buffer_upload_bytes": args.max_buffer_upload_bytes,
    }
    if args.runtime_policy == "restricted":
        policy = RuntimePolicy.restricted(**policy_kwargs)
    else:
        policy = RuntimePolicy.trusted(**policy_kwargs)

    app = create_app(runtime_policy=policy)
    uvicorn.run(app, host=args.host, port=args.port, log_config=None, log_level=args.log_level)
    return 0


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _session_list(base_url: str, args: argparse.Namespace) -> int:  # noqa: ARG001
    _print_json(_http_request_json(base_url, "GET", "/v1/sessions"))
    return 0


def _session_create(base_url: str, args: argparse.Namespace) -> int:
    pipeline_payload: dict[str, str]
    if args.pipeline_yaml_path is not None:
        pipeline_payload = {"yaml_path": str(args.pipeline_yaml_path)}
    else:
        pipeline_payload = {"yaml_text": str(args.pipeline_yaml_text)}

    snapshot_processing_data = bool(args.trace_snapshot_processing_data or args.trace_snapshot_step)
    payload = {
        "session_id": args.session_id,
        "name": args.name,
        "pipeline": pipeline_payload,
        "trace": {
            "enabled": bool(args.trace or snapshot_processing_data),
            "watch": _parse_trace_watch(args.trace_watch),
            "record_only_on_change": True,
            "snapshot_processing_data": snapshot_processing_data,
            "snapshot_step_ids": list(args.trace_snapshot_step),
        },
        "auto_full_reset_on_partial_error": not bool(args.no_auto_full_reset_on_partial_error),
    }
    if args.source_template is not None:
        payload["source_profile"] = str(args.source_template)
    _print_json(_http_request_json(base_url, "POST", "/v1/sessions", payload))
    return 0


def _session_delete(base_url: str, args: argparse.Namespace) -> int:
    _http_request_json(base_url, "DELETE", f"/v1/sessions/{args.session_id}")
    print(f"Deleted session: {args.session_id}")
    return 0


def _session_status(base_url: str, args: argparse.Namespace) -> int:
    _print_json(_http_request_json(base_url, "GET", f"/v1/sessions/{args.session_id}"))
    return 0


def _session_last_error(base_url: str, args: argparse.Namespace) -> int:
    _print_json(_http_request_json(base_url, "GET", f"/v1/sessions/{args.session_id}/errors/latest"))
    return 0


def _session_set_source(base_url: str, args: argparse.Namespace) -> int:
    try:
        kwargs_obj = json.loads(args.kwargs_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --kwargs-json payload: {exc}") from exc
    if not isinstance(kwargs_obj, dict):
        raise ValueError("--kwargs-json must decode to an object/dict.")

    payload = {
        "sources": [
            {
                "ref": args.ref,
                "type": args.source_type,
                "location": str(args.location),
                "kwargs": kwargs_obj,
            }
        ]
    }
    _print_json(_http_request_json(base_url, "PUT", f"/v1/sessions/{args.session_id}/sources", payload))
    return 0


def _session_set_sink(base_url: str, args: argparse.Namespace) -> int:
    try:
        kwargs_obj = json.loads(args.kwargs_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --kwargs-json payload: {exc}") from exc
    if not isinstance(kwargs_obj, dict):
        raise ValueError("--kwargs-json must decode to an object/dict.")

    payload = {
        "sinks": [
            {
                "ref": args.ref,
                "type": args.sink_type,
                "location": str(args.location),
                "kwargs": kwargs_obj,
            }
        ]
    }
    _print_json(_http_request_json(base_url, "PUT", f"/v1/sessions/{args.session_id}/sinks", payload))
    return 0


def _session_set_sample(base_url: str, args: argparse.Namespace) -> int:
    try:
        kwargs_obj = json.loads(args.kwargs_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --kwargs-json payload: {exc}") from exc
    if not isinstance(kwargs_obj, dict):
        raise ValueError("--kwargs-json must decode to an object/dict.")

    payload = {
        "location": str(args.location),
        "type": args.source_type,
        "kwargs": kwargs_obj,
    }
    _print_json(_http_request_json(base_url, "POST", f"/v1/sessions/{args.session_id}/sample", payload))
    return 0


def _session_delete_source(base_url: str, args: argparse.Namespace) -> int:
    _http_request_json(base_url, "DELETE", f"/v1/sessions/{args.session_id}/sources/{args.ref}")
    print(f"Deleted source '{args.ref}' from session '{args.session_id}'.")
    return 0


def _session_delete_sink(base_url: str, args: argparse.Namespace) -> int:
    _http_request_json(base_url, "DELETE", f"/v1/sessions/{args.session_id}/sinks/{args.ref}")
    print(f"Deleted sink '{args.ref}' from session '{args.session_id}'.")
    return 0


def _session_process(base_url: str, args: argparse.Namespace) -> int:
    payload: dict[str, object] = {"mode": args.mode}
    if args.changed_sources:
        payload["changed_sources"] = args.changed_sources
    if args.changed_keys:
        payload["changed_keys"] = args.changed_keys
    if args.run_name is not None:
        payload["run_name"] = args.run_name

    if args.write_hdf_path is not None:
        write_hdf: dict[str, object] = {
            "path": str(args.write_hdf_path),
            "write_all_processing_data": bool(args.write_all_processing_data),
        }
        if args.write_path:
            write_hdf["data_paths"] = list(args.write_path)
        payload["write_hdf"] = write_hdf

    _print_json(_http_request_json(base_url, "POST", f"/v1/sessions/{args.session_id}/process", payload))
    return 0


def _session_dry_run(base_url: str, args: argparse.Namespace) -> int:
    payload: dict[str, object] = {"mode": args.mode}
    if args.changed_sources:
        payload["changed_sources"] = args.changed_sources
    if args.changed_keys:
        payload["changed_keys"] = args.changed_keys
    _print_json(_http_request_json(base_url, "POST", f"/v1/sessions/{args.session_id}/process/dry-run", payload))
    return 0


def _session_reset(base_url: str, args: argparse.Namespace) -> int:
    payload = {"mode": args.mode}
    _print_json(_http_request_json(base_url, "POST", f"/v1/sessions/{args.session_id}/reset", payload))
    return 0


def _session_runs(base_url: str, args: argparse.Namespace) -> int:
    path = f"/v1/sessions/{args.session_id}/runs"
    if args.run_id is not None:
        path = f"{path}/{args.run_id}"
    _print_json(_http_request_json(base_url, "GET", path))
    return 0


def _session_templates(base_url: str, args: argparse.Namespace) -> int:  # noqa: ARG001
    _print_json(_http_request_json(base_url, "GET", "/v1/source-templates"))
    return 0


def _session_command(args: argparse.Namespace) -> int:
    handlers = {
        "list": _session_list,
        "create": _session_create,
        "delete": _session_delete,
        "status": _session_status,
        "last-error": _session_last_error,
        "set-source": _session_set_source,
        "set-sink": _session_set_sink,
        "set-sample": _session_set_sample,
        "delete-source": _session_delete_source,
        "delete-sink": _session_delete_sink,
        "process": _session_process,
        "dry-run": _session_dry_run,
        "reset": _session_reset,
        "runs": _session_runs,
        "templates": _session_templates,
    }
    try:
        handler = handlers[args.session_command]
    except KeyError as exc:
        raise ValueError(f"Unknown session command: {args.session_command}") from exc
    return handler(args.url, args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modacor",
        description=(
            "MoDaCor, modular data correction for scattering data: run a correction pipeline once (run), start the"
            " runtime API service (serve), or manage the sessions of a running service (session)."
        ),
        epilog="Use 'modacor <command> --help' for the options of each command.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_run_parser(subparsers)
    _add_serve_parser(subparsers)
    _add_session_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        return _run_command(args)
    if args.command == "serve":
        return _serve_command(args)
    if args.command == "session":
        return _session_command(args)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
