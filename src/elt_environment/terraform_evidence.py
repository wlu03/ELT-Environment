"""Corroborate submitted Airbyte connections without executing solver Terraform."""

from __future__ import annotations

import json
import posixpath
import re
import time
from pathlib import Path, PurePosixPath
from uuid import UUID


# Terraform state records nested module calls as module.NAME[KEY].
# Only the labels identify source declarations. Never retain instance keys.
_MODULE = re.compile(r'module\.([\w-]+)(?:\[(?:\d+|"(?:[^"\\]|\\.)*")\])?(?:\.|$)')


def _state_label(resource: dict) -> str:
    name, path = resource.get("name"), resource.get("module", "")
    if not isinstance(name, str) or not name or "." in name or not isinstance(path, str):
        return ""
    parents = []
    offset = 0
    while offset < len(path):
        step = _MODULE.match(path, offset)
        if not step:
            return ""
        parents.append(step[1])
        offset = step.end()
    return ".".join([*parents, name])


def active_connections(state: Path | None) -> dict[str, dict[str, str]]:
    """Return only the resource labels and UUIDs needed for private replay."""
    if not state or state.is_symlink() or not state.is_file() or state.stat().st_size > 4 << 20:
        return {}
    try:
        resources = json.loads(state.read_bytes())["resources"]
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        return {}
    if not isinstance(resources, list):
        return {}
    connections = {}
    for resource in resources:
        if (
            not isinstance(resource, dict)
            or resource.get("type") != "airbyte_connection"
            or resource.get("mode") != "managed"
        ):
            continue
        name = _state_label(resource)
        instances = resource.get("instances")
        if not name or not isinstance(instances, list):
            continue
        for instance in instances:
            if not isinstance(instance, dict) or instance.get("deposed"):
                continue
            fields = instance.get("attributes")
            if not isinstance(fields, dict):
                continue
            try:
                cid, source, destination = (
                    str(UUID(str(value)))
                    for value in (
                        fields.get("connection_id") or fields.get("id"),
                        fields.get("source_id"),
                        fields.get("destination_id"),
                    )
                )
            except ValueError:
                continue
            evidence = {"name": name, "source_id": source, "destination_id": destination}
            if cid in connections and evidence != connections[cid]:
                return {}
            connections[cid] = evidence
    return connections


def connection_labels(
    files: dict[str, str], *, root: str = "elt", wanted: set[str] | None = None
) -> set[str]:
    """Resolve declarations in the applied root and only the requested local module paths."""
    from elt_taskgen.training.terraform_intent import (
        TERRAFORM_PARSE_DEADLINE_SECONDS,
        TerraformIntentError,
        _block_identity,
        _parse_hcl_in_worker,
    )

    # Read only the captured submission. A nested example does not belong
    # to the running module unless its parent actually calls it.
    directories: dict[str, list[str]] = {}
    for path, text in files.items():
        file = PurePosixPath(path)
        if file.suffix == ".tf" and not file.name.startswith("."):
            directories.setdefault(str(file.parent), []).append(text)
    deadline = time.monotonic() + TERRAFORM_PARSE_DEADLINE_SECONDS
    parsed = {}
    with_modules = any("." in name for name in wanted or ())

    def declarations(directory):
        if directory in parsed:
            return parsed[directory]
        labels, calls = set(), {}
        for text in directories.get(directory, ()):
            if "airbyte_connection" not in text and not (with_modules and "module" in text):
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return set(), {}
            try:
                # The worker isolates untrusted HCL. No interpolation, local
                # command, network request or provider runs here.
                document, tree = _parse_hcl_in_worker(text, deadline_seconds=remaining)
            except TerraformIntentError:
                continue
            for block in tree.children[0].children:
                if block.data != "block":
                    continue
                kind, names = _block_identity(block)
                if kind != "resource" or len(names) != 2 or names[0] != "airbyte_connection":
                    continue
                fields = {
                    str(node.children[0].children[0])
                    for node in block.children[-1].children
                    if node.data == "attribute" and node.children[0].data == "identifier"
                }
                if {"source_id", "destination_id"} <= fields and "." not in names[1]:
                    labels.add(names[1])
            if with_modules and isinstance(document.get("module"), list):
                for call in document["module"]:
                    if not isinstance(call, dict):
                        continue
                    for name, body in call.items():
                        source = body.get("source") if isinstance(body, dict) else None
                        if isinstance(source, str) and source.startswith(("./", "../")):
                            target = posixpath.normpath(posixpath.join(directory, source))
                            if target == "elt" or target.startswith("elt/"):
                                calls[name] = target
        parsed[directory] = (labels, calls)
        return labels, calls

    if root not in directories or not (root == "elt" or root.startswith("elt/")):
        return set()
    labels, _ = declarations(root)
    result = labels.copy()
    # Walk the finite paths in state, avoiding recursion through module cycles.
    for address in wanted or ():
        *parents, label = address.split(".")
        if not parents:
            continue
        current = root
        seen = {current}
        for name in parents:
            _, calls = declarations(current)
            current = calls.get(name)
            if current is None or current in seen:
                break
            seen.add(current)
        else:
            if label in declarations(current)[0]:
                result.add(address)
    return result


def replayable_connections(files: dict, submitted: dict, registered: dict) -> list[str]:
    evidence = submitted.get("terraform_connections", {})
    eligible = set(submitted["connection_ids"]) & registered.keys() & evidence.keys()
    if not eligible:
        return []
    labels = connection_labels(
        files,
        root=submitted.get("terraform_root", "elt"),
        wanted={evidence[cid]["name"] for cid in eligible},
    )
    return sorted(
        cid
        for cid in eligible
        if evidence[cid]["name"] in labels
        and evidence[cid]["source_id"] == registered[cid].get("sourceId")
        and evidence[cid]["destination_id"] == registered[cid].get("destinationId")
    )
