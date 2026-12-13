"""Audit old Airbyte provider copies. Optional APFS compaction leaves independent files."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import os
import secrets
import shutil
import stat
import struct
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / ".state/agent-attempts"
PROVIDERS = Path("workspace/elt/.terraform/providers/registry.terraform.io")
NAME = "terraform-provider-airbyte_v0.6.5"
PATHS = tuple(
    PROVIDERS / ns / "airbyte/0.6.5/linux_arm64" / NAME for ns in ("airbytehq", "airbyte")
)
DAY = 24 * 3600


def _darwin():
    if sys.platform != "darwin":
        raise RuntimeError("Provider compaction requires APFS on macOS")
    lib = ctypes.CDLL(None, use_errno=True)
    # Darwin sys/attr.h, sys/clonefile.h, sys/stdio.h and sys/acl.h.
    ptr = ctypes.c_void_p
    fd, name, size = ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t
    lib.fgetattrlist.argtypes = [fd, ptr, ptr, size, ctypes.c_uint]
    lib.fsetattrlist.argtypes = [fd, ptr, ptr, size, ctypes.c_ulong]
    lib.fclonefileat.argtypes = [fd, fd, name, ctypes.c_uint]
    lib.renameatx_np.argtypes = [fd, name, fd, name, ctypes.c_uint]
    lib.flistxattr.argtypes = [fd, ptr, size, ctypes.c_int]
    lib.flistxattr.restype = ctypes.c_ssize_t
    lib.fgetxattr.argtypes = [fd, name, ptr, size, ctypes.c_uint, ctypes.c_int]
    lib.fgetxattr.restype = ctypes.c_ssize_t
    lib.acl_get_fd_np.argtypes = [fd, ctypes.c_int]
    lib.acl_get_fd_np.restype = ptr
    lib.acl_free.argtypes = [ptr]
    return lib


def _check(status):
    if status:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _attribute(lib, fd, common, extended, size):
    request = struct.pack("=HH5I", 5, 0, common, 0, 0, 0, extended)
    buf = ctypes.create_string_buffer(size)
    _check(lib.fgetattrlist(fd, request, buf, size, 0x20 if extended else 0))
    if struct.unpack_from("=I", buf.raw)[0] != size:
        raise RuntimeError("Unexpected APFS attribute size")
    return buf.raw[4:]


def _private(lib, fd):
    # ATTR_CMN_RETURNED_ATTRS and ATTR_CMNEXT_PRIVATESIZE.
    data = _attribute(lib, fd, 0x80000000, 8, 32)
    returned, count = struct.unpack_from("=Iq", data, 16)
    if returned != 8 or count < 0:
        raise RuntimeError("The volume does not report private allocation")
    return count


def _birth(lib, fd):
    return _attribute(lib, fd, 0x200, 0, 20)  # ATTR_CMN_CRTIME, struct timespec


def _provenance(lib, fd):
    # macOS may add provenance when creating a file, including via fclonefileat.
    # Never clear it. Skip files with any other extended attributes.
    name = b"com.apple.provenance"
    names = ctypes.create_string_buffer(len(name) + 1)
    n = lib.flistxattr(fd, names, len(names), 0)
    if n == 0:
        return None
    if n != len(names) or names.value != name:
        return False
    value = ctypes.create_string_buffer(256)
    n = lib.fgetxattr(fd, name, value, len(value), 0, 0)
    return value.raw[:n] if n > 0 else False


def _plain(lib, fd, info):
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_flags
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) != 0o755
        or _provenance(lib, fd) is False
    ):
        return False
    acl = lib.acl_get_fd_np(fd, 0x100)  # ACL_TYPE_EXTENDED
    if acl:
        lib.acl_free(acl)
        return False
    return ctypes.get_errno() == errno.ENOENT


@contextmanager
def _directory(root, relative):
    # Open each fixed path component without following links, including the attempt.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    parent = os.open(root, flags)
    try:
        for component in relative.parts:
            child = os.open(component, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        yield parent
    finally:
        os.close(parent)


def _open(parent, name):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    return os.fdopen(os.open(name, flags, dir_fd=parent), "rb")


def _version(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _metadata(info):
    return info.st_uid, info.st_gid, info.st_mode, info.st_size, info.st_mtime_ns


@dataclass(frozen=True)
class Copy:
    relative: Path
    version: tuple
    digest: str
    private: int


def _inspect(lib, parent, relative, cutoff):
    with _open(parent, NAME) as file:
        fd = file.fileno()
        info = os.fstat(fd)
        if info.st_mtime > cutoff or not _plain(lib, fd, info):
            return None
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        if _version(info) != _version(os.fstat(fd)):
            raise RuntimeError("Provider changed during inspection")
        return Copy(relative, _version(info), digest, _private(lib, fd))


def _activity(attempt):
    workspace, log = attempt / "workspace", attempt / "worker.log"
    if attempt.is_symlink() or not attempt.is_dir() or workspace.is_symlink() or log.is_symlink():
        return None
    if not log.is_file() or not workspace.is_dir():
        return None
    return max(p.stat().st_mtime for p in (attempt, workspace, log))


def _scan(lib, root, cutoff):
    groups = defaultdict(list)
    skipped = Counter()
    for attempt in sorted(root.glob("agent-*")):
        last = _activity(attempt)
        if last is None:
            continue
        if last > cutoff:
            skipped["recent_attempts"] += 1
            continue
        for path in PATHS:
            relative = Path(attempt.name) / path
            try:
                with _directory(root, relative.parent) as parent:
                    item = _inspect(lib, parent, relative, cutoff)
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError as error:
                if error.errno not in (errno.ELOOP, errno.EISDIR):
                    raise
                item = None
            if item is None:
                skipped["unusual_or_recent_files"] += 1
            else:
                groups[item.digest].append(item)
    return groups, skipped


def _require_idle(root):
    # Check only open files under the selected tree and running bind mounts.
    listing = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-Fn", "+D", str(root)],
        capture_output=True,
        timeout=90,
    )
    if listing.returncode != 1 or listing.stdout or listing.stderr:
        raise RuntimeError("Attempt files are open or the open-file check failed")
    if shutil.which("docker"):
        ids = subprocess.check_output(["docker", "ps", "-q"], text=True, timeout=30).split()
        if ids:
            mounts = subprocess.check_output(
                [
                    "docker",
                    "inspect",
                    "--format",
                    "{{range .Mounts}}{{println .Source}}{{end}}",
                    *ids,
                ],
                text=True,
                timeout=60,
            )
            for source in mounts.splitlines():
                if source.startswith("/"):
                    path = Path(source).resolve()
                    if root.is_relative_to(path) or path.is_relative_to(root):
                        raise RuntimeError("An active container may be using this directory")


def _replace(lib, source, parent, item):
    # RENAME_SWAP keeps the original file until the published clone has been checked.
    temp = f".provider-copy-{secrets.token_hex(12)}".encode()
    name = os.fsencode(NAME)
    parent_before = os.fstat(parent)
    with _open(parent, NAME) as old:
        info = os.fstat(old.fileno())
        if item.version != _version(info) or not _plain(lib, old.fileno(), info):
            raise RuntimeError("A target changed after the scan")
        birth = _birth(lib, old.fileno())
        provenance = _provenance(lib, old.fileno())
        _check(lib.fclonefileat(source, parent, temp, 2))  # CLONE_NOOWNERCOPY
        swapped = False
        staged = None
        try:
            with _open(parent, temp) as clone:
                fd = clone.fileno()
                staged = os.fstat(fd)
                if hashlib.file_digest(clone, "sha256").hexdigest() != item.digest:
                    raise RuntimeError("Cloned content differs")
                os.utime(fd, ns=(info.st_atime_ns, info.st_mtime_ns))
                request = struct.pack("=HH5I", 5, 0, 0x200, 0, 0, 0, 0)
                _check(lib.fsetattrlist(fd, request, birth, len(birth), 0))
                new = os.fstat(fd)
                if (
                    not _plain(lib, fd, new)
                    or (provenance is not None and _provenance(lib, fd) != provenance)
                    or _metadata(new) != _metadata(info)
                    or _birth(lib, fd) != birth
                    or _private(lib, fd) != 0
                ):
                    raise RuntimeError("Clone metadata or shared allocation differs")
                if _version(
                    os.stat(name, dir_fd=parent, follow_symlinks=False)
                ) != item.version or _version(
                    os.stat(temp, dir_fd=parent, follow_symlinks=False)
                ) != _version(new):
                    raise RuntimeError("A target changed while staging")
                _check(lib.renameatx_np(parent, temp, parent, name, 2))
                swapped = True
                replaced = os.stat(temp, dir_fd=parent, follow_symlinks=False)
                published = os.stat(name, dir_fd=parent, follow_symlinks=False)
                if not os.path.samestat(new, published) or not os.path.samestat(info, replaced):
                    raise RuntimeError(
                        f"Unexpected files after swap, retained {temp!r} for recovery"
                    )
                if _metadata(info) != _metadata(replaced) or _metadata(new) != _metadata(published):
                    _check(lib.renameatx_np(parent, temp, parent, name, 2))
                    swapped = False
                    raise RuntimeError("Unexpected files after the swap, reverted")
        finally:
            # If post-swap inspection failed, preserve the old inode for recovery.
            if (
                not swapped
                and staged
                and os.path.samestat(staged, os.stat(temp, dir_fd=parent, follow_symlinks=False))
            ):
                os.unlink(temp, dir_fd=parent)
        os.unlink(temp, dir_fd=parent)
        os.utime(parent, ns=(parent_before.st_atime_ns, parent_before.st_mtime_ns))


def compact(root, *, apply=False):
    lib = _darwin()
    if root.is_symlink():
        raise ValueError("Choose the actual attempt directory")
    root = root.resolve(strict=True)
    cutoff = time.time() - DAY
    groups, skipped = _scan(lib, root, cutoff)
    if apply:
        _require_idle(root)
    files = [file for group in groups.values() for file in group]
    replaceable = changed = savings = 0
    for group in groups.values():
        # A file that already shares its allocation is the best source for a repeat run.
        anchor, *others = sorted(group, key=lambda c: c.private)
        targets = [c for c in others if c.private]
        replaceable += len(targets)
        savings += sum(c.private for c in targets)
        if not apply or not targets:
            continue
        with (
            _directory(root, anchor.relative.parent) as directory,
            _open(directory, NAME) as source,
        ):
            if _version(os.fstat(source.fileno())) != anchor.version:
                raise RuntimeError("Source file changed after inspection")
            for item in targets:
                for path in (anchor.relative, item.relative):
                    last = _activity(root / path.parts[0])
                    if last is None or last > cutoff:
                        raise RuntimeError("An attempt may have become active after inspection")
                with _directory(root, item.relative.parent) as parent:
                    _replace(lib, source.fileno(), parent, item)
                    changed += 1
    return dict(
        mode="apply" if apply else "audit",
        files=len(files),
        unique_contents=len(groups),
        logical_bytes=sum(c.version[2] for c in files),
        private_bytes_before=sum(c.private for c in files),
        duplicate_files=replaceable,
        estimated_reclaimable_bytes=savings,
        replaced=changed,
        skipped=dict(skipped),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Replace eligible duplicate files with independent APFS clones",
    )
    args = parser.parse_args()
    print(json.dumps(compact(args.attempts, apply=args.apply), indent=2))


if __name__ == "__main__":
    main()
