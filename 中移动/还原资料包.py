"""Restore the two three-chapter ZIPs from this checkout, using only Python 3.11+."""
from __future__ import annotations
import argparse
from hashlib import sha256
from pathlib import Path, PurePosixPath
import stat
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
TOPIC = ROOT / "推理优化三项专题"
NAMES = ("三章文档合集", "实验复核包")


def verify(name):
    folder = TOPIC / "文档" if name == NAMES[0] else TOPIC
    manifest = (ROOT / "资料包清单" / (name + ".sha256")).read_bytes()
    files = {}
    for row in manifest.decode().splitlines():
        expected, filename = row.split("  ", 1)
        if filename in files or "\\" in filename or ".." in PurePosixPath(filename).parts:
            raise ValueError(filename)
        source = (folder / filename).resolve()
        if not source.is_relative_to(folder) or not source.is_file():
            raise FileNotFoundError(filename)
        data = source.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"文件内容不符 {source}")
        files[filename] = (source, expected)
    print(name, len(files), "个原文件校验通过", flush=True)
    return files, manifest


def pack(name, dest):
    files, manifest = verify(name)
    if dest is None:
        return
    dest.mkdir(exist_ok=True, parents=True)
    archive = dest / (name + ".zip")
    if archive.exists():
        raise FileExistsError(archive)
    names = sorted(["SHA256SUMS", *files])
    prefix = TOPIC.name + "/"
    with tempfile.TemporaryDirectory(dir=dest) as work:
        tmp = Path(work) / archive.name
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as z:
            for f in names:
                item = zipfile.ZipInfo(prefix + f, date_time=(2026, 12, 23, 0, 0, 0))
                item.create_system = 3
                item.external_attr = (stat.S_IFREG | 0o644) << 16
                item.compress_type = zipfile.ZIP_DEFLATED
                data = manifest if f == "SHA256SUMS" else files[f][0].read_bytes()
                z.writestr(item, data, compresslevel=7)
        with zipfile.ZipFile(tmp) as z:
            if z.namelist() != [prefix + n for n in names] or z.read(prefix + "SHA256SUMS") != manifest:
                raise ValueError(archive)
            for filename, (_, expected) in files.items():
                if sha256(z.read(prefix + filename)).hexdigest() != expected:
                    raise ValueError(filename)
        digest = sha256(tmp.read_bytes()).hexdigest()
        tmp.rename(archive)
    print(archive, digest, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="在四项资料目录核对文件，指定新输出路径时还原原版压缩包。")
    cli.add_argument("directory", type=Path, nargs="?", help="省略时只检查文件")
    cli.add_argument("--only", choices=NAMES)
    args = cli.parse_args()
    for title in ([args.only] if args.only else NAMES):
        pack(title, args.directory)
