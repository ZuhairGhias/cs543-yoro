"""Prepare a labeled ICDAR 2015 Text in Videos split from local ZIP archives."""

import argparse
import hashlib
import json
import re
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZipInfo

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "icdar2015-video"
MEMBER_NAME = re.compile(
    r"(video_[0-9]+(?:_[0-9]+)*)(?:_gt)?[.](mp4|xml|txt)", re.IGNORECASE
)


def collect_members(archives: list[ZipFile]) -> dict[tuple[str, str], tuple[ZipFile, ZipInfo]]:
    members = {}
    for archive in archives:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            match = MEMBER_NAME.fullmatch(path.name)
            if member.is_dir() or not match or "__MACOSX" in path.parts:
                continue

            video_id, extension = (part.lower() for part in match.groups())
            key = (video_id, extension)
            if key in members:
                previous, previous_member = members[key]
                raise ValueError(
                    f"Duplicate {video_id}.{extension}: "
                    f"{previous.filename} ({previous_member.filename}) and "
                    f"{archive.filename} ({member.filename})."
                )
            if member.file_size == 0:
                raise ValueError(f"Empty dataset file: {member.filename}.")
            members[key] = (archive, member)

    videos = {video_id for video_id, extension in members if extension == "mp4"}
    annotations = {video_id for video_id, extension in members if extension == "xml"}
    if not videos:
        raise ValueError("No Video_*.mp4 files found. Use ICDAR 2015 Text in Videos ZIPs.")
    if videos != annotations:
        raise ValueError(
            f"Video and XML annotation IDs differ. Missing XML for "
            f"{', '.join(sorted(videos - annotations)) or 'none'}. "
            f"Missing MP4 for {', '.join(sorted(annotations - videos)) or 'none'}."
        )
    return members


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(archive_paths: list[Path], root: Path, split: str) -> int:
    destination = root / split
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"{destination} already exists. Use a fresh output directory.")

    with ExitStack() as stack:
        archives = [stack.enter_context(ZipFile(path)) for path in archive_paths]
        members = collect_members(archives)
        video_ids = sorted(video_id for video_id, extension in members if extension == "mp4")
        manifest = {
            "dataset": "ICDAR 2015 Text in Videos",
            "split": split,
            "archives": [
                {"name": path.name, "sha256": sha256(path)} for path in archive_paths
            ],
            "video_ids": video_ids,
        }

        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".prepare-", dir=root) as staging:
            staged_split = Path(staging) / split
            (staged_split / "videos").mkdir(parents=True)
            (staged_split / "annotations").mkdir()
            for (video_id, extension), (archive, member) in members.items():
                if extension == "txt" and (video_id, "mp4") not in members:
                    continue
                directory = "videos" if extension == "mp4" else "annotations"
                path = staged_split / directory / f"{video_id}.{extension}"
                with archive.open(member) as source, path.open("xb") as output:
                    copyfileobj(source, output)
            (staged_split / "manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            staged_split.rename(destination)

    return len(video_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "archives", type=Path, nargs="+", help="ZIPs containing the MP4 clips and matching XML"
    )
    args = parser.parse_args()

    try:
        count = prepare(args.archives, args.output_dir, args.split)
    except (BadZipFile, OSError, ValueError) as error:
        parser.exit(1, f"Dataset setup failed: {error}\n")
    print(f"Prepared {count} videos in {args.output_dir / args.split}")


if __name__ == "__main__":
    main()
