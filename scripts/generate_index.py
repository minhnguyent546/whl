"""Generate a static PEP 503 simple index for the wheels in a Hugging Face repository.

Each link pins the wheel to a repository commit and carries its sha256 (PEP 503), its
Requires-Python, and the hash of the sibling `<wheel>.metadata` file (PEP 658/714).
No wheel is downloaded: hashes come from the Hub's LFS pointers.

Usage:
    uv run --locked python scripts/generate_index.py --repo_id <hf-repo-id> --output_dir site/simple
"""

import argparse
import hashlib
import html
import os
import shutil
import sys
from dataclasses import dataclass

from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.hf_api import RepoFile
from huggingface_hub.utils import disable_progress_bars
from packaging.metadata import parse_email
from packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version


@dataclass
class Distribution:
    filename: str
    sha256: str
    url: str
    requires_python: str | None
    metadata_sha256: str | None


def add_opts(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="Hugging Face repository that stores the wheels, e.g. username/wheels",
    )
    parser.add_argument(
        "--repo_type",
        type=str,
        choices=["dataset", "model"],
        help="Hugging Face repository type",
        default="dataset",
    )
    parser.add_argument(
        "--revision",
        type=str,
        help="Branch or commit to index",
        default="main",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="Directory to write the simple index into (replaced on every run)",
        default="site/simple",
    )
    parser.add_argument(
        "--allow_missing_metadata",
        action="store_true",
        help="Index wheels without a sibling .metadata file instead of failing",
    )


def collect_distributions(args: argparse.Namespace) -> dict[str, list[Distribution]]:
    hf_api = HfApi(library_name="whl-index-generator")
    files_by_path = {
        entry.path: entry
        for entry in hf_api.list_repo_tree(
            args.repo_id,
            recursive=True,
            expand=True,
            revision=args.revision,
            repo_type=args.repo_type,
        )
        if isinstance(entry, RepoFile)
    }
    distributions_by_project: dict[str, list[Distribution]] = {}
    seen_filenames: dict[str, str] = {}
    errors: list[str] = []

    for path in sorted(files_by_path):
        if not path.endswith(".whl"):
            continue

        wheel_file = files_by_path[path]
        filename = os.path.basename(path)
        try:
            project_name, wheel_version, _, _ = parse_wheel_filename(filename)
        except InvalidWheelFilename as error:
            errors.append(f"{path}: {error}")
            continue

        if filename in seen_filenames:
            errors.append(
                f"{path}: filename already used by {seen_filenames[filename]}; "
                "give each build a unique local version (e.g. 1.0.0+cu128)"
            )
            continue

        seen_filenames[filename] = path
        if wheel_file.lfs is None:
            errors.append(f"{path}: not stored with LFS/Xet, so the Hub reports no sha256")
            continue

        if wheel_file.last_commit is None:
            raise ValueError(f"{path}: the Hub returned no last commit despite expand=True")

        commit_id = wheel_file.last_commit.oid
        requires_python: str | None = None
        metadata_sha256: str | None = None

        metadata_file = files_by_path.get(path + ".metadata")
        if metadata_file is None:
            if not args.allow_missing_metadata:
                errors.append(f"{path}: missing {filename}.metadata")
                continue
        else:
            if metadata_file.last_commit is None:
                raise ValueError(
                    f"{metadata_file.path}: the Hub returned no last commit despite expand=True"
                )

            if wheel_file.last_commit.date > metadata_file.last_commit.date:
                errors.append(f"{path}: wheel changed after its .metadata; regenerate it")
                continue

            # The wheel URL must be pinned to a commit where `<wheel>.metadata` also exists.
            commit_id = metadata_file.last_commit.oid
            metadata_local_path = hf_api.hf_hub_download(
                args.repo_id,
                metadata_file.path,
                repo_type=args.repo_type,
                revision=commit_id,
            )
            with open(metadata_local_path, "rb") as metadata_handle:
                metadata_bytes = metadata_handle.read()

            raw_metadata, _ = parse_email(metadata_bytes)
            metadata_name = raw_metadata.get("name", "")
            metadata_version = raw_metadata.get("version", "")
            try:
                version_matches = Version(metadata_version) == wheel_version
            except InvalidVersion:
                version_matches = False

            if canonicalize_name(metadata_name) != project_name or not version_matches:
                errors.append(
                    f"{path}: .metadata says {metadata_name} {metadata_version}, "
                    "which does not match the filename"
                )
                continue

            metadata_sha256 = hashlib.sha256(metadata_bytes).hexdigest()
            requires_python = raw_metadata.get("requires_python")

        distributions_by_project.setdefault(project_name, []).append(
            Distribution(
                filename=filename,
                sha256=wheel_file.lfs.sha256,
                url=hf_hub_url(args.repo_id, path, repo_type=args.repo_type, revision=commit_id),
                requires_python=requires_python,
                metadata_sha256=metadata_sha256,
            )
        )

    if len(errors) > 0:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)

        sys.exit(1)

    return distributions_by_project


def render_page(title: str, anchors: list[str]) -> str:
    body = "\n".join(f"    {anchor}<br>" for anchor in anchors)
    return (
        "<!DOCTYPE html>\n<html>\n  <head>\n"
        '    <meta name="pypi:repository-version" content="1.1">\n'
        f"    <title>{html.escape(title)}</title>\n  </head>\n  <body>\n"
        f"{body}\n  </body>\n</html>\n"
    )


def write_index(output_dir: str, distributions_by_project: dict[str, list[Distribution]]) -> None:
    if os.path.isdir(output_dir):
        for root, _, filenames in os.walk(output_dir):
            unexpected = [filename for filename in filenames if filename != "index.html"]
            if len(unexpected) > 0:
                sys.exit(
                    f"error: {root} contains non-index files {unexpected}; refusing to replace it"
                )

        shutil.rmtree(output_dir)

    project_names = sorted(distributions_by_project)
    os.makedirs(output_dir)
    with open(os.path.join(output_dir, "index.html"), "w") as index_file:
        index_file.write(
            render_page(
                "Simple index", [f'<a href="{name}/">{name}</a>' for name in project_names]
            )
        )

    for project_name in project_names:
        project_dir = os.path.join(output_dir, project_name)
        os.makedirs(project_dir)
        distributions = sorted(
            distributions_by_project[project_name], key=lambda distribution: distribution.filename
        )
        anchors: list[str] = []
        for distribution in distributions:
            attributes = [f'href="{html.escape(distribution.url)}#sha256={distribution.sha256}"']
            if distribution.requires_python is not None:
                attributes.append(
                    f'data-requires-python="{html.escape(distribution.requires_python)}"'
                )

            if distribution.metadata_sha256 is not None:
                # data-dist-info-metadata is the pre-PEP 714 name, still read by older pip releases.
                for attribute_name in ("data-core-metadata", "data-dist-info-metadata"):
                    attributes.append(f'{attribute_name}="sha256={distribution.metadata_sha256}"')

            anchors.append(f"<a {' '.join(attributes)}>{html.escape(distribution.filename)}</a>")

        with open(os.path.join(project_dir, "index.html"), "w") as index_file:
            index_file.write(render_page(f"Links for {project_name}", anchors))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a static PEP 503 simple index for wheels in a Hugging Face repo.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_opts(parser)
    args = parser.parse_args()

    disable_progress_bars()
    distributions_by_project = collect_distributions(args)
    write_index(args.output_dir, distributions_by_project)
    total = sum(len(distributions) for distributions in distributions_by_project.values())
    print(
        f"Wrote {total} wheels for {len(distributions_by_project)} projects to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
