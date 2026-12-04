import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import generate_index
import pytest
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile

REPO_ID = "someone/wheels"
WHEEL_COMMIT = "a" * 40
METADATA_COMMIT = "b" * 40
EARLIER = "2026-12-01T10:00:00.000Z"
LATER = "2026-12-02T10:00:00.000Z"
WHEEL_SHA256 = "ab" * 32
WHEEL_PATH = "my-pkg/py3/my_pkg-1.0.post0+cu128-py3-none-any.whl"
METADATA_PATH = WHEEL_PATH + ".metadata"
METADATA = (
    "Metadata-Version: 2.1\nName: My.Pkg\nVersion: 1.0-post0+cu128\nRequires-Python: >=3.10\n"
)


def hub_file(path: str, commit_id: str, date: str, in_lfs: bool = True) -> RepoFile:
    lfs = {"lfs": {"oid": WHEEL_SHA256, "size": 1, "pointerSize": 1}} if in_lfs else {}
    return RepoFile(
        path=path,
        size=1,
        oid="blob",
        lastCommit={"id": commit_id, "title": "upload", "date": date},
        **lfs,
    )


@dataclass(frozen=True)
class GeneratorRun:
    exit_code: int | str | None
    stderr: str
    output_dir: str

    def read_page(self, *relative_parts: str) -> str:
        with open(os.path.join(self.output_dir, *relative_parts, "index.html")) as page:
            return page.read()


IndexRunner = Callable[..., GeneratorRun]


@pytest.fixture
def run_generator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: os.PathLike[str], capsys: pytest.CaptureFixture[str]
) -> IndexRunner:
    def run(
        files: list[RepoFile], metadata_by_path: dict[str, str], *extra_args: str
    ) -> GeneratorRun:
        def list_repo_tree(self: HfApi, repo_id: str, **kwargs: Any) -> list[RepoFile]:
            return files

        def hf_hub_download(self: HfApi, repo_id: str, filename: str, **kwargs: Any) -> str:
            local_path = os.path.join(tmp_path, "downloads", filename)
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            with open(local_path, "w") as metadata_file:
                metadata_file.write(metadata_by_path[filename])

            return local_path

        monkeypatch.setattr(HfApi, "list_repo_tree", list_repo_tree)
        monkeypatch.setattr(HfApi, "hf_hub_download", hf_hub_download)
        output_dir = os.path.join(tmp_path, "simple")
        argv = ["generate_index.py", "--repo_id", REPO_ID, "--output_dir", output_dir]
        monkeypatch.setattr("sys.argv", argv + list(extra_args))
        exit_code: int | str | None = None
        try:
            generate_index.main()
        except SystemExit as error:
            exit_code = error.code

        return GeneratorRun(exit_code, capsys.readouterr().err, output_dir)

    return run


def test_links_wheel_at_metadata_commit_with_hashes(run_generator: IndexRunner) -> None:
    result = run_generator(
        [
            hub_file(WHEEL_PATH, WHEEL_COMMIT, EARLIER),
            hub_file(METADATA_PATH, METADATA_COMMIT, LATER),
        ],
        {METADATA_PATH: METADATA},
    )

    metadata_sha256 = hashlib.sha256(METADATA.encode()).hexdigest()
    expected_anchor = (
        f'<a href="https://huggingface.co/datasets/{REPO_ID}/resolve/{METADATA_COMMIT}'
        f'/my-pkg/py3/my_pkg-1.0.post0%2Bcu128-py3-none-any.whl#sha256={WHEEL_SHA256}" '
        'data-requires-python="&gt;=3.10" '
        f'data-core-metadata="sha256={metadata_sha256}" '
        f'data-dist-info-metadata="sha256={metadata_sha256}">'
        "my_pkg-1.0.post0+cu128-py3-none-any.whl</a>"
    )
    assert result.exit_code is None
    assert '<a href="my-pkg/">my-pkg</a>' in result.read_page()
    assert expected_anchor in result.read_page("my-pkg")


def test_allow_missing_metadata_links_wheel_at_its_own_commit(run_generator: IndexRunner) -> None:
    result = run_generator(
        [hub_file(WHEEL_PATH, WHEEL_COMMIT, EARLIER)], {}, "--allow_missing_metadata"
    )

    expected_anchor = (
        f'<a href="https://huggingface.co/datasets/{REPO_ID}/resolve/{WHEEL_COMMIT}'
        f'/my-pkg/py3/my_pkg-1.0.post0%2Bcu128-py3-none-any.whl#sha256={WHEEL_SHA256}">'
        "my_pkg-1.0.post0+cu128-py3-none-any.whl</a>"
    )
    assert result.exit_code is None
    assert expected_anchor in result.read_page("my-pkg")


def with_metadata(name: str, version: str) -> tuple[list[RepoFile], dict[str, str]]:
    return (
        [
            hub_file(WHEEL_PATH, WHEEL_COMMIT, EARLIER),
            hub_file(METADATA_PATH, METADATA_COMMIT, LATER),
        ],
        {METADATA_PATH: f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"},
    )


@pytest.mark.parametrize(
    ("files", "metadata_by_path", "expected_error"),
    [
        pytest.param(
            [hub_file("my-pkg/my_pkg-notaversion-py3-none-any.whl", WHEEL_COMMIT, EARLIER)],
            {},
            "Invalid wheel filename",
            id="invalid-filename",
        ),
        pytest.param(
            [
                hub_file("a/my_pkg-1.0-py3-none-any.whl", WHEEL_COMMIT, EARLIER),
                hub_file("b/my_pkg-1.0-py3-none-any.whl", WHEEL_COMMIT, EARLIER),
            ],
            {},
            "filename already used by a/my_pkg-1.0-py3-none-any.whl",
            id="duplicate-filename",
        ),
        pytest.param(
            [hub_file(WHEEL_PATH, WHEEL_COMMIT, EARLIER, in_lfs=False)],
            {},
            "not stored with LFS/Xet",
            id="not-in-lfs",
        ),
        pytest.param(
            [hub_file(WHEEL_PATH, WHEEL_COMMIT, EARLIER)],
            {},
            "missing my_pkg-1.0.post0+cu128-py3-none-any.whl.metadata",
            id="missing-metadata",
        ),
        pytest.param(
            [
                hub_file(WHEEL_PATH, WHEEL_COMMIT, LATER),
                hub_file(METADATA_PATH, METADATA_COMMIT, EARLIER),
            ],
            {METADATA_PATH: METADATA},
            "wheel changed after its .metadata",
            id="wheel-newer-than-metadata",
        ),
        pytest.param(
            *with_metadata("other-pkg", "1.0.post0+cu128"),
            ".metadata says other-pkg 1.0.post0+cu128",
            id="name-mismatch",
        ),
        pytest.param(
            *with_metadata("my-pkg", "1.1"), ".metadata says my-pkg 1.1", id="version-mismatch"
        ),
        pytest.param(
            *with_metadata("my-pkg", "bogus"), ".metadata says my-pkg bogus", id="invalid-version"
        ),
    ],
)
def test_rejects_invalid_repository(
    run_generator: IndexRunner,
    files: list[RepoFile],
    metadata_by_path: dict[str, str],
    expected_error: str,
) -> None:
    result = run_generator(files, metadata_by_path)

    assert result.exit_code == 1
    assert expected_error in result.stderr
    assert not os.path.exists(result.output_dir)


def test_keeps_output_dir_with_unexpected_files(tmp_path: os.PathLike[str]) -> None:
    output_dir = os.path.join(tmp_path, "simple")
    os.makedirs(output_dir)
    unexpected_file = os.path.join(output_dir, "notes.txt")
    with open(unexpected_file, "w") as notes:
        notes.write("keep me")

    with pytest.raises(SystemExit, match="non-index files"):
        generate_index.write_index(output_dir, {})

    assert os.path.exists(unexpected_file)
