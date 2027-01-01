"""Safe replacement of a generated site, including an existing local preview."""

import hashlib
import shutil
from pathlib import Path

import pytest

from kolmolib.board import UnsafeText
from scripts.build_site import build_score_pyz, main


def test_scorer_download_is_reproducible_and_excludes_local_modules(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1]
    checkout = tmp_path / "checkout"
    shutil.copytree(source / "kolmolib", checkout / "kolmolib", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(source / "LICENSE", checkout / "LICENSE")
    (checkout / "kolmolib" / "draft.py").write_text("draft = 1\n", encoding="utf-8")
    pyz = build_score_pyz(source, tmp_path)
    original = pyz.read_bytes()
    assert build_score_pyz(checkout, tmp_path).read_bytes() == original
    digest = hashlib.sha256(original).hexdigest()
    assert (tmp_path / "score.pyz.sha256").read_bytes() == f"{digest}  score.pyz\n".encode("ascii")

    # A link to a local draft in place of a known module must fail the build.
    module = checkout / "kolmolib" / "cli.py"
    module.unlink()
    module.symlink_to("draft.py")
    with pytest.raises(UnsafeText):
        build_score_pyz(checkout, tmp_path)
    assert pyz.read_bytes() == original


def test_site_build_refuses_unrelated_files_and_links(tmp_path: Path) -> None:
    unrelated = tmp_path / "notes"
    unrelated.mkdir()
    note = unrelated / "draft.txt"
    note.write_text("keep me", encoding="utf-8")
    link = tmp_path / "linked"
    link.symlink_to(unrelated, target_is_directory=True)
    for output in (unrelated, link / "preview"):
        assert main(["--site-dir", str(output)]) != 0
        assert note.is_file() and not (unrelated / "preview").exists()

    site = tmp_path / "site"
    assert main(["--site-dir", str(site)]) == 0
    link.unlink()
    link.symlink_to(site, target_is_directory=True)
    assert main(["--site-dir", str(link)]) != 0
    stylesheet = site / "style.css"
    stylesheet.unlink()
    stylesheet.symlink_to(note)
    assert main(["--site-dir", str(site)]) != 0
    assert stylesheet.is_symlink() and note.is_file()
    stylesheet.unlink()
    notebook = site / "notebook"
    notebook.mkdir()
    draft = notebook / "draft.html"
    draft.write_text("unpublished", encoding="utf-8")
    assert main(["--site-dir", str(site)]) != 0
    assert draft.is_file()


def test_failed_rebuild_keeps_the_last_good_site(tmp_path: Path) -> None:
    site = tmp_path / "preview"
    site.mkdir()
    args = ["--site-dir", str(site)]
    assert main([*args, "--cname", "example.org"]) == 0
    # A non-ASCII domain fails while writing the new CNAME, after the other files.
    assert main([*args, "--cname", "café.example"]) != 0
    assert (site / "CNAME").read_text(encoding="ascii") == "example.org\n"
    assert (site / "index.html").is_file() and (site / "score.pyz").is_file()
    # A project site must not retain a previous deployment's custom domain.
    assert main([*args, "--base-url", "https://example.github.io/kenosis/"]) == 0
    assert not (site / "CNAME").exists()
    assert main([*args, "--base-url", "https://example.org/", "--no-cname"]) == 0
    assert not (site / "CNAME").exists()
