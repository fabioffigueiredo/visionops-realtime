from pathlib import Path


def test_readme_leads_with_tracked_public_video_evidence() -> None:
    """A primeira prova visual do portfólio deve ser real e rastreável."""
    root = Path(__file__).parent.parent
    readme = (root / "README.md").read_text(encoding="utf-8")

    assert "docs/images/tracking-evidence.png" in readme
    assert "painel-visionops-placeholder.png" not in readme
    assert "Pexels License" in readme
    assert (root / "docs/images/tracking-evidence.png").is_file()
