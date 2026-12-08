"""Validation tests for public GitHub repository import."""

import pytest
from fastapi import HTTPException

from devgraph.api.app import normalize_github_url


def test_normalize_public_github_url() -> None:
    assert normalize_github_url("https://github.com/openai/openai-python") == (
        "https://github.com/openai/openai-python.git",
        "openai-python",
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/owner/repo",
        "https://github.com/owner/repo/tree/main",
        "https://token@github.com/owner/repo",
        "https://example.com/owner/repo",
    ],
)
def test_normalize_github_url_rejects_unsafe_or_non_repo_urls(url: str) -> None:
    with pytest.raises(HTTPException):
        normalize_github_url(url)
