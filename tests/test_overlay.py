"""Tests for sentrysearch.overlay."""

from sentrysearch.overlay import _get_video_dimensions


def test_dimensions_with_name_outside_the_code_page(accented_video):
    assert _get_video_dimensions(accented_video) == (64, 64)
