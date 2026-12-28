import math

import pytest

from detect_changes import Detection, align_to_after, compare_detections

SIZE = (800, 600)  # The diagonal is 1000 pixels.


def obj(label="car", x=100, y=100, colors=None):
    return Detection(label=label, score=0.95, box=[x, y, x + 40, y + 40], colors=colors)


def statuses(result):
    return [change["status"] for change in result["changes"]]


def test_identical_scenes_have_no_changes():
    objects = [obj(), obj("person", 300, 300)]
    result = compare_detections(objects, objects, SIZE)
    assert result["changes"] == []
    assert result["summary"]["unchanged"] == 2


def test_object_moving_past_threshold_is_reported():
    result = compare_detections([obj()], [obj(x=400)], SIZE)
    change = result["changes"][0]
    assert change["status"] == "moved"
    assert change["distance_pixels"] == 300
    assert change["before"]["box"][0] == 100
    assert change["after"]["box"][0] == 400


def test_small_movement_counts_as_unchanged():
    # 40 pixels is 4% of the diagonal, below the 5% threshold.
    result = compare_detections([obj()], [obj(x=140)], SIZE)
    assert result["changes"] == []
    assert result["summary"]["unchanged"] == 1


def test_objects_with_different_labels_are_not_matched():
    result = compare_detections([obj("car")], [obj("dog")], SIZE)
    assert statuses(result) == ["appeared", "disappeared"]


def test_appeared_and_disappeared_objects():
    result = compare_detections([obj(x=100)], [obj(x=100), obj(x=600)], SIZE)
    assert statuses(result) == ["appeared"]
    result = compare_detections([obj(x=100), obj(x=600)], [obj(x=100)], SIZE)
    assert statuses(result) == ["disappeared"]


def test_stationary_object_is_matched_before_moved_object():
    before = [obj(x=100), obj(x=300)]
    after = [obj(x=300), obj(x=700)]
    result = compare_detections(before, after, SIZE)
    assert result["unchanged"][0]["before"]["box"][0] == 300
    assert result["changes"][0]["before"]["box"][0] == 100
    assert result["changes"][0]["after"]["box"][0] == 700


def test_each_object_is_matched_only_once():
    before = [obj(x=100), obj(x=120)]
    after = [obj(x=110)]
    result = compare_detections(before, after, SIZE)
    matched = result["unchanged"] + [c for c in result["changes"] if c["status"] == "moved"]
    assert len(matched) == 1
    assert statuses(result).count("disappeared") == 1


def test_color_helps_distinguish_objects_with_the_same_label():
    red, blue = [1.0, 0.0], [0.0, 1.0]
    before = [obj("person", x=100, colors=red)]
    after = [obj("person", x=250, colors=blue), obj("person", x=650, colors=red)]
    result = compare_detections(before, after, SIZE)
    moved = [c for c in result["changes"] if c["status"] == "moved"]
    assert moved[0]["after"]["box"][0] == 650
    assert "colors" not in moved[0]["before"]


def test_smaller_photo_is_scaled_to_match_larger_photo():
    aligned = align_to_after([obj(x=100, y=100)], (800, 600), (1600, 1200))
    assert aligned[0].box == [200, 200, 280, 280]


def test_photos_with_different_shapes_are_rejected():
    with pytest.raises(ValueError, match="aspect ratio"):
        align_to_after([], (800, 600), (600, 800))


@pytest.mark.parametrize("threshold", [-0.1, math.nan, math.inf])
def test_invalid_thresholds_are_rejected(threshold):
    with pytest.raises(ValueError):
        compare_detections([], [], SIZE, movement_threshold=threshold)
