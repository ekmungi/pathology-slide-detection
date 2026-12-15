"""Tests of runmaps.py and of how runanswers.py reads a model's maps: every map of a run reaches one zip file beside its
predictions, and the picture's line names it."""
import hashlib
import io
import zipfile

import numpy
import pytest
import torch

import runanswers
import rundata
import runmaps

Image = pytest.importorskip("PIL.Image")


def model(entry):
    """A model without classes whose answers() gives `entry` for every picture."""
    made = torch.nn.Identity()
    made.answers = lambda batch: [entry for _ in batch]
    return made


def given(entry):
    """What runanswers reads of one picture's answers."""
    (found,) = runanswers.given(model(entry), torch.zeros(1, 2))
    return found


def pixels(packed):
    """The values of a map as runanswers packed it."""
    picture = Image.open(io.BytesIO(packed["png"]))
    assert picture.mode == "L"
    return numpy.array(picture).tolist()


def test_a_heat_map_is_read_as_strengths_from_0_to_255():
    for held, expected in ((torch.tensor([[0.0, 0.5], [1.0, 1.0005]]), [[0, 128], [255, 255]]),
                           (numpy.array([[0, 255]]), [[0, 255]]), (torch.tensor([[False, True]]), [[0, 255]]),
                           (torch.tensor([[0.0, 1.0]], dtype=torch.bfloat16, requires_grad=True), [[0, 255]])):
        assert pixels(given({"heat": {"a": held}})["heat"]["a"]) == expected


@pytest.mark.parametrize("held", [torch.tensor([[0.0, 1.5], [10, 20]]), torch.tensor([[0.0, 30, 255]]), torch.tensor([[-0.1, 1.0]]),
                                  torch.tensor([[float("nan"), 1.0]]), numpy.array([[0, 300]]), numpy.array([[-1, 3]])])
def test_a_heat_map_on_another_scale_stops_the_run_instead_of_filling_up(held):
    with pytest.raises(SystemExit, match="dose.*Scale a map of other values"):
        given({"heat": {"dose": held}})


def test_areas_are_whole_class_numbers():
    assert pixels(given({"areas": {"tissue": torch.tensor([[0, 2]])}})["areas"]["tissue"]) == [[0, 2]]
    for wrong in (torch.tensor([[0.5, 1.0]]), torch.tensor([[0, 256]]), torch.tensor([[-1]])):
        with pytest.raises(SystemExit, match="tissue"):
            given({"areas": {"tissue": wrong}})


def test_a_map_may_say_how_it_lies_on_the_picture():
    for scale in (64, 2.5, "picture"):
        found = given({"areas": {"tissue": {"map": torch.tensor([[1]]), "scale": scale}}})["areas"]["tissue"]
        assert found["scale"] == scale and pixels(found) == [[1]]
    for wrong in (0, -1, True, "64", float("inf")):
        with pytest.raises(SystemExit, match="scale"):
            given({"areas": {"tissue": {"map": torch.tensor([[1]]), "scale": wrong}}})


@pytest.mark.parametrize("wrong", [{"heat": [[1]]}, {"heat": {"a": torch.zeros(2)}}, {"heat": {"a": torch.zeros(1, 2, 2)}},
                                   {"heat": {"a": "red"}}, {"areas": {"a": torch.zeros(0, 4).int()}}])
def test_what_is_no_map_stops_the_run(wrong):
    with pytest.raises(SystemExit, match="map"):
        given(wrong)


def rows_with(heat):
    """Two pictures' rows, the second with a heat map and areas."""
    maps = given({"heat": {"attention": heat}, "areas": {"tissue": {"map": numpy.array([[1, 2, 0]]), "scale": 4}}})
    return [{"item": "b", "predictions": [], "answers": maps}, {"item": "a", "predictions": [], "answers": {"numbers": {"age": 3}}}]


def test_the_maps_of_a_run_go_into_one_file_and_the_lines_name_them(tmp_path):
    rows = rows_with(numpy.array([[0, 9], [200, 255]]))
    path = tmp_path / "predictions" / "validation.model.jsonl.gz"
    runmaps.write_predictions(path, rows)
    first, second = rundata.read_predictions(path)
    assert first == rows[1]
    heat, tissue = second["answers"]["heat"]["attention"], second["answers"]["areas"]["tissue"]
    assert (heat["file"], tissue["file"], tissue["scale"], "scale" in heat) == ("000001.heat.1.png", "000001.areas.1.png", 4, False)
    with zipfile.ZipFile(tmp_path / "predictions" / "validation.model.maps.zip") as held:
        assert sorted(held.namelist()) == ["000001.areas.1.png", "000001.heat.1.png"]
        for named in (heat, tissue):
            assert hashlib.sha256(held.read(named["file"])).hexdigest() == named["sha256"]
    assert set(rows[0]["answers"]["heat"]["attention"]) == {"png"}                  # the given rows are not changed


def test_another_map_gives_another_predictions_file_and_the_same_map_the_same(tmp_path):
    def written(name, heat):
        """The bytes of both files of one run."""
        path = tmp_path / name / "validation.model.jsonl.gz"
        runmaps.write_predictions(path, rows_with(numpy.array(heat)))
        return path.read_bytes(), runmaps.path_for(path).read_bytes()

    assert written("one", [[1, 2]]) == written("again", [[1, 2]])
    assert written("one", [[1, 2]])[0] != written("other", [[1, 3]])[0]


def test_a_run_without_maps_writes_no_file_of_them(tmp_path):
    path = tmp_path / "validation.model.jsonl.gz"
    runmaps.write_predictions(path, [{"item": "a", "predictions": []}])
    assert [found.name for found in tmp_path.iterdir()] == [path.name]


def test_the_maps_of_an_earlier_run_do_not_stay(tmp_path):
    path = tmp_path / "validation.model.jsonl.gz"
    runmaps.write_predictions(path, rows_with(numpy.array([[1, 2]])))
    runmaps.write_predictions(path, [{"item": "a", "predictions": []}])
    assert [found.name for found in tmp_path.iterdir()] == [path.name]
