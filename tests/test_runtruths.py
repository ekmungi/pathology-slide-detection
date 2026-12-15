"""Tests of runtruths.py: the true values a data set gives for its pictures reach the line of each picture beside the
model's answers, and a data set that gives none is saved as before."""
import numpy
import pytest
import torch
from torch.utils.data import Subset

import runanswers
import runmaps
import runtruths


class Marked(torch.utils.data.Dataset):
    """Four small pictures whose true values are what `given` says for each."""

    def __init__(self, given):
        """`given` is one mapping per picture, or one for all of them."""
        self.given = given if isinstance(given, list) else [given] * 4

    def __len__(self):
        """The number of pictures."""
        return len(self.given)

    def __getitem__(self, position):
        """A picture without content and the class 0."""
        return torch.zeros(1, 4, 4), 0

    def truths(self, position):
        """The true values of one picture."""
        return self.given[position]


class Answering(torch.nn.Module):
    """A model that gives the same answers for every picture."""

    def __init__(self, entry):
        """`entry` is the mapping it gives."""
        super().__init__()
        self.entry = entry

    def forward(self, batch):
        """Two class scores per picture."""
        return torch.zeros(len(batch), 2)

    def answers(self, batch):
        """The same mapping for each picture."""
        return [self.entry] * len(batch)


def lines(answer, truth, count=1):
    """Returns the rows of `count` pictures with the model's answer and the data set's truth."""
    rows = runanswers.joined([{"item": f"d/{n}"} for n in range(count)],
                             runanswers.given(Answering(answer), torch.zeros(count, 1, 4, 4)))
    return runtruths.joined(rows, Marked(truth), range(count))


def overlap(answer, truth, classes=("tumour",)):
    """Returns the pixel counts of the first class of one areas map."""
    (row,) = lines({"areas": {"tissue": answer}}, {"areas": {"tissue": {"map": numpy.array(truth), "classes": classes}}})
    return row["overlaps"]["tissue"][classes[0]]


DOT = {"x": 1, "y": 2, "cls": "dot"}


def test_a_data_set_without_the_method_changes_nothing():
    rows = [{"item": "d/0", "answers": {"numbers": {"age": 1}}}]
    assert runtruths.joined(rows, [1, 2], [0]) is rows
    other = Marked([])
    other.truths = [1, 2]      # a list with that name is no method
    assert runtruths.joined(rows, other, [0]) is rows


def test_a_row_without_answers_gets_no_truth():
    """There is nothing to compare, and the file of such a run stays what it was."""
    rows = [{"item": "d/0"}]
    assert runtruths.joined(rows, Marked({"numbers": {"age": 40}}), [0]) == rows


def test_each_picture_gets_its_own_truth_also_through_subsets():
    images = Subset(Subset(Marked([{"numbers": {"age": torch.tensor(float(n))}} for n in range(4)]), [3, 2, 1]), [2, 0])
    rows = [{"item": name, "answers": {"numbers": {"age": 9}}} for name in "ab"]
    found = runtruths.joined(rows, images, [0, 1])
    assert [row["truths"] for row in found] == [{"numbers": {"age": 1.0}}, {"numbers": {"age": 3.0}}]
    assert "truths" not in rows[0] and "overlaps" not in found[0]


def test_objects_are_kept_with_their_distance():
    truth = {"objects": [{**DOT, "x": numpy.float32(1.5), "box": (0, 0, 3, 4)}], "distance": 2}
    (row,) = lines({"objects": []}, truth)
    assert row["truths"] == {"objects": [{"x": 1.5, "y": 2, "cls": "dot", "box": [0, 0, 3, 4]}], "distance": 2}
    assert lines({"objects": []}, {"objects": []})[0]["truths"] == {"objects": []}     # looked, and marked nothing
    assert "truths" not in lines({"objects": []}, None)[0]                             # nobody looked


@pytest.mark.parametrize("truth, word", [
    ([1], "mapping"), ({"dots": []}, "dots"), ({"objects": {"x": 1}}, "list"), ({"objects": [{"x": 1, "cls": "dot"}]}, "x"),
    ({"objects": [{**DOT, "x": True}]}, "x"), ({"objects": [{**DOT, "cls": 3}]}, "cls"), ({"objects": [{**DOT, "cls": " "}]}, "cls"),
    ({"objects": [{**DOT, "y": float("nan")}]}, "y"), ({"objects": [{**DOT, "box": [3, 0, 1, 4]}]}, "box"),
    ({"objects": [{**DOT, "box": [3, 0, 1]}]}, "box"), ({"objects": [], "distance": 0}, "distance"),
    ({"objects": [], "distance": "2"}, "distance"), ({"distance": 2}, "distance"), ({"numbers": 4}, "numbers"),
    ({"numbers": {"age": float("nan")}}, "age"), ({"numbers": {"age": "old"}}, "age"), ({"numbers": {" ": 4}}, "name"),
    ({"areas": {"tissue": numpy.ones((2, 2))}}, "classes"), ({"areas": [1]}, "areas"),
    ({"areas": {"tissue": {"map": numpy.ones((2, 2)), "classes": ["a"]}}}, "whole"),
    ({"areas": {"tissue": {"map": numpy.full((2, 2), 2), "classes": ["a"]}}}, "classes"),
    ({"areas": {"tissue": {"map": numpy.ones((2, 2), int), "classes": ["a", "a"]}}}, "classes"),
    ({"areas": {"tissue": {"map": numpy.ones(4, int), "classes": ["a"]}}}, "tissue"),
    ({"areas": {"tissue": {"map": -numpy.ones((2, 2), int), "classes": ["a"]}}}, "-1"),
    ({"areas": {"tissue": {"map": [[1, 0], [1]], "classes": ["a"]}}}, "tissue"),
    ({"areas": {"tissue": {"map": numpy.ones((2, 2), int), "classes": "stroma"}}}, "classes"),      # one text is no list
    ({"areas": {"tissue": {"map": numpy.ones((2, 2), int), "classes": 3}}}, "classes"),
    ({"objects": [{**DOT, "box": [0, 4, 1, 3]}]}, "box"), ({"numbers": {"age": 10 ** 400}}, "age"),
])
def test_a_truth_of_another_form_stops_the_run_and_names_the_picture(truth, word):
    with pytest.raises(SystemExit, match=f"d/0.*{word}"):
        lines({"numbers": {"age": 1}}, truth)


def test_a_number_that_nobody_measured_is_left_out():
    (row,) = lines({"numbers": {"age": 1, "weight": 2}}, {"numbers": {"age": None, "weight": 3}})
    assert row["truths"] == {"numbers": {"weight": 3}}
    assert "truths" not in lines({"numbers": {"age": 1}}, {"numbers": {"age": None}})[0]


def test_areas_are_counted_in_the_truths_pixels_for_every_class():
    answer, truth = numpy.array([[1, 1], [2, 0]]), numpy.array([[1, 2], [2, 0]])
    given = {"areas": {"tissue": {"map": truth, "classes": ["tumour", "stroma", "necrosis"]}}}
    (row,) = lines({"areas": {"tissue": answer, "other": answer}}, given)
    assert row["overlaps"] == {"tissue": {"tumour": {"both": 1, "answer": 2, "truth": 1},
                                          "stroma": {"both": 1, "answer": 1, "truth": 2},
                                          "necrosis": {"both": 0, "answer": 0, "truth": 0}}}
    assert "truths" not in row and set(row["answers"]["areas"]["tissue"]) == {"png"}


def test_an_output_without_a_map_of_the_model_has_no_counts():
    truth = {"areas": {"tissue": {"map": numpy.ones((2, 2), int), "classes": ["tumour"]}}, "numbers": {"age": 4}}
    (row,) = lines({"numbers": {"age": 5}}, truth)
    assert "overlaps" not in row and row["truths"] == {"numbers": {"age": 4}}


def test_a_coarse_map_is_laid_on_the_picture_as_the_model_says():
    truth = numpy.zeros((5, 5), int)
    truth[:2, :2] = 1
    cells = numpy.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]])
    assert overlap({"map": cells, "scale": 2}, truth) == {"both": 4, "answer": 5, "truth": 4}        # the last cell is cut
    # The same three cells stretched over the picture: their middles fall on the pixels 0 and 1, 2, 3 and 4
    assert overlap({"map": cells, "scale": "picture"}, truth) == {"both": 4, "answer": 8, "truth": 4}
    with pytest.raises(SystemExit, match="d/0.*scale"):
        overlap(cells, truth)                                                                       # it could be either
    with pytest.raises(SystemExit, match="d/0.*scale"):
        overlap({"map": cells, "scale": 3}, truth)
    assert overlap(numpy.array([[1, 0]]), numpy.ones((2, 4), int)) == {"both": 4, "answer": 4, "truth": 8}   # one factor


def test_a_class_number_of_the_model_without_a_name_stops_the_run():
    with pytest.raises(SystemExit, match="d/0.*number 2"):
        overlap(numpy.array([[2]]), [[1]])


def test_a_packed_map_is_read_back_as_it_was():
    array = numpy.random.default_rng(0).integers(0, 256, (7, 300)).astype(numpy.uint8)
    assert (runmaps.pixels(runmaps.png(array)) == array).all()


def test_a_wrong_truth_is_found_before_the_training():
    images = Marked({"objects": [{"x": 1}]})
    with pytest.raises(SystemExit, match="truths"):
        runanswers.rehearse(Answering({"objects": []}), images, "cpu")
    runanswers.rehearse(Answering({"objects": []}), Marked({"objects": [DOT]}), "cpu")


@pytest.mark.parametrize("answer, word", [
    ({"numbers": {"age": [4.0]}}, "age.*one number"), ({"numbers": {"age": "4"}}, "age"), ({"numbers": {"age": True}}, "age"),
    ({"numbers": {"age": {"low": 1, "high": 2}}}, "age"), ({"numbers": [4]}, "numbers"), ({"numbers": {"age": float("nan")}}, "age"),
    ({"objects": [{**DOT, "score": 3.2}]}, "0 to 1"), ({"objects": [{**DOT, "score": True}]}, "0 to 1"),
    ({"objects": [{**DOT, "box": [3, 0, 1, 4]}]}, "box"), ({"objects": [{**DOT, "cls": ""}]}, "cls"), ({"objects": [{**DOT, "x": True}]}, "x"),
])
def test_an_answer_that_no_dashboard_can_score_stops_a_run_with_truths(answer, word):
    """The line would be counted as damaged, after the whole training. A run without truths is saved as before."""
    rows = [{"item": "d/0", "answers": answer}]
    with pytest.raises(SystemExit, match=f"the model's answers.*d/0.*{word}"):
        runtruths.joined(rows, Marked({"objects": []}), [0])
    assert runtruths.joined(rows, [1], [0]) is rows


def test_answers_in_every_allowed_form_pass():
    given = {"numbers": {"age": {"value": 4.5, "low": 4}, "weight": None, "size": 3}, "objects": [{**DOT, "score": 1 + 1e-7, "box": [0, 0, 0, 2]}]}
    rows = [{"item": "d/0", "answers": given}, {"item": "d/1"}]
    found = runtruths.joined(rows, Marked({"objects": []}), [0, 1])
    assert found == [{**rows[0], "truths": {"objects": []}}, rows[1]]       # a picture without answers stays as it is


def test_only_what_a_truth_needs_is_saved():
    (row,) = lines({"objects": []}, {"objects": [{**DOT, "file": object(), "note": float("nan")}]})
    assert row["truths"]["objects"] == [DOT]


def test_other_forms_of_a_true_map_are_counted_too():
    assert overlap(numpy.ones((2, 2), int), [[True, False], [True, True]]) == {"both": 3, "answer": 4, "truth": 3}
    names = numpy.array([f"c{n}" for n in range(300)])
    truth = {"areas": {1: {"map": numpy.array([[1, 300]]), "classes": names}}}        # a number as an output's name
    (row,) = lines({"areas": {1: numpy.array([[44, 1]])}}, truth)
    assert row["overlaps"]["1"]["c299"] == {"both": 0, "answer": 0, "truth": 1} and row["overlaps"]["1"]["c43"]["truth"] == 0


def test_a_scale_with_decimals_lies_where_its_cells_end():
    """29 cells over 50 pixels: 50 / 29 is not exact in a computer, so neither the cells nor their edges may shift."""
    cells, truth = numpy.zeros((29, 29), int), numpy.ones((50, 50), int)
    cells[:, 28] = 1                                                    # from pixel 48.3 on, so the pixel 49 alone
    assert overlap({"map": cells, "scale": 50 / 29}, truth)["answer"] == 50
    edges = numpy.zeros((1, 14), int)
    edges[0, 7] = 1                                                     # from pixel 9 on, where 9 / (18 / 14) is a hair below 7
    assert overlap({"map": edges, "scale": 18 / 14}, [[0] * 9 + [1, 1] + [0] * 7]) == {"both": 2, "answer": 2, "truth": 2}


def test_a_joined_data_set_is_searched_for_the_picture():
    both = torch.utils.data.ConcatDataset([Marked({"numbers": {"age": 1}}), Marked([{"numbers": {"age": n}} for n in (7, 8)])])
    rows = [{"item": name, "answers": {"numbers": {"age": 9}}} for name in "abc"]
    found = runtruths.joined(rows, Subset(both, [5, 0, 4]), [0, 1, 2])
    assert [row["truths"]["numbers"]["age"] for row in found] == [8, 1, 7]


def test_a_wrapper_that_hides_the_truths_is_named_before_the_training():
    class Wrapper(torch.utils.data.Dataset):
        """A data set around another one that forgets to pass the method on."""

        def __init__(self, base):
            """`base` is the data set below."""
            self.base = base

        def __len__(self):
            """The number of pictures."""
            return len(self.base)

        def __getitem__(self, position):
            """The picture below."""
            return self.base[position]

    images = Subset(Wrapper(Marked({"numbers": {"age": 1}})), [0, 1])
    with pytest.raises(SystemExit, match="Wrapper.*pass"):
        runanswers.rehearse(Answering({"numbers": {"age": 2}}), images, "cpu")
    runanswers.rehearse(torch.nn.Flatten(), images, "cpu")                             # no answers, so nothing is missed
    runanswers.rehearse(Answering({"numbers": {"age": 2}}), Wrapper([(torch.zeros(1), 0)]), "cpu")


@pytest.mark.parametrize("answer, truth", [
    ({"numbers": {"Age": 1}}, {"numbers": {"age": 1}}),
    ({"areas": {"T": numpy.ones((2, 2), int)}}, {"areas": {"t": {"map": numpy.ones((2, 2), int), "classes": ["a"]}}}),
])
def test_names_that_never_meet_are_named_before_the_training(answer, truth):
    with pytest.raises(SystemExit, match="no name.*both"):
        runanswers.rehearse(Answering(answer), Marked(truth), "cpu")
    runanswers.rehearse(Answering({**answer, "numbers": {"age": 1}}), Marked({"numbers": {"age": None}}), "cpu")
