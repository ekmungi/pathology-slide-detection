"""Tests of runanswers.py: what a model gives beside its classes reaches each picture's predictions line, and a model
that gives nothing more is saved as before."""
import random

import numpy
import pytest
import torch

import runanswers


class Finder(torch.nn.Module):
    """A model that finds one dot per picture, at the place the picture's first two values give."""

    def forward(self, batch):
        """Two class scores per picture."""
        return torch.zeros(len(batch), 2)

    def answers(self, batch):
        """One dot per picture, as tensors, which the module turns into plain numbers."""
        return [{"objects": [{"x": picture[0], "y": picture[1], "cls": "dot", "score": torch.tensor(0.5)}]}
                for picture in batch]


def test_a_model_without_the_method_changes_nothing():
    rows = [{"item": "a"}]
    assert runanswers.given(torch.nn.Identity(), torch.zeros(1, 2)) is None
    assert runanswers.joined(rows, None) is rows


def test_each_picture_gets_its_own_answers_as_plain_numbers():
    found = runanswers.given(Finder(), torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    assert [entry["objects"][0] for entry in found] == [{"x": 1.0, "y": 2.0, "cls": "dot", "score": 0.5},
                                                        {"x": 3.0, "y": 4.0, "cls": "dot", "score": 0.5}]
    assert runanswers.joined([{"item": "a"}, {"item": "b"}], found)[1] == {"item": "b", "answers": {"format": 1, **found[1]}}


@pytest.mark.parametrize("answer, word", [([{}], "2 pictures"), ([{"dots": []}, {}], "objects"), ([[], []], "mapping")])
def test_an_answer_of_another_shape_stops_the_run(answer, word):
    model = torch.nn.Identity()
    model.answers = lambda batch: answer
    with pytest.raises(SystemExit, match=word):
        runanswers.given(model, torch.zeros(2, 2))


@pytest.mark.parametrize("objects", ["dots", [{"x": 1, "y": 2}], [{"x": 1, "y": 2, "cls": 3}], [{"x": 1, "cls": "dot"}], [5]])
def test_an_object_without_a_place_or_a_class_name_stops_the_run(objects):
    model = torch.nn.Identity()
    model.answers = lambda batch: [{"objects": objects}]
    with pytest.raises(SystemExit, match="object"):
        runanswers.given(model, torch.zeros(1, 2))


def test_a_layer_called_answers_is_no_method():
    model = torch.nn.Identity()
    model.answers = torch.nn.Linear(2, 1)
    assert runanswers.given(model, torch.zeros(1, 2)) is None


def test_a_wrong_method_is_found_before_the_training_and_leaves_no_trace():
    images, seen = [(torch.zeros(2), 0)] * 5, []
    model = Finder()
    before = torch.random.get_rng_state()
    model.answers = lambda batch: seen.append((len(batch), model.training)) or [{"numbers": {"a": torch.rand(1)[0]}}] * len(batch)
    runanswers.rehearse(model, images, "cpu")
    assert seen == [(2, False)] and model.training and torch.equal(before, torch.random.get_rng_state())
    model.answers = lambda batch: [{"dots": []}] * len(batch)
    with pytest.raises(SystemExit, match="dots"):
        runanswers.rehearse(model, images, "cpu")
    runanswers.rehearse(torch.nn.Identity(), images, "cpu")      # a model without the method is not asked


class Looks(torch.nn.Module):
    """A model whose answers read what its prediction left behind, as attention maps are read."""

    def forward(self, batch):
        """Two class scores per picture; it keeps the batch's mean for `answers`."""
        self.seen = batch.mean()
        return torch.zeros(len(batch), 2)

    def answers(self, batch):
        """One number per picture, from the prediction."""
        return [{"numbers": {"mean": self.seen}}] * len(batch)


def test_the_rehearsal_gives_the_method_what_an_evaluation_gives_it():
    """The pictures may be NumPy arrays, which a data loader turns into tensors, and the prediction comes first."""
    before = numpy.random.get_state()[1].tolist(), random.getstate()
    runanswers.rehearse(Looks(), [(numpy.zeros((1, 2, 2), dtype=numpy.float32), 0)] * 3, "cpu")
    assert (numpy.random.get_state()[1].tolist(), random.getstate()) == before


@pytest.mark.parametrize("wrong", [{"numbers": {"age": float("nan")}}, {"landmarks": {"hand": {"wrist": [1, float("inf")]}}},
                                   {"objects": [{"x": float("nan"), "y": 1, "cls": "dot"}]}, {"numbers": {"age": object()}}])
def test_a_value_that_cannot_be_saved_stops_the_run(wrong):
    model = torch.nn.Identity()
    model.answers = lambda batch: [wrong]
    with pytest.raises(SystemExit, match="cannot be saved"):
        runanswers.given(model, torch.zeros(1, 2))
