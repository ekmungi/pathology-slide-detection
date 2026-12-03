"""Tests for models.py, losses.py, decode.py and sampler.py."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import conic  # noqa: E402
import decode  # noqa: E402
import losses  # noqa: E402
import models  # noqa: E402
import sampler  # noqa: E402


def test_model_maps_images_to_one_map_per_class_at_full_size():
    model = models.build_model(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 64, 64))
    assert tuple(out.shape) == (2, 6, 64, 64)
    assert torch.sigmoid(out).mean().item() == pytest.approx(models.PRIOR, rel=0.5)


def test_model_size_is_about_24_million_parameters():
    assert 20e6 < models.count_parameters(models.build_model(pretrained=False)) < 28e6


def test_unknown_model_name_is_refused():
    with pytest.raises(ValueError):
        models.build_model("kongnet")


def test_loss_is_lower_for_the_right_answer():
    target = torch.from_numpy(conic.render_targets(np.array([[16.0, 16.0, 2.0]]), (32, 32)))[None]
    right = (target * 2 - 1) * 8   # large positive logits on the disk, large negative elsewhere
    wrong = -right
    assert losses.centre_loss(right, target) < 0.05 < losses.centre_loss(wrong, target)
    assert torch.isfinite(losses.centre_loss(torch.zeros(1, 6, 32, 32), torch.zeros(1, 6, 32, 32)))


def test_peaks_recover_rendered_centres_and_respect_threshold():
    centres = np.array([[10.0, 10.0, 2.0], [20.0, 25.0, 4.0]])
    prob = torch.from_numpy(conic.render_targets(centres, (32, 32)))[None] * 0.9
    prob[0, 2, 10, 10] = 0.95  # make each disk's centre its unique maximum
    prob[0, 4, 20, 25] = 0.95
    found, scores = decode.find_peaks(prob)
    assert sorted(found[0].tolist()) == sorted(centres.tolist())
    assert decode.find_peaks(prob * 0.5)[0][0].shape == (0, 3)


def test_peaks_closer_than_min_distance_merge_into_one():
    prob = torch.zeros(1, 1, 16, 16)
    prob[0, 0, 8, 8], prob[0, 0, 8, 10] = 0.9, 0.8
    assert len(decode.find_peaks(prob, min_distance=3)[0][0]) == 1
    assert len(decode.find_peaks(prob, min_distance=1)[0][0]) == 2


def test_rare_class_patches_get_more_weight():
    common = np.array([[5.0, 5.0, 1.0]] * 10)                  # ten epithelial nuclei
    rare = np.array([[5.0, 5.0, 1.0]] * 9 + [[9.0, 9.0, 0.0]])  # nine epithelial and one neutrophil
    weights = sampler.patch_weights([common, common, common, rare, np.zeros((0, 3))])
    assert weights[3] > weights[0] > weights[4] > 0


def test_an_empty_patch_gets_the_floor_share_of_the_mean_weight():
    one = np.array([[5.0, 5.0, 0.0]])                           # one neutrophil
    weights = sampler.patch_weights([one, one, one, one, np.zeros((0, 3))])
    # Each of the four patches has raw weight r and the mean is 0.8 r, so each gets log(1 + 1.25); the empty patch
    # would get 0, so the mean before the floor is 4 log(2.25) / 5 and the floor is a tenth of that.
    assert weights[0] == pytest.approx(np.log1p(1.25))
    assert weights[4] == pytest.approx(sampler.FLOOR_SHARE * 4 * np.log1p(1.25) / 5)


def test_peaks_are_found_on_logits_so_saturated_maps_give_one_peak_per_nucleus():
    class Saturated(torch.nn.Module):
        """Returns logits of 30 on a 5 x 5 square and -30 elsewhere: the sigmoid of 30 is exactly 1.0 in float32."""
        def forward(self, x):
            out = torch.full((x.shape[0], 6, x.shape[2], x.shape[3]), -30.0)
            out[:, 2, 10:15, 10:15] = 30.0
            out[:, 2, 12, 12] = 31.0  # the centre is the largest logit, as a trained model's would be
            return out
    centres = decode.predict_centres(Saturated(), torch.zeros(2, 3, 32, 32), torch.device("cpu"))
    assert [len(c) for c in centres] == [1, 1]
    assert centres[0][0].tolist() == [12.0, 12.0, 2.0]


def test_logit_is_the_inverse_of_the_sigmoid():
    assert decode.logit(0.5) == 0.0
    assert torch.sigmoid(torch.tensor(decode.logit(0.8))).item() == pytest.approx(0.8)


def test_epoch_order_repeats_for_seed_and_epoch():
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    assert sampler.epoch_order(weights, 20, 0, 1) == sampler.epoch_order(weights, 20, 0, 1)
    assert sampler.epoch_order(weights, 20, 0, 1) != sampler.epoch_order(weights, 20, 0, 2)
