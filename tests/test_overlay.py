import numpy as np

from clipforge.vision.faces import Face
from clipforge.vision.overlay import find_overlay_box


def _edges_with_box(x0, y0, x1, y1, h=1080, w=1920, noise=6.0, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.random((2, h, w)).astype(np.float32) * noise  # averaged gameplay edges: weak and everywhere
    e[0, y0:y1, x0 - 1:x0 + 1] = 120  # vertical borders (x-gradient)
    e[0, y0:y1, x1 - 1:x1 + 1] = 120
    e[1, y0 - 1:y0 + 1, x0:x1] = 120  # horizontal borders (y-gradient)
    e[1, y1 - 1:y1 + 1, x0:x1] = 120
    return e


def test_finds_the_streamer_facecam_box():
    # geometry measured on the StreamerY GTA 6 stream: overlay x 0-392, y 432-653, face ~53 px wide
    edges = _edges_with_box(2, 432, 392, 653)
    box = find_overlay_box(edges, Face(167, 520, 53, 69))
    assert box is not None
    x0, y0, x1, y1 = box
    assert x0 <= 8 and 384 <= x1 <= 392 and 432 <= y0 <= 440 and 645 <= y1 <= 653


def test_overlay_flush_with_frame_edge():
    edges = _edges_with_box(2, 432, 392, 653)
    edges[0, :, :4] = 0  # no drawn left border: the overlay sits on the frame edge
    box = find_overlay_box(edges, Face(167, 520, 53, 69))
    assert box is not None and box[0] == 0


def test_no_border_means_no_box():
    rng = np.random.default_rng(1)
    edges = rng.random((2, 1080, 1920)).astype(np.float32) * 6
    assert find_overlay_box(edges, Face(167, 520, 53, 69)) is None
