import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from brickstash import guide, image, inventory, solver          # noqa: E402
from brickstash.catalog import COLORS, SIZES, rgb                # noqa: E402
from brickstash.mosaic import Mosaic                             # noqa: E402

NAMES = list(COLORS)


def picture(rows, cols, seed=0):
    rng = np.random.default_rng(seed)
    coarse = rng.random((rows // 4 + 2, cols // 4 + 2, 3))
    return np.kron(coarse, np.ones((4, 4, 1)))[:rows, :cols] * 0.8 + rng.random((rows, cols, 3)) * 0.2


def pile(rows, cols, slack, colors, sizes, seed=0):
    rng = np.random.default_rng(seed)
    w, v = rng.dirichlet(np.ones(len(colors)) * 3), rng.dirichlet(np.ones(len(sizes)) * 3)
    return {(s, c): n for (i, s), (j, c) in itertools.product(enumerate(sizes), enumerate(colors))
            if (n := int(round(slack * rows * cols * w[j] * v[i] / (s[0] * s[1])))) > 0}


def check(m):
    """The rules every plan must obey."""
    R, C = m.shape
    seen = Counter(x for p in m.plates for x in p.studs)
    assert all(n == 1 for n in seen.values()), "two plates overlap"
    assert all(0 <= r < R and 0 <= c < C for r, c in seen), "a plate hangs off the edge"
    for k, n in m.used().items():
        assert n <= m.inventory.get(k, 0), f"used {n} of {k}, only own {m.inventory.get(k, 0)}"
    for p in m.plates:
        assert tuple(sorted((p.h, p.w))) == p.size
        if m.keep_sections:
            assert len(m.sections_of(p)) == 1, "a plate crosses a section edge"
    if m.gap is not None:
        assert 0 <= m.gap <= 1


@pytest.mark.parametrize("rows,cols,slack,keep,seed", [
    (16, 16, 1.5, True, 1), (16, 24, 1.1, True, 2), (24, 16, 0.6, False, 3),
    (40, 24, 2.5, True, 4), (17, 19, 1.3, False, 5), (32, 32, 1.0, True, 6)])
def test_rules_hold(rows, cols, slack, keep, seed):
    m = Mosaic(picture(rows, cols, seed), pile(rows, cols, slack, NAMES[:8], list(SIZES), seed),
               "White", keep_sections=keep).solve(6)
    check(m)
    assert m.gap is not None and m.gap < 0.05
    if slack >= 1.5:
        assert m.bare() == 0


@pytest.mark.parametrize("seed", range(6))
def test_tiny_problems_match_exact_answer(seed):
    """Compare with an independent exact model that lists every placement directly."""
    import highspy
    R, C = 6, 7
    inv = pile(R, C, 1.2, NAMES[:4], [(1, 1), (1, 2), (1, 3), (2, 2), (2, 4)], seed)
    m = Mosaic(picture(R, C, seed), inv, "Black", keep_sections=False)
    names, pb = m.problem()
    chroma = lambda lab: np.hypot(lab[1], lab[2])
    d = lambda r, c, lab, loud=1.0: (((pb.target_lab[r, c] - lab) ** 2).sum() + loud * max(
        0, chroma(lab) - chroma(pb.target_lab[r, c])) ** 2) / 100
    bare = {(r, c): d(r, c, pb.base_lab, 0) + pb.bare_penalty for r in range(R) for c in range(C)}
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("mip_rel_gap", 0.0)
    cover, stock = {x: [] for x in bare}, {k: [] for k in inv}
    for (s, name), n in inv.items():
        for hh, ww in {s, s[::-1]}:
            for r, c in itertools.product(range(R - hh + 1), range(C - ww + 1)):
                cells = [(r + a, c + b) for a in range(hh) for b in range(ww)]
                lab = pb.color_lab[names.index(name)]
                x = h.addBinary(obj=float(sum(d(*q, lab) - bare[q] for q in cells)))
                stock[s, name].append(x)
                for q in cells:
                    cover[q].append(x)
    for xs in cover.values():
        h.addConstr(sum(xs) <= 1)
    for k, xs in stock.items():
        if xs:
            h.addConstr(sum(xs) <= inv[k])
    h.run()
    exact = h.getInfo().objective_function_value + sum(bare.values())
    sol = solver.solve(pb, 8)
    assert sol.cost >= exact - 1e-3 and sol.bound <= exact + 1e-3       # bound is honest
    assert sol.cost <= exact * 1.005 + 1e-3                             # and we reach the optimum


def test_only_1x1_matches_assignment_problem():
    m = Mosaic(picture(16, 16, 9), pile(16, 16, 1.4, NAMES[:6], [(1, 1)], 9), "White")
    names, pb = m.problem()
    t = pb.target_lab.reshape(-1, 3)
    cols = np.repeat(np.arange(len(names)), [m.inventory[(1, 1), n] for n in names])
    cost = ((t[:, None] - pb.color_lab[None]) ** 2).sum(2)
    vivid = np.hypot(*pb.color_lab[:, 1:].T)[None] - np.hypot(t[:, 1], t[:, 2])[:, None]
    cost = (cost + pb.loud * np.maximum(vivid, 0) ** 2)[:, cols] / 100
    r, c = linear_sum_assignment(cost)
    m.solve(10)
    assert m.bare() == 0
    assert solver.total_cost(*_indexed(m)) == pytest.approx(cost[r, c].sum(), rel=1e-4)


def _indexed(m):
    names, pb = m.problem()
    return pb, [solver.Plate(p.row, p.col, p.h, p.w, p.size, names.index(p.color)) for p in m.plates]


def test_one_brick_and_no_usable_brick():
    m = Mosaic(picture(16, 16), {((2, 4), "Red"): 1}, "White").solve(3)
    check(m)
    assert len(m.plates) <= 1
    m = Mosaic(picture(16, 16)[:1, :1], {((2, 4), "Red"): 1}, "White").solve(3)
    assert m.plates == [] and m.bare() == 1
    with pytest.raises(ValueError):
        Mosaic(picture(16, 16), {}, "White").solve(1)


def test_replan_keeps_finished_sections_and_drops_lost_pieces():
    m = Mosaic(picture(32, 32, 2), pile(32, 32, 1.3, NAMES[:8], list(SIZES), 2), "White").solve(5)
    done = [1, 4]
    before = {p for p in m.plates if m.sections_of(p) & set(done)}
    used = Counter((p.size, p.color) for p in m.plates if p not in before)
    lost = {k: n for k, n in used.most_common(3)}
    own = dict(m.inventory)
    old_plates = list(m.plates)
    new = m.replan(lost, done, 5)
    assert m.inventory == own and m.plates == old_plates, "re-planning changed the original"
    m = new
    check(m)
    assert before <= set(m.plates), "a finished section changed"
    for k, n in lost.items():
        assert m.inventory[k] <= max(own[k] - n, sum((p.size, p.color) == k for p in before))


def test_replan_when_everything_is_gone():
    m = Mosaic(picture(16, 32, 3), pile(16, 32, 1.2, NAMES[:4], [(1, 1), (2, 2)], 3), "White").solve(3)
    before = {p for p in m.plates if 1 in m.sections_of(p)}
    m = m.replan({k: n for k, n in m.inventory.items()}, [1], 3)
    check(m)
    assert set(m.plates) == before


def test_save_and_open():
    m = Mosaic(picture(16, 16), pile(16, 16, 1.2, NAMES[:5], list(SIZES)[:6]), "Tan", 0.4).solve(2)
    n = Mosaic.loads(m.dumps())
    assert n.plates == m.plates and n.inventory == m.inventory and n.shape == m.shape
    assert n.base == "Tan" and n.fit == 0.4
    for bad in ("", "[]", "{}", '{"format":"brickstash-1"}', "hello"):
        with pytest.raises(ValueError):
            Mosaic.loads(bad)


def test_brick_list_files():
    inv, notes = inventory.read_csv("size,color,count\n2x4,red,3\n4x2,Red,2\n9x9,Red,1\n1x1,Mauve,4\n1x2,Blue,two\n1x3,Tan,0\n")
    assert inv == {((2, 4), "Red"): 5} and len(notes) == 3
    inv2, _ = inventory.read_csv(inventory.write_csv(inv))
    assert inv2 == inv
    inv, notes = inventory.read_csv("Part,Color,Quantity,Is Spare\n3020,4,7,False\n3023b,71,9,False\n3626c,14,2,False\n")
    assert inv == {((2, 4), "Red"): 7, ((1, 2), "Light Bluish Gray"): 9} and "2 pieces" in notes[0]
    for bad in ("", "a,b\n1,2\n"):
        with pytest.raises(inventory.InventoryError):
            inventory.read_csv(bad)


def test_lab_reference_values():
    lab = image.srgb_to_lab([[1, 1, 1], [0, 0, 0], [1, 0, 0]])
    assert np.allclose(lab, [[100, 0, 0], [0, 0, 0], [53.24, 80.09, 67.20]], atol=0.05)


def test_guide_shows_every_section_and_odd_shapes():
    import pypdfium2
    for shape in ((16, 16), (40, 24), (24, 72)):
        m = Mosaic(picture(*shape), pile(*shape, 1.3, NAMES, list(SIZES)), "Black").solve(4)
        doc = pypdfium2.PdfDocument(guide.build_pdf(m, "Test: ünïcode 猫", "a4"))
        text = [doc[i].get_textpage().get_text_range() for i in range(len(doc))]
        a, b = m.section_grid()
        for s in range(1, a * b + 1):
            assert any(f"Section {s} of {a * b}" in t for t in text)
        counted = sum(int(t.split(" pieces")[0].split()[-1]) for t in text if t.startswith("Section "))
        assert counted == len(m.plates)


def test_long_picking_list_stays_on_the_page():
    import pypdfium2
    m = Mosaic(np.random.default_rng(0).random((16, 16, 3)),
               pile(16, 16, 1.4, NAMES, [(1, 1), (1, 2), (1, 3), (2, 2)]), "White", loud=0).solve(4)
    doc = pypdfium2.PdfDocument(guide.build_pdf(m, "Busy"))
    for page in doc:
        for obj in page.get_objects():
            left, low, right, top = obj.get_bounds()
            assert low > 15 and right < page.get_width() - 15 and top < page.get_height()

