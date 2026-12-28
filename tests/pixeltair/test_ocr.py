import contextlib
import functools
import os
import random
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from tiny import polygon
from torch.nn import functional as F

from scalesr.config import OCR_DEFAULTS
from scalesr.losses.ocr import CHARSET, Gate, OCRLoss, Recognizer, along, parseq, rectified_crops


@functools.lru_cache(maxsize=1)
def recognizer():
    torch.manual_seed(0)
    return Recognizer(parseq())


def image(batch=1):
    generator = torch.Generator().manual_seed(4)
    return torch.rand((batch, 3, 512, 512), generator=generator) * 2 - 1


def items():
    return [
        {"text": "HELLO", "polygon": polygon(64, 96, 192, 128)},
        {"text": "15 ST", "polygon": polygon(300, 96, 400, 128)},
        {"text": "x", "polygon": polygon(200, 300, 260, 380)},
        {"text": "Café", "polygon": polygon(200, 400, 260, 430)},
        {"text": "bad", "polygon": polygon(10, 10, 60, 30)[:8] + polygon(10, 10, 60, 30)[:7:-1]},
    ]


def loss(ce=1.0, feat=1.0, readable=False, limit=16):
    config = {**OCR_DEFAULTS, "ce": ce, "feat": feat, "require_gt_readable": readable}
    ocr = OCRLoss({**config, "max_instances": limit}, recognizer())
    return lambda prediction, target, instances, seed=0: ocr(
        prediction, target, instances, random.Random(seed)
    )


def test_rectangle_is_the_resized_box():
    source = image(2)
    boxes = [(1, (64, 96, 192, 128)), (0, (100, 40, 228, 104)), (1, (300, 200, 364, 216))]
    crops = rectified_crops(source, [(b, polygon(*box)) for b, box in boxes])
    assert crops.shape == (3, 3, 32, 128)
    for crop, (batch, (x0, y0, x1, y1)) in zip(crops, boxes):
        box = source[batch : batch + 1, :, y0:y1, x0:x1]
        expected = F.interpolate(box, size=(32, 128), mode="bilinear", align_corners=False)[0]
        torch.testing.assert_close(crop, expected, atol=2e-4, rtol=0)
    torch.testing.assert_close(crops[0], source[1, :, 96:128, 64:192], atol=2e-4, rtol=0)


def test_upsampling_stays_in_the_box():
    """G2A-03: a white box on black gives a white crop, and no gradient reaches its neighbours."""
    x0, y0, x1, y1 = 300, 200, 364, 216
    source = torch.zeros(1, 3, 512, 512)
    source[..., y0:y1, x0:x1] = 1
    source.requires_grad_()
    crop = rectified_crops(source, [(0, polygon(x0, y0, x1, y1))])
    torch.testing.assert_close(crop, torch.ones_like(crop), atol=1e-6, rtol=0)
    crop.sum().backward()
    inside = torch.zeros(512, 512, dtype=torch.bool)
    inside[y0:y1, x0:x1] = True
    gradient = source.grad[0].abs().sum(0)
    assert gradient[inside].all() and not gradient[~inside].any()


def test_uneven_points_and_reading_direction():
    source = image()
    even = polygon(64, 96, 192, 128)
    uneven = [list(point) for point in even]
    for number in range(1, 7):
        uneven[number][0] = 64 + 128 * (number / 7) ** 2
    crops = rectified_crops(source, [(0, even), (0, uneven), (0, even[8:] + even[:8])])
    torch.testing.assert_close(crops[0], crops[1], atol=2e-4, rtol=0)
    torch.testing.assert_close(crops[2], crops[0].flip(-1, -2), atol=2e-4, rtol=0)


def test_along_repeated_points():
    points = torch.tensor([[0.0, 0], [0, 0], [4, 0], [4, 0], [8, 0]]).numpy()
    assert along(points, torch.tensor([0.0, 0.25, 0.5, 1]).numpy()).tolist() == [[0.5, 0], [2, 0], [4, 0], [7.5, 0]]


def test_empty():
    assert rectified_crops(image(), []).shape == (0, 3, 32, 128)
    assert recognizer().read(torch.zeros(0, 3, 32, 128)) == []
    prediction = image().requires_grad_()
    terms, counts = loss()(prediction, image(), [[items()[3]]])
    assert counts["ocr_count"] == counts["ocr_eligible"] == 0 and all(value.item() == 0 for value in terms.values())


def test_eligibility():
    ocr = OCRLoss(OCR_DEFAULTS, recognizer())
    usable = [item["text"] for item in items() if ocr.usable(item)]
    assert usable == ["HELLO", "x"]
    assert sorted(CHARSET) == [chr(code) for code in range(33, 127)]
    assert not recognizer().can_encode("") and not recognizer().can_encode("x" * 26)
    _, counts = loss()(image(), image(), [items()])
    assert counts["ocr_count"] == counts["ocr_eligible"] == 2


def test_gradient_reaches_only_the_polygon():
    before = {name: value.clone() for name, value in recognizer().model.state_dict().items()}
    for ce, feat in ((1.0, 0.0), (0.0, 1.0)):
        prediction = image().requires_grad_()
        terms, _ = loss(ce, feat)(prediction, image().flip(-1), [items()[:1]])
        assert (terms["ocr_ce"] > 0) == (ce > 0) and (terms["ocr_feat"] > 0) == (feat > 0)
        sum(terms.values()).backward()
        inside = torch.zeros(512, 512, dtype=torch.bool)
        inside[96:128, 64:192] = True
        gradient = prediction.grad[0].abs().sum(0)
        assert gradient[96:128, 64:192].gt(0).float().mean() > 0.99
        assert not gradient[~inside].any()
    for name, value in recognizer().model.state_dict().items():
        assert torch.equal(value, before[name])
    assert all(p.grad is None and not p.requires_grad for p in recognizer().model.parameters())


def test_feature_loss_of_identical_images_is_zero():
    terms, counts = loss()(image(), image(), [items()])
    assert counts["ocr_count"] == 2 and terms["ocr_feat"] == 0 and terms["ocr_ce"] > 0


def test_readable_gate():
    crops = rectified_crops(image(), [(0, items()[0]["polygon"])])
    text = recognizer().read(crops)[0]
    try:
        recognizer().read = lambda crops: ["HELLO", "wrong"]
        _, counts = loss(readable=True)(image(), image(), [items()])
        assert counts["ocr_count"] == counts["ocr_eligible"] == 1
        for read in ("hello", "HELL", "HELLO ", "HELLO!"):
            recognizer().read = lambda crops, read=read: [read, read]
            _, counts = loss(readable=True)(image(), image(), [items()])
            assert counts["ocr_eligible"] == 0, read
    finally:
        del recognizer().read
    assert isinstance(text, str)


def test_ce_matches_a_single_text():
    crops = rectified_crops(image(), [(0, items()[0]["polygon"]), (0, items()[2]["polygon"])])
    both = recognizer().ce(crops, ["HELLO", "x"])
    alone = torch.cat([recognizer().ce(crops[:1], ["HELLO"]), recognizer().ce(crops[1:], ["x"])])
    torch.testing.assert_close(both, alone, atol=1e-4, rtol=1e-4)
    # The first token depends on nothing but the image: compare with the autoregressive logits.
    model, tokenizer = recognizer().model, recognizer().tokenizer
    model.refine_iters = 0
    try:
        with torch.no_grad():
            logits = model(tokenizer, crops[:1])
    finally:
        model.refine_iters = 1
    greedy = "".join(c for c in recognizer().tokenizer.decode(logits.softmax(-1))[0][0])
    if recognizer().can_encode(greedy):
        steps = len(greedy) + 1
        target = tokenizer.encode([greedy])[0, 1:]
        if steps <= logits.shape[1]:
            expected = F.cross_entropy(logits[0, :steps], target)
            torch.testing.assert_close(
                recognizer().ce(crops[:1], [greedy])[0], expected, atol=1e-4, rtol=1e-4
            )


def test_strict_float32():
    """G2A-R3-08: no TF32 inside the recognizer, and the setting of the caller outside."""
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    before, seen = (matmul.allow_tf32, cudnn.allow_tf32), []

    def watch(*unused):
        seen.append((matmul.allow_tf32, cudnn.allow_tf32))

    hooks = [
        module.register_forward_pre_hook(watch)
        for module in (recognizer().model.encoder.patch_embed, recognizer().model.head)
    ]
    crops = rectified_crops(image(), [(0, items()[0]["polygon"])])
    try:
        for setting in ((True, True), (False, True), (False, False)):
            matmul.allow_tf32, cudnn.allow_tf32 = setting
            for call in (recognizer().read, recognizer().features, lambda c: recognizer().ce(c, ["a"])):
                seen.clear()
                call(crops)
                assert seen and set(seen) == {(False, False)}
                assert (matmul.allow_tf32, cudnn.allow_tf32) == setting
            try:
                recognizer().features(crops[:, :1])
            except Exception:
                pass
            assert (matmul.allow_tf32, cudnn.allow_tf32) == setting
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = before
        for hook in hooks:
            hook.remove()


def boxes(count):
    """count readable-by-assumption instances on a grid of small boxes."""
    corners = [(20 + 120 * (n % 4), 20 + 60 * (n // 4)) for n in range(count)]
    return [{"text": "abc"[: 1 + n % 3], "polygon": polygon(x, y, x + 90, y + 30)} for n, (x, y) in enumerate(corners)]


def split_batch():
    """Four images with 0, 1, 7 and 3 eligible instances, prediction and target."""
    generator = torch.Generator().manual_seed(5)
    prediction = torch.rand((4, 3, 512, 512), generator=generator) * 2 - 1
    return prediction, prediction.flip(-1), [[], boxes(1), boxes(7), boxes(3)]


def test_uneven_counts_equal_the_concatenated_batch():
    """G2A-01: averaging micro-batches (accumulation) gives the loss and gradient of all at once."""
    prediction, target, instances = split_batch()
    whole = prediction.clone().requires_grad_()
    terms, counts = loss()(whole, target, instances)
    sum(terms.values()).backward()
    assert counts["ocr_count"] == 11
    for size in (1, 2):
        parts, values = prediction.clone().requires_grad_(), []
        for start in range(0, 4, size):
            part = slice(start, start + size)
            micro, _ = loss()(parts[part], target[part], instances[part])
            values.append(sum(micro.values()) * size / 4)
            if micro["ocr_ce"].requires_grad:
                values[-1].backward()
        torch.testing.assert_close(sum(values).detach(), sum(terms.values()).detach(), rtol=1e-4, atol=0)
        torch.testing.assert_close(parts.grad, whole.grad, rtol=1e-3, atol=1e-7)


def test_uneven_counts_across_two_processes():
    """G2A-01 through DistributedDataParallel: one rank without, or with fewer, instances."""
    script = Path(__file__).with_name("ocr_distributed.py")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2"]
    environment = {**os.environ, "OMP_NUM_THREADS": "4"}
    subprocess.run([*command, str(script)], check=True, env=environment)


def test_instance_limit():
    """One text-dense image supervises at most max_instances, a seeded random subset."""
    source = image(2)
    limited = loss(limit=4)
    terms, counts = limited(source, source.flip(-1), [boxes(12), boxes(2)])
    assert counts["ocr_eligible"] == 14 and counts["ocr_count"] == 6
    again, _ = limited(source, source.flip(-1), [boxes(12), boxes(2)])
    other, _ = limited(source, source.flip(-1), [boxes(12), boxes(2)], seed=1)
    assert terms["ocr_ce"] == again["ocr_ce"] != other["ocr_ce"]


WORDS = ("HELLO", "b", "Third-1", "Zq", "five5", "SIX", "seventh", "8")


def paired_batch():
    """Three images of different content; the ground truth is readable where kept says so."""
    generator = torch.Generator().manual_seed(7)
    prediction = torch.rand((3, 3, 512, 512), generator=generator) * 2 - 1
    target = torch.rand((3, 3, 512, 512), generator=generator) * 2 - 1
    corners = [(16 + 120 * (n % 4), 40 + 90 * (n // 4)) for n in range(8)]
    boxes = [(x, y, x + 64 + 4 * n, y + 24 + 2 * n) for n, (x, y) in enumerate(corners)]
    rows = [(0, n, WORDS[n]) for n in range(6)] + [(2, n, WORDS[7 - n]) for n in range(8)]
    kept = [(0, 1), (0, 3), (0, 4), (2, 0), (2, 2), (2, 3), (2, 6), (2, 7)]
    instances = [[], [], []]
    for index, n, text in rows:
        instances[index].append({"text": text, "polygon": polygon(*boxes[n])})
    return prediction, target, instances, [(i, boxes[n], t) for i, n, t in rows if (i, n) in kept]


def box_crop(images, index, box):
    x0, y0, x1, y1 = box
    part = images[index : index + 1, :, y0:y1, x0:x1]
    return F.interpolate(part, size=(32, 128), mode="bilinear", align_corners=False)


def expected_terms(prediction, target, pairs, ce, feat):
    """The definition of section 4.5, from (image, box, transcription) triples."""
    total = {"ocr_ce": 0, "ocr_feat": 0}
    for index, box, text in pairs:
        crop, real = box_crop(prediction, index, box), box_crop(target, index, box)
        total["ocr_ce"] = total["ocr_ce"] + ce * recognizer().ce(crop, [text])[0] / 3
        with torch.no_grad():
            real = recognizer().features(real)
        difference = (recognizer().features(crop) - real).abs().mean()
        total["ocr_feat"] = total["ocr_feat"] + feat * difference / 3
    return total


@contextlib.contextmanager
def knowing_reader(target, pairs):
    """A reader that knows, by the pixels, which ground-truth crops are readable."""
    known = [(box_crop(target, index, box)[0], text) for index, box, text in pairs]

    def read(crops):
        texts = []
        for crop in crops:
            found = [text for real, text in known if (real - crop).abs().max() < 1e-3]
            texts.append(found[0] if found else "?")
        return texts

    recognizer().read = read
    try:
        yield
    finally:
        del recognizer().read


def paired_config(limit):
    return {**OCR_DEFAULTS, "ce": 0.7, "feat": 0.3, "max_instances": limit}


def paired_loss(limit, seed, *gate):
    prediction, target, instances, pairs = paired_batch()
    prediction.requires_grad_()
    ocr = OCRLoss(paired_config(limit), recognizer())
    with knowing_reader(target, pairs):
        terms, counts = ocr(prediction, target, instances, random.Random(seed), *gate)
    gradient = torch.autograd.grad(sum(terms.values()), prediction)[0]
    return terms, counts, gradient, pairs


def check_pairs(terms, gradient, pairs):
    prediction, target, _, _ = paired_batch()
    prediction.requires_grad_()
    expected = expected_terms(prediction, target, pairs, 0.7, 0.3)
    for name, value in expected.items():
        torch.testing.assert_close(terms[name], value, rtol=1e-4, atol=1e-6)
    reference = torch.autograd.grad(sum(expected.values()), prediction)[0]
    error = (gradient - reference).norm() / reference.norm()
    assert error < 1e-3, f"gradient differs by {error:.3g}"


def test_crops_keep_their_transcriptions():
    """G2A-R5-03: readable instances that are not consecutive, in two of three images."""
    terms, counts, gradient, pairs = paired_loss(16, 0)
    assert counts["ocr_eligible"] == counts["ocr_count"] == len(pairs) == 8
    check_pairs(terms, gradient, pairs)


def test_capped_crops_keep_their_transcriptions():
    """G2A-R5-03 with the cap: which instances were drawn follows from where the gradient is."""
    drawn = []
    for seed in range(3):
        terms, counts, gradient, pairs = paired_loss(2, seed)
        assert counts["ocr_eligible"] == 8 and counts["ocr_count"] == 4
        used = [(i, b, t) for i, b, t in pairs if gradient[i, :, b[1] : b[3], b[0] : b[2]].any()]
        assert [index for index, _, _ in used] == [0, 0, 2, 2]
        check_pairs(terms, gradient, used)
        drawn.append(tuple(text for _, _, text in used))
    assert len(set(drawn)) > 1
    # Over many seeds every instance gets its turn, at its share of the draws.
    ocr = OCRLoss({**OCR_DEFAULTS, "max_instances": 2}, recognizer())
    polygons = [(index, None) for index, _, _ in pairs]
    draws = [ocr.limit(polygons, random.Random(seed)) for seed in range(1000)]
    for number, (index, _) in enumerate(polygons):
        share = sum(number in kept for kept in draws) / len(draws)
        assert abs(share - {0: 2 / 3, 2: 2 / 5}[index]) < 0.06


def former_loss(self, prediction, target, instances, rng):
    """OCRLoss.__call__ as it was before the gate (commit 877f3e6), which trained the runs of stage 1."""
    polygons, texts = [], []
    for index, items in enumerate(instances):
        for item in items:
            if self.usable(item):
                polygons.append((index, item["polygon"]))
                texts.append(item["text"])
    size = tuple(self.config["crop"])
    with torch.no_grad():
        real = rectified_crops(target, polygons, size)
        read = self.recognizer.read(real)
        keep = [n for n in range(len(texts)) if read[n] == texts[n]]
        eligible = len(keep)
        keep = [keep[n] for n in self.limit([polygons[n] for n in keep], rng)]
        real = real[torch.tensor(keep, dtype=torch.long)]
        polygons, texts = [polygons[n] for n in keep], [texts[n] for n in keep]
    images = len(prediction)
    features = self.recognizer.features(rectified_crops(prediction, polygons, size))
    ce = self.recognizer.ce_from_features(features, texts).sum() / images
    with torch.no_grad():
        reference = self.recognizer.features(real)
    feat = (features - reference).abs().flatten(1).mean(1).sum() / images
    terms = {"ocr_ce": ce * self.config["ce"], "ocr_feat": feat * self.config["feat"]}
    return terms, {"ocr_eligible": eligible, "ocr_count": len(texts)}


def test_gate_all_is_the_former_loss():
    """Phase 2: without a gate, and with gate all, the same bits and the same random draws as before."""
    prediction, target, instances, pairs = paired_batch()
    prediction.requires_grad_()
    for limit, seed in ((16, 0), (2, 0), (2, 1)):
        # A gate in the configuration has no effect by itself: validation is never gated.
        ocr = OCRLoss({**paired_config(limit), "gate": "hinted"}, recognizer())
        with knowing_reader(target, pairs):
            former = random.Random(seed)
            wanted, numbers = former_loss(ocr, prediction, target, instances, former)
            gradient = torch.autograd.grad(sum(wanted.values()), prediction)[0]
            for gate in ((), (Gate("all", [[1], [], [0, 2]], random.Random(5)),)):
                rng = random.Random(seed)
                terms, counts = ocr(prediction, target, instances, rng, *gate)
                assert terms.keys() == wanted.keys()
                assert all(torch.equal(terms[name], wanted[name]) for name in wanted)
                assert torch.equal(torch.autograd.grad(sum(terms.values()), prediction)[0], gradient)
                assert {name: counts[name].item() for name in numbers} == numbers
                assert rng.getstate() == former.getstate()
                assert all(each.rng.getstate() == random.Random(5).getstate() for each in gate)
                assert counts["ocr_set"] == counts["ocr_count"] and ("ocr_hinted" in counts) == bool(gate)


# Positions in the lists of paired_batch() that knowing_reader can read, and some that are hinted.
READABLE = [[1, 3, 4], [], [0, 2, 3, 6, 7]]
HINTED = [[0, 1, 4], [], [2, 5, 7]]


def test_gates_choose_the_supervised_words():
    """Phase 2: the terms are the sum over the chosen words, still divided by the number of images."""
    for limit in (16, 2):
        for seed in range(3):
            common = []
            for name in ("all", "hinted", "random_matched"):
                gate = Gate(name, HINTED, random.Random(seed + 100))
                terms, counts, gradient, pairs = paired_loss(limit, seed, gate)
                common.append(gate.common)
                assert gate.eligible == [3, 0, 5]
                both = [[n for n in own if n in hints] for own, hints in zip(gate.common, HINTED)]
                if name == "random_matched":
                    assert [len(items) for items in gate.supervised] == [len(items) for items in both]
                    assert all(set(a) <= set(b) for a, b in zip(gate.supervised, gate.common))
                else:
                    assert gate.supervised == (gate.common if name == "all" else both)
                sizes = [sum(map(len, items)) for items in (gate.common, both, gate.supervised)]
                names = ("ocr_eligible", "ocr_set", "ocr_hinted", "ocr_count")
                assert [counts[n].item() for n in names] == [8, *sizes]
                places = [(image, n) for image, items in enumerate(READABLE) for n in items]
                used = [p for p, (image, n) in zip(pairs, places) if n in gate.supervised[image]]
                assert len(used) == sizes[-1]
                if used:
                    check_pairs(terms, gradient, used)
            assert common[0] == common[1] == common[2]
            assert limit == 2 or common[0] == READABLE
    # Nothing hinted: nothing supervised, and the generator gets no gradient from the OCR loss.
    prediction, target, instances, pairs = paired_batch()
    for name in ("hinted", "random_matched"):
        gate = Gate(name, [[], [], []], random.Random(0))
        with knowing_reader(target, pairs):
            terms, counts = OCRLoss(paired_config(16), recognizer())(
                prediction.requires_grad_(), target, instances, random.Random(0), gate
            )
        assert counts["ocr_set"] == 8 and counts["ocr_count"] == counts["ocr_hinted"] == 0
        assert all(term == 0 and not term.requires_grad for term in terms.values())
    try:
        Gate("random", HINTED, random.Random(0))([], [])
    except ValueError as error:
        assert "Unknown loss.ocr.gate" in str(error)
    else:
        raise AssertionError("Accepted an unknown gate")


def test_random_gate_ignores_the_hints():
    """Phase 2: every word of the common set gets the same share, whether it is hinted or not."""
    common = [(0, n) for n in (0, 2, 3, 5, 6, 8)] + [(1, n) for n in range(4)]
    counts, draws = {place: 0 for place in common}, 6000
    for seed in range(draws):
        gate = Gate("random_matched", [[1, 2, 5], [0, 1, 3, 7]], random.Random(seed))
        chosen = gate(common, common)
        assert [len(items) for items in gate.supervised] == [2, 3]
        for place in chosen:
            counts[place] += 1
    for (image, n), count in counts.items():
        assert abs(count / draws - (2 / 6, 3 / 4)[image]) < 0.03, (image, n, count / draws)


def test_crop_orientation():
    """The first point of the polygon is the top left of the crop, whatever the box looks like."""
    source = torch.zeros(1, 3, 512, 512)
    source[0, 0] = torch.arange(512.0)  # red grows to the right
    source[0, 1] = torch.arange(512.0)[:, None]  # green grows downwards
    upright, turned = polygon(100, 200, 300, 260), polygon(100, 200, 160, 400)
    # Text that runs downwards: its top edge is the right side of the box.
    down = [[160, 200 + 200 * n / 7] for n in range(8)] + [[100, 400 - 200 * n / 7] for n in range(8)]
    crops = rectified_crops(source, [(0, upright), (0, turned), (0, down)])
    for crop in crops[:2]:
        assert (crop[0].diff(dim=1) > 0).all() and (crop[1].diff(dim=0) > 0).all()
        assert crop[0].diff(dim=0).abs().max() < 1e-2 and crop[1].diff(dim=1).abs().max() < 1e-2
    assert (crops[2, 1].diff(dim=1) > 0).all() and (crops[2, 0].diff(dim=0) < 0).all()


def test_ce_does_not_see_the_answer():
    """Teacher forcing: the loss of a character depends on the characters before it only."""
    crops = rectified_crops(image(), [(0, items()[0]["polygon"])])
    model, tokenizer = recognizer().model, recognizer().tokenizer
    memory, text = recognizer().features(crops), "abcd"
    with torch.no_grad():
        losses, context = [], [tokenizer.bos_id]
        for token in [*tokenizer._tok2ids(text), tokenizer.eos_id]:
            tokens = torch.tensor([context])
            steps = len(context)
            ahead = torch.ones(steps, steps, dtype=torch.bool).triu(1)
            query = model.pos_queries[:, steps - 1 : steps]
            hidden = model.decode(tokens, memory, ahead, tgt_query=query, tgt_query_mask=ahead[-1:])
            losses.append(F.cross_entropy(model.head(hidden)[:, 0], torch.tensor([token])))
            context.append(token)
    expected = torch.stack(losses).mean()
    torch.testing.assert_close(recognizer().ce(crops, [text])[0], expected, rtol=1e-4, atol=1e-5)


def test_vocabulary_is_that_of_the_released_model():
    """G2A-R6-02: token ids are positions in this string, so its order is part of the weights."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    released = "0123456789" + letters + letters.upper() + "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    assert CHARSET == released and len(CHARSET) == 94
    # The configuration of the released checkpoint, where the reference checkout is available.
    source = Path("/collaborator/Agent/models/parseq/configs/charset/94_full.yaml")
    if source.is_file():
        assert yaml.safe_load(source.read_text())["model"]["charset_train"] == CHARSET
    else:
        print("skipped: comparison with the reference checkout")
    tokenizer = recognizer().tokenizer
    assert (tokenizer.eos_id, tokenizer.bos_id, tokenizer.pad_id, len(tokenizer)) == (0, 95, 96, 97)
    known = {"0": 1, "9": 10, "a": 11, "z": 36, "A": 37, "Z": 62, "!": 63, "~": 94}
    for char, token in known.items():
        assert tokenizer.encode([char]).tolist() == [[95, token, 0]], char
    assert tokenizer.encode(["aA0", "b"]).tolist() == [[95, 11, 37, 1, 0], [95, 12, 0, 96, 96]]
    # What the head predicts for these ids: end of text is 0, everything after it is ignored.
    scores = F.one_hot(torch.tensor([[37, 11, 1, 0, 50], [62, 36, 94, 63, 0]]), 95).float()
    assert tokenizer.decode(scores)[0] == ["Aa0", "Zz~!"]


def test_crop_follows_a_bend():
    """G2A-R6-05: a strip that rises to (200, 100) and falls again, 40 pixels high."""
    top = [[100 + 25 * n, 200 - 25 * n] for n in range(5)]  # four short steps up ...
    top += [[200 + 100 * n / 3, 100 + 100 * n / 3] for n in range(1, 4)]  # ... three long ones down
    bend = top + [[x, y + 40] for x, y in reversed(top)]
    assert len(bend) == 16
    source = torch.zeros(1, 3, 512, 512)
    source[0, 0] = torch.arange(512.0)
    source[0, 1] = torch.arange(512.0)[:, None]
    source.requires_grad_()
    crop = rectified_crops(source, [(0, bend)])[0]
    # Both legs are equally long, so column u of the crop is at x = 100 + 200 u, |x - 200| below
    # the top of the bend. A pixel with index n has its centre at n + 0.5.
    x = 100 + 200 * (torch.arange(128) + 0.5) / 128
    down = 40 * (torch.arange(32) + 0.5) / 32
    torch.testing.assert_close(crop[0].detach(), (x - 0.5).expand(32, 128), atol=1e-2, rtol=0)
    y = 100 + (x - 200).abs() + down[:, None]
    torch.testing.assert_close(crop[1].detach(), y - 0.5, atol=1e-2, rtol=0)

    crop.sum().backward()
    support = source.grad[0].abs().sum(0) > 0
    rows, columns = torch.meshgrid(torch.arange(512) + 0.5, torch.arange(512) + 0.5, indexing="ij")
    below = rows - (100 + (columns - 200).abs())  # depth below the top edge
    assert not support[(below < -2) | (below > 42) | (columns < 99) | (columns > 301)].any()
    for column, row in ((200, 105), (200, 120), (200, 135), (130, 190), (270, 190)):
        assert support[row - 1 : row + 2, column - 1 : column + 2].any(), (column, row)
    assert not support[180:, 195:206].any()  # the straight line between the ends passes here
