"""Tests of the on-the-fly TSE dataset on synthetic audio (no corpora needed)."""

import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from lhotse import MonoCut, Recording
from lhotse.supervision import AlignmentItem, SupervisionSegment
from torch.utils.data import DataLoader

import fastmss.rirsimulator as rirsimulator
from fastmss import RIRSimulator
from fastmss.online import NoiseBank, RIRBank, TSEOnlineDataset, collate_tse

SR = 16000
N_SPK, N_UTT = 8, 8


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    """8 speakers, each a pure tone of its own frequency, plus RIRs and noises."""
    root = tmp_path_factory.mktemp("data")
    rng = np.random.RandomState(0)
    spk2cuts = {}
    for s in range(N_SPK):
        cuts = []
        for u in range(N_UTT):
            uid, dur = f"spk{s}-utt{u}", 2.0 + 0.25 * u
            t = np.arange(int(dur * SR)) / SR
            path = root / f"{uid}.wav"
            sf.write(path, 0.3 * np.sin(2 * np.pi * (300 + 400 * s) * t), SR)
            words = [AlignmentItem(f"w{i}", 0.1 + 0.4 * i, 0.3) for i in range(4)]
            sup = SupervisionSegment(
                uid, uid, 0, dur, speaker=f"spk{s}", alignment={"word": words}
            )
            rec = Recording.from_file(path, recording_id=uid)
            cuts.append(MonoCut(uid, 0, dur, 0, supervisions=[sup], recording=rec))
        spk2cuts[f"spk{s}"] = cuts

    for room in ("a", "b"):
        (root / "rirs" / room).mkdir(parents=True)
        for i in range(6):
            rir = rng.randn(4000) * np.exp(-np.arange(4000) / 600) * 0.2
            rir[:40], rir[40] = 0, 1.0
            sf.write(root / "rirs" / room / f"{i}.wav", rir * 0.9, SR)
    rooms = [[str(p) for p in sorted((root / "rirs" / "a").glob("*.wav"))]]
    (root / "all_rooms.json").write_text(json.dumps(rooms))
    for corpus, fs in (("n1", 16000), ("n2", 48000)):
        (root / corpus).mkdir()
        for i in range(2):
            sf.write(root / corpus / f"{i}.wav", rng.randn(3 * fs, 2) * 0.1, fs)
    return SimpleNamespace(root=root, spk2cuts=spk2cuts)


def make(data, **overrides):
    cfg = dict(
        samplerate=SR, seed=0, epoch_size=1000, duration=20, min_max_spk=[2, 4],
        max_concurrent_speakers=4, use_markov=False, hmm_fit_transitions_to=None,
        boost_overlap_factor=2.0, base_gain=[-30, -20], rel_gain=[-3, 3],
        speed_perturb=False, use_fir=False, crop_dur=8.0, min_target_speech=1.0,
        absent_prob=0.0, enroll_dur=[2.0, 4.0], target_type="early", early_ms=10,
        reverb_prob=0.0, noise_prob=0.0, snr_range=[-5, 15],
        rir_sources=[
            dict(name="real", weight=0.8, path=str(data.root / "rirs")),
            dict(name="sim", weight=0.2, path=str(data.root / "all_rooms.json")),
        ],
        noise_corpora=[
            dict(name="n1", weight=0.75, path=str(data.root / "n1")),
            dict(name="n2", weight=0.25, path=str(data.root / "n2")),
        ],
    )  # fmt: skip
    return TSEOnlineDataset({**cfg, **overrides}, data.spk2cuts)


def tone_power(audio, speaker):
    """Power of each speaker's tone; a speaker is one frequency."""
    freq = 300 + 400 * int(speaker[3:])
    spec = np.abs(np.fft.rfft(audio)) ** 2 / len(audio) ** 2
    freqs = np.fft.rfftfreq(len(audio), 1 / SR)
    return spec[np.abs(freqs - freq) < 60].sum()


def others(speaker):
    return [f"spk{s}" for s in range(N_SPK) if f"spk{s}" != speaker]


def test_target_and_enrollment_hold_only_the_target_speaker(data):
    ds = make(data, reverb_prob=1.0)
    for i in range(20):
        ex = ds[i]
        assert ex["mixture"].shape == ex["target"].shape == (8 * SR,)
        for key in ("target", "enrollment"):
            audio = ex[key].numpy()
            own = tone_power(audio, ex["speaker"])
            assert own > 1e-6
            assert all(tone_power(audio, o) < 0.02 * own for o in others(ex["speaker"]))


def test_dry_mixture_minus_target_leaves_no_target(data):
    ds = make(data)
    for i in range(20):
        ex = ds[i]
        residual = (ex["mixture"] - ex["target"]).numpy()
        own = tone_power(ex["target"].numpy(), ex["speaker"])
        assert tone_power(residual, ex["speaker"]) < 0.02 * own


def test_reverberant_target_is_the_mixture_component(data):
    ds = make(data, reverb_prob=1.0, target_type="reverberant")
    for i in range(10):
        ex = ds[i]
        residual = (ex["mixture"] - ex["target"]).numpy()
        own = tone_power(ex["target"].numpy(), ex["speaker"])
        assert tone_power(residual, ex["speaker"]) < 0.02 * own


def test_enrollment_shares_no_recording_with_the_mixture(data):
    ds = make(data)
    rng = np.random.RandomState(0)
    ds.sim.rng = rng
    for _ in range(50):
        _, utterances, _, _, _, _, pool = ds._plan(rng)
        used = {u.recording.id for u in utterances}
        assert used.isdisjoint(c.recording.id for cuts in pool for c in cuts)


def test_absent_target_is_zero_and_missing_from_the_mixture(data):
    ds = make(data, absent_prob=1.0)
    for i in range(20):
        ex = ds[i]
        mixture = ex["mixture"].numpy()
        assert not ex["target_present"]
        assert torch.count_nonzero(ex["target"]) == 0
        assert np.abs(mixture).max() > 0
        assert tone_power(mixture, ex["speaker"]) < 0.02 * np.mean(mixture**2)
        assert tone_power(ex["enrollment"].numpy(), ex["speaker"]) > 1e-6


def test_absent_rate(data):
    ds = make(data, absent_prob=0.05)
    n = 2000
    rate = 0
    for i in range(n):
        rng = np.random.RandomState(i)
        ds.sim.rng = rng
        rate += ds._plan(rng)[5] / n
    assert 0.035 < rate < 0.065  # 3 sigma around 0.05


def test_crop_contains_target_speech(data):
    ds = make(data, min_target_speech=1.0)
    rng = np.random.RandomState(0)
    ds.sim.rng = rng
    for _ in range(200):
        _, utts, offsets, start, target, _, _ = ds._plan(rng)
        words = ds._word_intervals(utts, offsets, target)
        inside = np.minimum(words[:, 1], start + 8) - np.maximum(words[:, 0], start)
        assert np.maximum(inside, 0).sum() >= 1.0


def test_snr_is_relative_to_active_speech(data):
    ds = make(data, noise_prob=1.0)
    rng = np.random.RandomState(0)
    active = np.zeros(8 * SR, bool)
    active[: 2 * SR] = True
    speech = np.where(active, 0.1 * np.sin(np.arange(8 * SR) * 0.1), 0)
    snrs = []
    for _ in range(200):
        noisy, _, snr = ds._add_noise(rng, speech, active)
        measured = 10 * np.log10(np.mean(speech[active] ** 2) / np.mean((noisy - speech) ** 2))
        assert measured == pytest.approx(snr, abs=0.01)
        snrs.append(snr)
    assert -5 <= min(snrs) < -4 and 14 < max(snrs) <= 15


def test_target_louder_than_the_mixture_is_scaled_with_it(data, monkeypatch):
    # Interference can cancel the target, so the target may peak above the mixture
    ds = make(data)
    n = 8 * SR
    rendered = np.full(n, 0.5), np.full(n, 1.5), np.ones(n, dtype=bool)
    monkeypatch.setattr(ds, "_render", lambda *args: rendered)
    ex = ds[0]
    assert ex["target"].max().item() == pytest.approx(0.99, abs=1e-3)
    assert ex["mixture"].max().item() == pytest.approx(0.33, abs=1e-3)


def test_source_weights(data):
    ds = make(data, reverb_prob=1.0, noise_prob=1.0)
    rng = np.random.RandomState(0)
    n = 4000
    rirs = Counter(ds.rirs.sample_room(rng)[0] for _ in range(n))
    noises = Counter(ds.noises.sample(rng, 100)[0] for _ in range(n))
    assert rirs["real"] / n == pytest.approx(0.8, abs=0.02)
    assert noises["n1"] / n == pytest.approx(0.75, abs=0.025)


def test_mixture_and_enrollment_are_degraded_independently(data):
    ds = make(data, reverb_prob=0.5, noise_prob=0.5)
    seen = set()
    for i in range(120):
        ex = ds[i]
        seen.add(tuple(bool(ex[k]) for k in ("mix_rir", "mix_noise", "enroll_rir", "enroll_noise")))
    assert len(seen) == 16


def test_speakers_share_a_room_and_rirs_start_at_the_direct_path(data):
    bank = RIRBank([dict(name="r", weight=1, path=str(data.root / "rirs"))], SR)
    assert sorted(len(r) for r in bank.rooms[0]) == [6, 6]
    _, rirs = bank.sample_rirs(np.random.RandomState(0), 4)
    assert len(rirs) == 4
    assert all(np.argmax(np.abs(r)) == 0 for r in rirs)


def test_noise_is_resampled_and_unit_rms(data):
    bank = NoiseBank([dict(name="n2", weight=1, path=str(data.root / "n2"))], SR)
    _, noise = bank.sample(np.random.RandomState(0), 8 * SR)  # longer than the files
    assert len(noise) == 8 * SR
    assert np.sqrt(np.mean(noise**2)) == pytest.approx(1.0, abs=1e-4)


def test_noise_whose_sound_is_trimmed_away_is_not_used(data, tmp_path):
    # Sound only in the last 0.25 s, which the reader fetches for a crossfade but
    # the output of 2 s leaves out: normalizing the remaining zeros gives NaN.
    late = np.zeros(int(2.5 * SR))
    late[-SR // 4 :] = 0.1
    sf.write(tmp_path / "late.wav", late, SR)
    sf.write(tmp_path / "good.wav", np.random.RandomState(0).randn(4 * SR) * 0.1, SR)
    bank = NoiseBank([dict(name="n", weight=1, path=str(tmp_path))], SR)
    rng = np.random.RandomState(0)
    for _ in range(30):
        _, noise = bank.sample(rng, 2 * SR)
        assert np.sqrt(np.mean(noise**2)) == pytest.approx(1.0, abs=1e-4)


def test_items_do_not_depend_on_workers_and_change_with_the_epoch(data):
    ds = make(data, reverb_prob=0.8, noise_prob=0.8, epoch_size=12)
    reference = [ds[i] for i in range(12)]
    loader = DataLoader(
        ds, batch_size=4, num_workers=3, collate_fn=collate_tse, persistent_workers=True
    )
    state = np.random.get_state()[1].copy()
    for epoch in (0, 1):
        ds.set_epoch(epoch)
        batches = list(loader)
        mixtures = torch.cat([b["mixture"] for b in batches])
        same = torch.equal(mixtures, torch.stack([r["mixture"] for r in reference]))
        assert same == (epoch == 0)
    assert batches[0]["enrollment"].shape == (4, batches[0]["enrollment_len"].max())
    ds[0]
    assert np.array_equal(state, np.random.get_state()[1])  # global RNG untouched


def test_missing_corpus_is_an_error(data):
    with pytest.raises(FileNotFoundError, match="nowhere"):
        make(data, noise_prob=0.8, noise_corpora=[dict(name="x", weight=1, path="/nowhere")])


def test_room_width_is_independent_of_length(monkeypatch, tmp_path):
    dims = []

    class Stop(Exception):
        pass

    def shoebox(room_dim, **kwargs):
        dims.append(room_dim)
        raise Stop

    monkeypatch.setattr(rirsimulator.pyroomacoustics, "ShoeBox", shoebox)
    cfg = SimpleNamespace(
        room_sz=[10, 20], room_width=[10, 20], room_ceiling=[3, 7], rt60=[0.5, 1.0],
        save_anechoic=False, samplerate=SR, use_rand_ism=False, rand_disp=0.0,
    )  # fmt: skip
    np.random.seed(0)
    for _ in range(300):
        with pytest.raises(Stop):
            RIRSimulator(cfg).gen_rirs("room")
    length, width, height = np.array(dims).T
    assert length.min() >= 10 and width.min() >= 10 and width.max() <= 20
    assert height.min() >= 3 and height.max() <= 7
    assert (width < length).mean() == pytest.approx(0.5, abs=0.1)
