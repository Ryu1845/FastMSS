# Copyright 2024-2026 Samuele Cornell and FastMSS contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""On-the-fly target speaker extraction (TSE) data from simulated conversations.

Every item is a fresh (mixture, target, enrollment) triplet. The conversation is
planned with the stock FastMSS turn-taking model, a crop is chosen around the
target speaker's words, and only the utterances that reach into that crop are
loaded and rendered. Nothing is written to disk.

The defaults follow arXiv:2612.20747 and arXiv:2607.09043 where those give a
value; ``recipes/tse/merl.yaml`` marks the values that they leave open.
"""

import glob
import json
import logging
import os
import re
from collections import defaultdict
from functools import lru_cache
from math import ceil, gcd
from types import SimpleNamespace

import lhotse
import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf
from scipy.signal import fftconvolve, resample_poly
from torch.utils.data import Dataset, default_collate
from torch.nn.utils.rnn import pad_sequence

from .simulator import ConversationalMeetingSimulator
from .utils import concatenate_audio_with_crossfade

logger = logging.getLogger(__name__)

AUDIO_EXTS = (".wav", ".flac")
MAX_TRIES = 100


def list_audio(path, exclude=None):
    """Audio files under a folder, or listed one per line in a .txt file."""
    if path is None or not os.path.exists(path):
        raise FileNotFoundError(f"Audio folder or file list not found: {path}")
    if os.path.isdir(path):
        files = [
            f
            for f in glob.glob(os.path.join(path, "**", "*"), recursive=True)
            if f.lower().endswith(AUDIO_EXTS)
        ]
    else:
        with open(path) as f:
            files = [line.strip() for line in f if line.strip()]
    if exclude:
        pattern = re.compile(exclude)
        files = [f for f in files if not pattern.search(f)]
    if not files:
        raise FileNotFoundError(f"No audio files left in {path} (exclude={exclude})")
    return sorted(files)


def resample(audio, orig_sr, target_sr):
    if orig_sr == target_sr:
        return audio
    div = gcd(int(orig_sr), int(target_sr))
    return resample_poly(audio, target_sr // div, orig_sr // div, axis=0)


def _normalized(weights, names):
    weights = np.asarray(weights, dtype=float)
    if len(weights) == 0 or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError(f"Invalid sampling weights {weights.tolist()} for {names}")
    return weights / weights.sum()


@lru_cache(maxsize=256)
def _load_rir(path, samplerate):
    """RIR as (samples, channels)."""
    rir, fs = sf.read(path, dtype="float32", always_2d=True)
    return resample(rir, fs, samplerate)


class RIRBank:
    """Room impulse responses drawn from several sources with fixed weights.

    A source is a list of rooms and a room is a list of files. Rooms are drawn in
    proportion to their number of files, which amounts to drawing files uniformly
    within a source while keeping all speakers of a mixture in one room.
    """

    def __init__(self, sources, samplerate):
        self.samplerate = samplerate
        self.names = [s["name"] for s in sources]
        self.probs = _normalized([s["weight"] for s in sources], self.names)
        self.rooms = [self._load_rooms(s) for s in sources]
        self.room_probs = [
            _normalized([len(r) for r in rooms], name)
            for rooms, name in zip(self.rooms, self.names)
        ]

    @staticmethod
    def _load_rooms(source):
        path = source["path"]
        if path is not None and str(path).endswith(".json"):
            # all_rooms.json, as written by stage 3 of recipes/sim.py
            with open(path) as f:
                return [room for room in json.load(f) if room]
        rooms = defaultdict(list)
        for f in list_audio(path, source.get("exclude")):
            rooms[os.path.dirname(f)].append(f)
        return list(rooms.values())

    def sample_room(self, rng):
        src = rng.choice(len(self.names), p=self.probs)
        room = rng.choice(len(self.rooms[src]), p=self.room_probs[src])
        # The channel draw is shared so that all speakers hit the same microphone.
        return self.names[src], self.rooms[src][room], rng.random()

    def sample_rirs(self, rng, n):
        """n RIRs from one room, each starting at its direct path."""
        name, files, channel = self.sample_room(rng)
        picks = rng.choice(len(files), n, replace=len(files) < n)
        rirs = []
        for i in picks:
            rir = _load_rir(files[i], self.samplerate)
            rir = rir[:, int(channel * rir.shape[1])]
            rirs.append(rir[np.argmax(np.abs(rir)) :])
        return name, rirs


class NoiseBank:
    """Background noise drawn from several corpora with fixed weights."""

    def __init__(self, corpora, samplerate, crossfade=0.5):
        self.samplerate = samplerate
        self.crossfade = int(crossfade * samplerate)
        self.names = [c["name"] for c in corpora]
        self.probs = _normalized([c["weight"] for c in corpora], self.names)
        self.files = [list_audio(c["path"], c.get("exclude")) for c in corpora]

    def _read(self, rng, path, n):
        """Up to n samples at the target rate from a random position and channel."""
        info = sf.info(path)
        n_native = ceil(n * info.samplerate / self.samplerate)
        start = rng.randint(0, max(info.frames - n_native, 0) + 1)
        audio, fs = sf.read(
            path, start=start, frames=n_native, dtype="float32", always_2d=True
        )
        audio = audio[:, rng.randint(audio.shape[1])]
        return resample(audio, fs, self.samplerate)[:n]

    def sample(self, rng, n):
        """Unit-RMS noise of n samples, from a single corpus."""
        corpus = rng.choice(len(self.names), p=self.probs)
        files = self.files[corpus]
        segments, total, failures = [], 0, 0
        while total < n:
            path = files[rng.randint(len(files))]
            seg = self._read(rng, path, n - total + self.crossfade)
            # Only what the output will hold, so that silence is judged on that
            seg = seg[: n - total + min(self.crossfade, len(seg) // 4, total)]
            rms = np.sqrt(np.mean(seg**2)) if len(seg) else 0.0
            if rms < 1e-5:  # digital silence: scaling it up would give garbage
                failures += 1
                if failures >= MAX_TRIES:
                    raise RuntimeError(f"{self.names[corpus]}: only silent noise found")
                continue
            segments.append(seg / rms)
            # What the crossfade in concatenate_audio_with_crossfade consumes
            overlap = min(self.crossfade, len(seg) // 4, total)
            total += len(seg) - overlap
        noise = concatenate_audio_with_crossfade(segments, self.crossfade)[:n]
        return self.names[corpus], noise / np.sqrt(np.mean(noise**2))


def active_power(audio, active):
    """Mean power over the samples flagged as speech."""
    return float(np.mean(audio[active] ** 2)) if np.any(active) else 0.0


class TSEOnlineDataset(Dataset):
    """Map-style dataset of simulated TSE examples, generated on access.

    Item ``i`` depends only on ``(seed, epoch, i)``, so results do not change with
    the number of workers, and DistributedSampler works as usual. Call
    ``set_epoch`` before each epoch; it also reaches persistent workers.

    Args:
        cfg: mapping or OmegaConf config, see recipes/tse/merl.yaml.
        spk2cuts: {speaker: [MonoCut, ...]}, with one supervision per cut and word
            alignments relative to the cut, as _build_spk2cuts in recipes/sim.py
            returns from the stage 1 cutset.
    """

    def __init__(self, cfg, spk2cuts):
        if OmegaConf.is_config(cfg):
            cfg = OmegaConf.to_container(cfg, resolve=True)
        self.cfg = cfg = SimpleNamespace(**dict(cfg))
        for option in ("speed_perturb", "use_fir"):
            if getattr(cfg, option, False):
                raise ValueError(f"{option} is not supported by TSEOnlineDataset")
        if cfg.target_type not in ("early", "reverberant"):
            raise ValueError(f"Unknown target_type: {cfg.target_type}")

        self.sr = cfg.samplerate
        self.sim = ConversationalMeetingSimulator(cfg, None, spk2cuts)
        self.speakers = self.sim.speakers
        self.rirs = RIRBank(cfg.rir_sources, self.sr) if cfg.reverb_prob > 0 else None
        self.noises = NoiseBank(cfg.noise_corpora, self.sr) if cfg.noise_prob > 0 else None
        # Shared memory, so that persistent workers see set_epoch too.
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

        if len(self.speakers) <= cfg.min_max_spk[1]:
            raise ValueError(
                f"{len(self.speakers)} speakers are too few for meetings of up to "
                f"{cfg.min_max_spk[1]} plus one absent speaker"
            )

    def __len__(self):
        return self.cfg.epoch_size

    def set_epoch(self, epoch):
        self._epoch.fill_(epoch)

    # -- planning ---------------------------------------------------------

    def _enrollment_pool(self, speaker, used_recordings):
        """The speaker's cuts per unused recording, in temporal order."""
        pool = defaultdict(list)
        for cut in self.sim.spk2cuts[speaker]:
            if cut.recording.id not in used_recordings:
                pool[cut.recording.id].append(cut)
        duration = sum(c.duration for cuts in pool.values() for c in cuts)
        if duration < self.cfg.enroll_dur[0]:
            return None
        return [sorted(cuts, key=lambda c: c.start) for cuts in pool.values()]

    @staticmethod
    def _word_intervals(utterances, offsets, speaker):
        """(start, end) of each of the speaker's words, in meeting time."""
        words = [
            (offset + w.start, offset + w.start + w.duration)
            for cut, offset in zip(utterances, offsets)
            if cut.supervisions[0].speaker == speaker
            for w in cut.supervisions[0].alignment["word"]
            if w.symbol.strip()
        ]
        return np.array(words, dtype=float).reshape(-1, 2)

    def _sample_crop(self, rng, words, meeting_end):
        """Start of a crop with at least min_target_speech seconds of these words."""
        cfg = self.cfg
        durations = words[:, 1] - words[:, 0]
        if durations.sum() < cfg.min_target_speech:
            return None
        last_start = max(meeting_end - cfg.crop_dur, 0.0)
        for _ in range(10):
            w_start, w_end = words[rng.choice(len(words), p=durations / durations.sum())]
            low = np.clip(w_end - cfg.crop_dur, 0.0, last_start)
            start = rng.uniform(low, np.clip(w_start, low, last_start))
            inside = np.minimum(words[:, 1], start + cfg.crop_dur) - np.maximum(
                words[:, 0], start
            )
            if np.maximum(inside, 0).sum() >= cfg.min_target_speech:
                return start
        return None

    def _plan(self, rng):
        """Conversation, crop, target and enrollment pool for one example."""
        cfg = self.cfg
        # Decided once: redrawing it on a retry would skew the proportion.
        absent = rng.random() < cfg.absent_prob
        for _ in range(MAX_TRIES):
            n_spk = rng.randint(cfg.min_max_spk[0], cfg.min_max_spk[1] + 1)
            picks = rng.choice(len(self.speakers), n_spk + 1, replace=False)
            *meeting_spk, outsider = [self.speakers[i] for i in picks]
            utterances, offsets, _, _ = self.sim.plan_meeting(meeting_spk)
            end = max(o + u.duration for u, o in zip(utterances, offsets))

            # The crop is always built around a speaker of the meeting, also when
            # the target is absent, so the mixture does not give the label away.
            anchor = meeting_spk[rng.randint(n_spk)]
            words = self._word_intervals(utterances, offsets, anchor)
            start = self._sample_crop(rng, words, end)
            if start is None:
                continue
            target = outsider if absent else anchor
            used = {u.recording.id for u in utterances}
            pool = self._enrollment_pool(target, used)
            if pool is None:
                continue
            return meeting_spk, utterances, offsets, start, target, absent, pool
        raise RuntimeError(
            f"No valid example in {MAX_TRIES} conversations. Speakers may have too "
            "little speech outside the conversation for enroll_dur, or utterances "
            "too short for min_target_speech."
        )

    # -- rendering --------------------------------------------------------

    def _load(self, cut):
        if cut.sampling_rate != self.sr:
            cut = cut.resample(self.sr)
        audio = cut.load_audio()[0]
        return audio - np.mean(audio)

    def _render(self, rng, utterances, offsets, start, rirs, target):
        """Reverberant mixture, target and speech activity inside the crop."""
        n = int(round(self.cfg.crop_dur * self.sr))
        begin = int(start * self.sr)
        mixture, target_audio = np.zeros(n), np.zeros(n)
        active = np.zeros(n, dtype=bool)
        n_early = max(int(self.cfg.early_ms * 1e-3 * self.sr), 1)

        def add(out, audio, pos):
            lo, hi = max(pos, 0), min(pos + len(audio), n)
            if lo < hi:
                out[lo:hi] += audio[lo - pos : hi - pos]

        # Drawn for every utterance, rendered or not, as in gen_audio.
        levels = self.sim.sample_speech_levels(len(utterances))
        for cut, offset, level in zip(utterances, offsets, levels):
            speaker = cut.supervisions[0].speaker
            rir = None if rirs is None else rirs[speaker]
            pos = int(offset * self.sr) - begin
            tail = 0 if rir is None else len(rir)
            if pos >= n or pos + ceil(cut.duration * self.sr) + tail <= 0:
                continue
            dry = self._load(cut)
            wet = dry if rir is None else fftconvolve(dry, rir)
            wet, gain = self.sim.normalize_to(wet, level)
            add(mixture, wet, pos)
            active[max(pos, 0) : max(pos + len(dry), 0)] = True
            if speaker == target:
                if rir is None or self.cfg.target_type == "reverberant":
                    add(target_audio, wet, pos)
                else:
                    add(target_audio, gain * fftconvolve(dry, rir[:n_early]), pos)
        return mixture, target_audio, active

    def _add_noise(self, rng, audio, active):
        """Adds noise with probability noise_prob; returns (audio, corpus, snr)."""
        power = active_power(audio, active)
        if self.noises is None or rng.random() >= self.cfg.noise_prob or power == 0:
            return audio, "", float("inf")
        snr = rng.uniform(*self.cfg.snr_range)
        corpus, noise = self.noises.sample(rng, len(audio))
        return audio + noise * np.sqrt(power / 10 ** (snr / 10)), corpus, snr

    def _sample_rirs(self, rng, n):
        if self.rirs is None or rng.random() >= self.cfg.reverb_prob:
            return "", None
        return self.rirs.sample_rirs(rng, n)

    def _render_enrollment(self, rng, pool):
        """Enrollment with its own reverberation, noise and level."""
        n = int(rng.uniform(*self.cfg.enroll_dur) * self.sr)
        segments, total = [], 0
        for i in rng.permutation(len(pool)):
            # Consecutive pieces of one recording, so pauses stay natural
            for cut in pool[i]:
                segments.append(self._load(cut))
                total += len(segments[-1])
            if total >= n:
                break
        audio = concatenate_audio_with_crossfade(segments, int(0.01 * self.sr))
        cursor = rng.randint(0, max(len(audio) - n, 0) + 1)
        audio = audio[cursor : cursor + n]

        rir_name, rirs = self._sample_rirs(rng, 1)
        if rirs is not None:
            audio = fftconvolve(audio, rirs[0])[: len(audio)]
        audio, _ = self.sim.normalize_to(audio, rng.uniform(*self.cfg.base_gain))
        audio, corpus, snr = self._add_noise(rng, audio, np.ones(len(audio), bool))
        return audio * self._headroom(audio), rir_name, corpus, snr

    @staticmethod
    def _headroom(audio):
        return min(1.0, 0.99 / (np.max(np.abs(audio)) + 1e-8))

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        seed = np.random.SeedSequence([self.cfg.seed, int(self._epoch), int(index)])
        rng = np.random.RandomState(np.random.MT19937(seed))
        self.sim.rng = rng

        speakers, utterances, offsets, start, target, absent, pool = self._plan(rng)
        mix_rir, rirs = self._sample_rirs(rng, len(speakers))
        if rirs is not None:
            rirs = dict(zip(speakers, rirs))
        # An absent target matches no utterance, which leaves its signal at zero.
        mixture, target_audio, active = self._render(
            rng, utterances, offsets, start, rirs, target
        )
        mixture, mix_noise, mix_snr = self._add_noise(rng, mixture, active)
        gain = min(self._headroom(mixture), self._headroom(target_audio))
        enrollment, enr_rir, enr_noise, enr_snr = self._render_enrollment(rng, pool)

        return {
            "mixture": torch.from_numpy((mixture * gain).astype(np.float32)),
            "target": torch.from_numpy((target_audio * gain).astype(np.float32)),
            "enrollment": torch.from_numpy(enrollment.astype(np.float32)),
            "target_present": not absent,
            "speaker": target,
            "n_speakers": len(speakers),
            "mix_rir": mix_rir,
            "mix_noise": mix_noise,
            "mix_snr": float(mix_snr),
            "enroll_rir": enr_rir,
            "enroll_noise": enr_noise,
            "enroll_snr": float(enr_snr),
        }


def collate_tse(batch):
    """Stacks a batch; enrollments are zero-padded and come with their lengths."""
    enrollments = [b["enrollment"] for b in batch]
    out = default_collate(
        [{k: v for k, v in b.items() if k != "enrollment"} for b in batch]
    )
    out["enrollment"] = pad_sequence(enrollments, batch_first=True)
    out["enrollment_len"] = torch.tensor([len(e) for e in enrollments])
    return out


def build_tse_dataset(cfg):
    """TSEOnlineDataset from a config, with the cutsets of sim.py's stage 1."""
    from .recipes.sim import _build_spk2cuts

    paths = [cfg.cuts] if isinstance(cfg.cuts, str) else cfg.cuts
    cuts = (cut for path in paths for cut in lhotse.load_manifest_lazy(path))
    return TSEOnlineDataset(cfg, _build_spk2cuts(cfg, cuts))
