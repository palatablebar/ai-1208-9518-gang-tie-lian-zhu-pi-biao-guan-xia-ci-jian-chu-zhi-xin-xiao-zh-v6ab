"""Associative shifted-anchor moment accumulation and parallel merge engine."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from .contracts import ChannelMoments, GradeMomentSummary, MomentError, PairCovariance


def empty_channel_moments(channel: str) -> ChannelMoments:
    return ChannelMoments(
        channel=channel,
        count=0,
        anchor=0.0,
        shifted_mean=0.0,
        m2=0.0,
        m3=0.0,
        m4=0.0,
        min_val=math.inf,
        max_val=-math.inf,
    )


def single_channel_moment(channel: str, value: float) -> ChannelMoments:
    val = float(value)
    if not math.isfinite(val):
        raise MomentError(f"non-finite value for channel {channel}: {value!r}")
    return ChannelMoments(
        channel=channel,
        count=1,
        anchor=val,
        shifted_mean=0.0,
        m2=0.0,
        m3=0.0,
        m4=0.0,
        min_val=val,
        max_val=val,
    )


def merge_channel_moments(left: ChannelMoments, right: ChannelMoments) -> ChannelMoments:
    if left.channel != right.channel:
        raise MomentError(f"cannot merge mismatched channels: {left.channel} vs {right.channel}")
    if left.count == 0:
        return right
    if right.count == 0:
        return left

    n_a = left.count
    n_b = right.count
    n_tot = n_a + n_b

    new_anchor = left.anchor if left.anchor <= right.anchor else right.anchor
    mu_a = (left.anchor - new_anchor) + left.shifted_mean
    mu_b = (right.anchor - new_anchor) + right.shifted_mean
    delta = mu_b - mu_a
    delta2 = delta * delta
    delta3 = delta2 * delta
    delta4 = delta2 * delta2

    new_shifted_mean = (n_a * mu_a + n_b * mu_b) / n_tot
    n_ab = n_a * n_b

    new_m2 = left.m2 + right.m2 + delta2 * (n_ab / n_tot)
    new_m3 = (
        left.m3
        + right.m3
        + delta3 * (n_ab * (n_a - n_b) / (n_tot * n_tot))
        + 3.0 * delta * ((n_a * right.m2 - n_b * left.m2) / n_tot)
    )
    new_m4 = (
        left.m4
        + right.m4
        + delta4 * (n_ab * (n_a * n_a - n_ab + n_b * n_b) / (n_tot * n_tot * n_tot))
        + 6.0 * delta2 * ((n_a * n_a * right.m2 + n_b * n_b * left.m2) / (n_tot * n_tot))
        + 4.0 * delta * ((n_a * right.m3 - n_b * left.m3) / n_tot)
    )

    return ChannelMoments(
        channel=left.channel,
        count=n_tot,
        anchor=new_anchor,
        shifted_mean=new_shifted_mean,
        m2=max(0.0, new_m2),
        m3=new_m3,
        m4=max(0.0, new_m4),
        min_val=min(left.min_val, right.min_val),
        max_val=max(left.max_val, right.max_val),
    )


def single_pair_covariance(channel_a: str, channel_b: str, val_a: float, val_b: float) -> PairCovariance:
    fa = float(val_a)
    fb = float(val_b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        raise MomentError(f"non-finite pair values for ({channel_a}, {channel_b})")
    return PairCovariance(
        channel_a=channel_a,
        channel_b=channel_b,
        count=1,
        anchor_a=fa,
        shifted_mean_a=0.0,
        anchor_b=fb,
        shifted_mean_b=0.0,
        c_ab=0.0,
    )


def merge_pair_covariance(left: PairCovariance, right: PairCovariance) -> PairCovariance:
    if (left.channel_a, left.channel_b) != (right.channel_a, right.channel_b):
        raise MomentError("cannot merge mismatched covariance channel pairs")
    if left.count == 0:
        return right
    if right.count == 0:
        return left

    n_a = left.count
    n_b = right.count
    n_tot = n_a + n_b

    anchor_a = left.anchor_a if left.anchor_a <= right.anchor_a else right.anchor_a
    anchor_b = left.anchor_b if left.anchor_b <= right.anchor_b else right.anchor_b

    mu_a1 = (left.anchor_a - anchor_a) + left.shifted_mean_a
    mu_a2 = (right.anchor_a - anchor_a) + right.shifted_mean_a
    mu_b1 = (left.anchor_b - anchor_b) + left.shifted_mean_b
    mu_b2 = (right.anchor_b - anchor_b) + right.shifted_mean_b

    delta_a = mu_a2 - mu_a1
    delta_b = mu_b2 - mu_b1
    new_mean_a = (n_a * mu_a1 + n_b * mu_a2) / n_tot
    new_mean_b = (n_a * mu_b1 + n_b * mu_b2) / n_tot
    new_c_ab = left.c_ab + right.c_ab + delta_a * delta_b * ((n_a * n_b) / n_tot)

    return PairCovariance(
        channel_a=left.channel_a,
        channel_b=left.channel_b,
        count=n_tot,
        anchor_a=anchor_a,
        shifted_mean_a=new_mean_a,
        anchor_b=anchor_b,
        shifted_mean_b=new_mean_b,
        c_ab=new_c_ab,
    )


def merge_grade_summaries(left: GradeMomentSummary, right: GradeMomentSummary) -> GradeMomentSummary:
    if left.grade_code != right.grade_code:
        raise MomentError(f"cannot merge mismatched grades: {left.grade_code} vs {right.grade_code}")
    merged_channels: dict[str, ChannelMoments] = {}
    all_channels = sorted(set(left.channels) | set(right.channels))
    for ch in all_channels:
        a = left.channels.get(ch)
        b = right.channels.get(ch)
        if a is not None and b is not None:
            merged_channels[ch] = merge_channel_moments(a, b)
        elif a is not None:
            merged_channels[ch] = a
        elif b is not None:
            merged_channels[ch] = b

    merged_covs: dict[tuple[str, str], PairCovariance] = {}
    all_pairs = sorted(set(left.covariances) | set(right.covariances))
    for pair in all_pairs:
        ca = left.covariances.get(pair)
        cb = right.covariances.get(pair)
        if ca is not None and cb is not None:
            merged_covs[pair] = merge_pair_covariance(ca, cb)
        elif ca is not None:
            merged_covs[pair] = ca
        elif cb is not None:
            merged_covs[pair] = cb

    return GradeMomentSummary(
        grade_code=left.grade_code,
        record_count=left.record_count + right.record_count,
        channels=merged_channels,
        covariances=merged_covs,
    )


class OrderFreeMomentEngine:
    """Computes permutation-invariant and split-invariant statistics per steel grade."""

    def __init__(self, tracked_pairs: Sequence[tuple[str, str]] | None = None) -> None:
        default_pairs = (
            ("crack_depth_mm", "crack_length_mm"),
            ("slab_temp_c", "scale_thickness_um"),
            ("illumination_lux", "crack_depth_mm"),
        )
        raw_pairs = tracked_pairs if tracked_pairs is not None else default_pairs
        self._tracked_pairs = tuple(sorted((min(a, b), max(a, b)) for a, b in raw_pairs if a != b))

    def _pairwise_reduce_channel(self, items: list[ChannelMoments]) -> ChannelMoments:
        layer = items
        while len(layer) > 1:
            nxt: list[ChannelMoments] = []
            for idx in range(0, len(layer), 2):
                if idx + 1 < len(layer):
                    nxt.append(merge_channel_moments(layer[idx], layer[idx + 1]))
                else:
                    nxt.append(layer[idx])
            layer = nxt
        return layer[0]

    def _pairwise_reduce_cov(self, items: list[PairCovariance]) -> PairCovariance:
        layer = items
        while len(layer) > 1:
            nxt: list[PairCovariance] = []
            for idx in range(0, len(layer), 2):
                if idx + 1 < len(layer):
                    nxt.append(merge_pair_covariance(layer[idx], layer[idx + 1]))
                else:
                    nxt.append(layer[idx])
            layer = nxt
        return layer[0]

    def summarize_channel(self, channel: str, values: Iterable[float]) -> ChannelMoments:
        ordered = sorted(float(v) for v in values)
        if not ordered:
            return empty_channel_moments(channel)
        singles = [single_channel_moment(channel, v) for v in ordered]
        return self._pairwise_reduce_channel(singles)

    def summarize_records(
        self,
        grade_code: str,
        observed_rows: Iterable[Mapping[str, float]],
    ) -> GradeMomentSummary:
        rows = list(observed_rows)
        if not rows:
            return GradeMomentSummary(grade_code=grade_code, record_count=0)

        per_channel_vals: dict[str, list[float]] = {}
        per_pair_vals: dict[tuple[str, str], list[tuple[float, float]]] = {}

        for row in rows:
            for ch, val in row.items():
                if val is not None and math.isfinite(float(val)):
                    per_channel_vals.setdefault(ch, []).append(float(val))
            for ch_a, ch_b in self._tracked_pairs:
                if ch_a in row and ch_b in row:
                    va, vb = row[ch_a], row[ch_b]
                    if va is not None and vb is not None and math.isfinite(float(va)) and math.isfinite(float(vb)):
                        per_pair_vals.setdefault((ch_a, ch_b), []).append((float(va), float(vb)))

        channels: dict[str, ChannelMoments] = {}
        for ch, vals in sorted(per_channel_vals.items()):
            channels[ch] = self.summarize_channel(ch, vals)

        covariances: dict[tuple[str, str], PairCovariance] = {}
        for pair, pairs_data in sorted(per_pair_vals.items()):
            pairs_data.sort()
            singles = [single_pair_covariance(pair[0], pair[1], a, b) for a, b in pairs_data]
            covariances[pair] = self._pairwise_reduce_cov(singles)

        return GradeMomentSummary(
            grade_code=grade_code,
            record_count=len(rows),
            channels=channels,
            covariances=covariances,
        )

    def merge_chunks(self, summaries: Sequence[GradeMomentSummary]) -> GradeMomentSummary:
        if not summaries:
            raise MomentError("summaries sequence must be non-empty")
        layer = list(summaries)
        while len(layer) > 1:
            nxt: list[GradeMomentSummary] = []
            for idx in range(0, len(layer), 2):
                if idx + 1 < len(layer):
                    nxt.append(merge_grade_summaries(layer[idx], layer[idx + 1]))
                else:
                    nxt.append(layer[idx])
            layer = nxt
        return layer[0]
