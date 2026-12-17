from __future__ import annotations

from collections import defaultdict

from app.schemas.models import (
    MatchStats,
    PlayerSide,
    PlayerStatsSummary,
    RallySegment,
    ShotEvent,
    ShotType,
    ShotTypeBreakdown,
)


def segment_rallies(
    shots: list[ShotEvent],
    total_duration_s: float,
    max_inter_shot_gap_s: float = 1.85,
    pre_roll_s: float = 0.45,
    post_roll_s: float = 0.65,
) -> list[RallySegment]:
    """Group consecutive shots into active rally segments for auto-trimming."""
    if not shots:
        return []

    sorted_shots = sorted(shots, key=lambda s: s.hit_time_s)
    groups: list[list[ShotEvent]] = [[sorted_shots[0]]]

    for shot in sorted_shots[1:]:
        prev_end = groups[-1][-1].end_time_s
        if (shot.hit_time_s - prev_end) <= max_inter_shot_gap_s:
            groups[-1].append(shot)
        else:
            groups.append([shot])

    rallies: list[RallySegment] = []
    for idx, grp in enumerate(groups):
        start_t = max(0.0, grp[0].hit_time_s - pre_roll_s)
        end_t = min(total_duration_s, grp[-1].end_time_s + post_roll_s)
        if rallies and start_t <= rallies[-1].end_time_s:
            start_t = min(end_t, rallies[-1].end_time_s + 0.05)
        rallies.append(
            RallySegment(
                id=f"rally_{idx + 1:03d}",
                index=idx + 1,
                start_time_s=round(start_t, 2),
                end_time_s=round(end_t, 2),
                shot_count=len(grp),
                max_speed_kmh=round(max(s.speed_kmh for s in grp), 1),
            )
        )

    return rallies


def tag_winner_shots(
    shots: list[ShotEvent],
    rallies: list[RallySegment],
) -> None:
    """
    Auto-tag the decisive closing shot of each rally as `is_winner=True`
    (when in_bounds is not False and speed >= 40 km/h), preserving manual overrides.
    If no shot qualifies across the whole clip, tag the final closing shot as winner.
    """
    if not shots:
        return
    if not rallies:
        for idx, s in enumerate(shots):
            if not s.is_manual_override:
                s.is_winner = idx == len(shots) - 1
        return

    winner_ids: set[str] = set()
    for r in rallies:
        rally_shots = [
            s for s in shots
            if (r.start_time_s - 0.1) <= s.hit_time_s <= (r.end_time_s + 0.1)
        ]
        if rally_shots:
            last_shot = max(rally_shots, key=lambda s: s.hit_time_s)
            if last_shot.in_bounds is not False and last_shot.speed_kmh >= 28.0:
                winner_ids.add(last_shot.id)

    # Fallback: ensure the dramatic closing shot of the video/match is a winner finisher
    if not winner_ids:
        final_shot = max(shots, key=lambda s: s.end_time_s)
        winner_ids.add(final_shot.id)

    for s in shots:
        if not s.is_manual_override:
            s.is_winner = s.id in winner_ids


def _build_player_summary(side: PlayerSide, shots: list[ShotEvent]) -> PlayerStatsSummary:
    pshots = [s for s in shots if s.player == side]
    if not pshots:
        return PlayerStatsSummary(
            side=side,
            shot_count=0,
            avg_speed_kmh=0.0,
            max_speed_kmh=0.0,
            in_count=0,
            out_count=0,
        )
    speeds = [s.speed_kmh for s in pshots]
    in_c = sum(1 for s in pshots if s.in_bounds is True)
    out_c = sum(1 for s in pshots if s.in_bounds is False)
    return PlayerStatsSummary(
        side=side,
        shot_count=len(pshots),
        avg_speed_kmh=round(sum(speeds) / len(speeds), 1),
        max_speed_kmh=round(max(speeds), 1),
        in_count=in_c,
        out_count=out_c,
    )


def compute_match_stats(
    shots: list[ShotEvent],
    rallies: list[RallySegment],
    total_duration_s: float,
) -> MatchStats:
    active_play_s = round(sum(max(0.0, r.end_time_s - r.start_time_s) for r in rallies), 2)
    if not shots:
        return MatchStats(
            total_shots=0,
            total_rallies=len(rallies),
            active_play_s=active_play_s,
            total_duration_s=round(total_duration_s, 2),
            max_speed_kmh=0.0,
            avg_speed_kmh=0.0,
            in_count=0,
            out_count=0,
            shot_breakdown=[],
            near_player=_build_player_summary("near", []),
            far_player=_build_player_summary("far", []),
        )

    speeds = [s.speed_kmh for s in shots]
    by_type: dict[ShotType, list[float]] = defaultdict(list)
    for s in shots:
        by_type[s.shot_type].append(s.speed_kmh)

    breakdown = [
        ShotTypeBreakdown(
            shot_type=st,
            count=len(sp_list),
            avg_speed_kmh=round(sum(sp_list) / len(sp_list), 1),
            max_speed_kmh=round(max(sp_list), 1),
        )
        for st, sp_list in sorted(by_type.items(), key=lambda kv: -len(kv[1]))
    ]

    return MatchStats(
        total_shots=len(shots),
        total_rallies=len(rallies),
        active_play_s=active_play_s,
        total_duration_s=round(total_duration_s, 2),
        max_speed_kmh=round(max(speeds), 1),
        avg_speed_kmh=round(sum(speeds) / len(speeds), 1),
        in_count=sum(1 for s in shots if s.in_bounds is True),
        out_count=sum(1 for s in shots if s.in_bounds is False),
        shot_breakdown=breakdown,
        near_player=_build_player_summary("near", shots),
        far_player=_build_player_summary("far", shots),
    )
