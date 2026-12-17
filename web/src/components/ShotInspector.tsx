"use client";

import React, { useEffect, useMemo, useState } from "react";
import { Calculator, Crosshair, Plus, Save, Trash2, Trophy } from "lucide-react";
import { SHOT_COLORS, SHOT_LABELS, computeShotPhysicsBreakdown } from "@/lib/courtMath";
import type { PlayerSide, ShotEvent, ShotType, SpinType } from "@/lib/types";

interface ShotInspectorProps {
  shots: ShotEvent[];
  selectedShot: ShotEvent | null;
  currentFrame: number;
  fps: number;
  ballPinMode: boolean;
  onSelectShot: (shot: ShotEvent) => void;
  onToggleBallPinMode: () => void;
  onUpdateShot: (
    shotId: string,
    patch: {
      shot_type?: ShotType;
      speed_kmh?: number;
      player?: PlayerSide;
      spin?: SpinType;
      in_bounds?: boolean;
      is_winner?: boolean;
    }
  ) => Promise<void>;
  onCreateShot: (payload: {
    hit_frame: number;
    end_frame: number;
    player: PlayerSide;
    shot_type: ShotType;
    spin: SpinType;
    speed_kmh: number;
    in_bounds: boolean;
    is_winner?: boolean;
  }) => Promise<void>;
  onDeleteShot: (shotId: string) => Promise<void>;
  onPlayWinner3D?: (shot: ShotEvent) => void;
}

const SHOT_TYPES: ShotType[] = [
  "serve",
  "forehand",
  "backhand",
  "volley",
  "overhead",
  "slice",
  "unknown",
];

const SPIN_TYPES: SpinType[] = ["topspin", "flat", "slice", "kick", "unknown"];

export function ShotInspector({
  shots,
  selectedShot,
  currentFrame,
  fps,
  ballPinMode,
  onSelectShot,
  onToggleBallPinMode,
  onUpdateShot,
  onCreateShot,
  onDeleteShot,
  onPlayWinner3D,
}: ShotInspectorProps) {
  const [shotType, setShotType] = useState<ShotType>("forehand");
  const [speedKmh, setSpeedKmh] = useState<string>("115");
  const [player, setPlayer] = useState<PlayerSide>("near");
  const [spin, setSpin] = useState<SpinType>("topspin");
  const [inBounds, setInBounds] = useState<boolean>(true);
  const [isWinner, setIsWinner] = useState<boolean>(false);
  const [saving, setSaving] = useState(false);

  const physicsInfo = useMemo(
    () => (selectedShot ? computeShotPhysicsBreakdown(selectedShot) : null),
    [selectedShot]
  );

  useEffect(() => {
    if (selectedShot) {
      setShotType(selectedShot.shot_type);
      setSpeedKmh(String(selectedShot.speed_kmh));
      setPlayer(selectedShot.player);
      setSpin(selectedShot.spin);
      setInBounds(selectedShot.in_bounds !== false);
      setIsWinner(Boolean(selectedShot.is_winner));
    }
  }, [selectedShot]);

  const handleSave = async () => {
    if (!selectedShot) return;
    setSaving(true);
    try {
      await onUpdateShot(selectedShot.id, {
        shot_type: shotType,
        speed_kmh: Math.max(10, Math.min(280, Number(speedKmh) || selectedShot.speed_kmh)),
        player,
        spin,
        in_bounds: inBounds,
        is_winner: isWinner,
      });
    } finally {
      setSaving(false);
    }
  };

  const handleAddAtCurrentFrame = async () => {
    setSaving(true);
    try {
      const span = Math.max(12, Math.round(fps * 0.9));
      await onCreateShot({
        hit_frame: currentFrame,
        end_frame: currentFrame + span,
        player: "near",
        shot_type: "forehand",
        spin: "topspin",
        speed_kmh: 112,
        in_bounds: true,
      });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="flex h-full flex-col gap-3 rounded-xl border border-slate-800 bg-[#0b1322] p-3.5">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
          Shot Log & Override ({shots.length})
        </h3>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleBallPinMode}
            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-semibold transition ${
              ballPinMode
                ? "border-lime-400 bg-lime-400/20 text-lime-300"
                : "border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
          >
            <Crosshair className="h-3 w-3" />
            Pin Ball
          </button>
          <button
            type="button"
            disabled={saving}
            onClick={handleAddAtCurrentFrame}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] font-semibold text-slate-200 hover:bg-slate-800 disabled:opacity-50"
          >
            <Plus className="h-3 w-3" />
            Add @ f#{currentFrame}
          </button>
        </div>
      </div>

      {/* Scrollable Shot List */}
      <div className="max-h-56 space-y-1.5 overflow-y-auto pr-1">
        {shots.length === 0 ? (
          <p className="rounded-lg border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
            No shots detected yet. Use Calibration or Add Shot to populate.
          </p>
        ) : (
          shots.map((s) => {
            const col = SHOT_COLORS[s.shot_type] || "#94a3b8";
            const isSel = selectedShot?.id === s.id;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => onSelectShot(s)}
                className={`flex w-full items-center justify-between rounded-lg border px-2.5 py-2 text-left transition ${
                  isSel
                    ? "border-lime-400/70 bg-slate-800/90"
                    : "border-slate-800/80 bg-slate-950/60 hover:bg-slate-900"
                }`}
              >
                <div className="flex items-center gap-2.5">
                  <span
                    className="h-6 w-1.5 rounded-full"
                    style={{ backgroundColor: col }}
                  />
                  <div>
                    <div className="flex items-center gap-1.5 text-xs font-bold text-slate-100">
                      <span>#{s.index}</span>
                      <span style={{ color: col }}>
                        {SHOT_LABELS[s.shot_type]}
                      </span>
                      <span className="text-[10px] font-medium uppercase text-slate-400">
                        ({s.player})
                      </span>
                      {s.is_winner && (
                        <span className="inline-flex items-center gap-0.5 rounded bg-amber-400/20 px-1.5 py-0.5 text-[9px] font-extrabold text-amber-300">
                          <Trophy className="h-2.5 w-2.5" /> WIN
                        </span>
                      )}
                      {s.is_manual_override && (
                        <span className="rounded bg-slate-700 px-1 py-0.5 text-[9px] text-slate-300">
                          EDITED
                        </span>
                      )}
                    </div>
                    <div className="text-[10px] text-slate-400 tabular-nums">
                      {s.hit_time_s.toFixed(2)}s • Peak {s.peak_height_m.toFixed(2)}m
                      {s.net_clearance_m != null
                        ? ` • Net ${s.net_clearance_m >= 0 ? "+" : ""}${s.net_clearance_m.toFixed(2)}m`
                        : ""}
                    </div>
                  </div>
                </div>
                <div className="text-right tabular-nums">
                  <div className="text-sm font-black text-lime-300">
                    {s.speed_kmh.toFixed(0)} <span className="text-[10px] font-semibold">km/h</span>
                  </div>
                  {s.in_bounds != null && (
                    <span
                      className={`text-[10px] font-bold ${
                        s.in_bounds ? "text-emerald-400" : "text-rose-400"
                      }`}
                    >
                      {s.in_bounds ? "IN" : "OUT"}
                    </span>
                  )}
                </div>
              </button>
            );
          })
        )}
      </div>

      {/* Inline Editor for Selected Shot */}
      {selectedShot && (
        <div className="space-y-2.5 rounded-lg border border-slate-800 bg-slate-950/80 p-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-bold uppercase tracking-wider text-slate-300">
              Edit Shot #{selectedShot.index}
            </span>
            <button
              type="button"
              disabled={saving}
              onClick={() => onDeleteShot(selectedShot.id)}
              className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] text-rose-400 hover:bg-rose-950/60"
            >
              <Trash2 className="h-3 w-3" /> Delete
            </button>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs">
            <label className="space-y-1">
              <span className="text-[10px] uppercase text-slate-400">Shot Type</span>
              <select
                value={shotType}
                onChange={(e) => setShotType(e.target.value as ShotType)}
                className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
              >
                {SHOT_TYPES.map((t) => (
                  <option key={t} value={t}>
                    {SHOT_LABELS[t]}
                  </option>
                ))}
              </select>
            </label>

            <div className="space-y-1">
              <div className="flex items-center justify-between">
                <span className="text-[10px] uppercase text-slate-400">Speed (km/h)</span>
                {physicsInfo && (
                  <button
                    type="button"
                    onClick={() => setSpeedKmh(String(physicsInfo.calculatedSpeedKmh))}
                    className="inline-flex items-center gap-0.5 rounded bg-sky-500/15 px-1.5 py-0.5 text-[9px] font-bold text-sky-300 hover:bg-sky-500/25"
                    title="Kalkulasi ulang speed dari jarak lapangan 3D, waktu tempuh, tinggi bola, gravitasi & air-drag"
                  >
                    <Calculator className="h-2.5 w-2.5" />
                    Auto-Calc
                  </button>
                )}
              </div>
              <input
                type="number"
                min={10}
                max={280}
                step={0.5}
                value={speedKmh}
                onChange={(e) => setSpeedKmh(e.target.value)}
                className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100 tabular-nums"
              />
            </div>

            <label className="space-y-1">
              <span className="text-[10px] uppercase text-slate-400">Player</span>
              <select
                value={player}
                onChange={(e) => setPlayer(e.target.value as PlayerSide)}
                className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
              >
                <option value="near">Near Player</option>
                <option value="far">Far Player</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-[10px] uppercase text-slate-400">Spin</span>
              <select
                value={spin}
                onChange={(e) => setSpin(e.target.value as SpinType)}
                className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
              >
                {SPIN_TYPES.map((sp) => (
                  <option key={sp} value={sp}>
                    {sp.toUpperCase()}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {physicsInfo && (
            <div className="rounded-md border border-slate-800/90 bg-slate-900/70 px-2.5 py-1.5 text-[10px] text-slate-400 tabular-nums">
              <div className="flex flex-wrap items-center justify-between gap-1">
                <span>
                  3D Court:{" "}
                  <strong className="text-slate-200">
                    {physicsInfo.distance3dM.toFixed(1)}m
                  </strong>{" "}
                  /{" "}
                  <strong className="text-slate-200">
                    {physicsInfo.flightTimeS.toFixed(2)}s
                  </strong>{" "}
                  • Hit Z:{" "}
                  <strong className="text-slate-200">
                    {physicsInfo.hitHeightM.toFixed(2)}m
                  </strong>{" "}
                  • Drag ×{physicsInfo.dragMultiplier.toFixed(2)}
                </span>
                <span className="font-bold text-sky-300">
                  ≈ {physicsInfo.calculatedSpeedKmh.toFixed(1)} km/h
                </span>
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex items-center gap-3">
              <label className="inline-flex items-center gap-1.5 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={inBounds}
                  onChange={(e) => setInBounds(e.target.checked)}
                  className="rounded border-slate-600 bg-slate-900 text-lime-400"
                />
                IN
              </label>
              <label className="inline-flex items-center gap-1.5 text-xs text-amber-300 font-semibold">
                <input
                  type="checkbox"
                  checked={isWinner}
                  onChange={(e) => setIsWinner(e.target.checked)}
                  className="rounded border-amber-500/50 bg-slate-900 text-amber-400"
                />
                Winner 🏆
              </label>
            </div>
            <button
              type="button"
              disabled={saving}
              onClick={handleSave}
              className="inline-flex items-center gap-1.5 rounded-lg bg-lime-400 px-3 py-1.5 text-xs font-bold text-slate-950 hover:bg-lime-300 disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" />
              {saving ? "Saving..." : "Save Override"}
            </button>
          </div>
          {onPlayWinner3D && (selectedShot.is_winner || isWinner) && (
            <button
              type="button"
              onClick={() => onPlayWinner3D(selectedShot)}
              className="mt-1 inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-amber-400/50 bg-amber-400/15 px-3 py-1.5 text-xs font-extrabold text-amber-300 hover:bg-amber-400/25"
            >
              <Trophy className="h-3.5 w-3.5" />
              Play Winner Animation Replay
            </button>
          )}
        </div>
      )}
    </div>
  );
}
