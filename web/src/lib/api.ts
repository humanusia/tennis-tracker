import type {
  CourtCalibration,
  CourtCorners,
  ExportConfig,
  ExportJob,
  Handedness,
  PlayerSide,
  Project,
  ProjectAnalysis,
  ProjectDetailResponse,
  ShotType,
  SpinType,
} from "./types";

const BASE = "/api/v1";
export const MAX_UPLOAD_MB = 500;
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

function getDirectApiBase(): string {
  const configured = process.env.NEXT_PUBLIC_API_ORIGIN;
  if (configured) {
    return `${configured.replace(/\/$/, "")}/api/v1`;
  }
  if (typeof window !== "undefined") {
    const proto = window.location.protocol === "https:" ? "https:" : "http:";
    const host = window.location.hostname || "127.0.0.1";
    return `${proto}//${host}:8000/api/v1`;
  }
  return BASE;
}

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const text = await res.text();
      if (text) {
        try {
          const data = JSON.parse(text);
          if (data?.detail) detail = String(data.detail);
        } catch {
          detail = `HTTP ${res.status}: ${text.slice(0, 180)}`;
        }
      }
    } catch {
      // ignore unreadable error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function listProjects(): Promise<Project[]> {
  return jsonFetch<Project[]>(`${BASE}/projects`);
}

export async function getProjectDetail(projectId: string): Promise<ProjectDetailResponse> {
  return jsonFetch<ProjectDetailResponse>(`${BASE}/projects/${projectId}`);
}

export async function createDemoProject(params?: {
  title?: string;
  auto_analyze?: boolean;
  near_handedness?: Handedness;
  far_handedness?: Handedness;
}): Promise<Project> {
  return jsonFetch<Project>(`${BASE}/projects/demo`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params || {}),
  });
}

function xhrUploadProject(
  url: string,
  fd: FormData,
  onProgress?: (pct: number) => void
): Promise<Project> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);
    xhr.timeout = 600_000;

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        const pct = Math.min(99, Math.round((ev.loaded / ev.total) * 100));
        onProgress(pct);
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          if (onProgress) onProgress(100);
          resolve(JSON.parse(xhr.responseText) as Project);
        } catch {
          reject(new Error("Invalid JSON response from upload endpoint"));
        }
      } else {
        let detail = `HTTP ${xhr.status}`;
        try {
          const parsed = JSON.parse(xhr.responseText);
          if (parsed?.detail) detail = String(parsed.detail);
        } catch {
          if (xhr.responseText) {
            detail = `HTTP ${xhr.status}: ${xhr.responseText.slice(0, 180)}`;
          }
        }
        reject(new Error(detail));
      }
    };

    xhr.onerror = () => reject(new Error("NETWORK_ERROR"));
    xhr.ontimeout = () =>
      reject(new Error("Upload timed out while processing large video (>10m)."));
    xhr.send(fd);
  });
}

export async function uploadVideoProject(
  file: File,
  title: string,
  nearHandedness: Handedness,
  farHandedness: Handedness,
  onProgress?: (pct: number) => void
): Promise<Project> {
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(
      `Ukuran video (${(file.size / (1024 * 1024)).toFixed(1)} MB) melebihi batas maksimal ${MAX_UPLOAD_MB} MB.`
    );
  }

  const buildForm = () => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("title", title);
    fd.append("near_handedness", nearHandedness);
    fd.append("far_handedness", farHandedness);
    return fd;
  };

  // Upload directly to FastAPI (:8000) to bypass Next.js proxy 10MB body & 30s timeout limits
  const directUrl = `${getDirectApiBase()}/projects/upload`;
  try {
    return await xhrUploadProject(directUrl, buildForm(), onProgress);
  } catch (err) {
    // Fallback to Next.js rewrite proxy only if direct :8000 wasn't reachable (e.g. reverse-proxied host)
    if (err instanceof Error && err.message === "NETWORK_ERROR") {
      return xhrUploadProject(`${BASE}/projects/upload`, buildForm(), onProgress);
    }
    throw err;
  }
}

export async function deleteProject(projectId: string): Promise<void> {
  await jsonFetch(`${BASE}/projects/${projectId}`, { method: "DELETE" });
}

export async function analyzeProject(
  projectId: string,
  sync: boolean = false
): Promise<ProjectDetailResponse> {
  return jsonFetch<ProjectDetailResponse>(
    `${BASE}/projects/${projectId}/analyze?sync=${sync ? "true" : "false"}`,
    { method: "POST" }
  );
}

export async function autoCalibrateProject(
  projectId: string,
  frameIdx: number = 0
): Promise<CourtCalibration> {
  return jsonFetch<CourtCalibration>(`${BASE}/projects/${projectId}/auto-calibrate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ frame_idx: frameIdx }),
  });
}

export async function updateCalibration(
  projectId: string,
  corners: CourtCorners,
  recomputePhysics: boolean = true
): Promise<ProjectAnalysis> {
  return jsonFetch<ProjectAnalysis>(`${BASE}/projects/${projectId}/calibration`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ corners, recompute_physics: recomputePhysics }),
  });
}

export async function updateShot(
  projectId: string,
  shotId: string,
  patch: {
    shot_type?: ShotType;
    speed_kmh?: number;
    player?: PlayerSide;
    spin?: SpinType;
    in_bounds?: boolean;
    is_winner?: boolean;
    bounce_pos_m?: [number, number];
  }
): Promise<ProjectAnalysis> {
  return jsonFetch<ProjectAnalysis>(`${BASE}/projects/${projectId}/shots/${shotId}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export async function createManualShot(
  projectId: string,
  payload: {
    hit_frame: number;
    end_frame: number;
    bounce_frame?: number | null;
    player: PlayerSide;
    shot_type: ShotType;
    spin: SpinType;
    speed_kmh: number;
    in_bounds?: boolean;
    is_winner?: boolean;
  }
): Promise<ProjectAnalysis> {
  return jsonFetch<ProjectAnalysis>(`${BASE}/projects/${projectId}/shots`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function deleteShot(
  projectId: string,
  shotId: string
): Promise<ProjectAnalysis> {
  return jsonFetch<ProjectAnalysis>(`${BASE}/projects/${projectId}/shots/${shotId}`, {
    method: "DELETE",
  });
}

export async function pinBallPoint(
  projectId: string,
  frameIdx: number,
  u: number,
  v: number,
  recomputePhysics: boolean = true
): Promise<ProjectAnalysis> {
  return jsonFetch<ProjectAnalysis>(`${BASE}/projects/${projectId}/ball-pins`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      frame_idx: frameIdx,
      u,
      v,
      recompute_physics: recomputePhysics,
    }),
  });
}

export async function startExportJob(
  projectId: string,
  config: ExportConfig
): Promise<ExportJob> {
  return jsonFetch<ExportJob>(`${BASE}/projects/${projectId}/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ config }),
  });
}

export async function getExportJob(jobId: string): Promise<ExportJob> {
  return jsonFetch<ExportJob>(`${BASE}/exports/${jobId}`);
}

export async function listProjectExports(projectId: string): Promise<ExportJob[]> {
  return jsonFetch<ExportJob[]>(`${BASE}/projects/${projectId}/exports`);
}
