/**
 * Client-side capability detection — WebGPU, camera, mic, connection quality.
 *
 * Drives tier selection per AGENTS.md §4:
 *   field    — patchy net, weak GPU / no GPU, low mem
 *   desktop  — WebGPU + decent mem + OK connection
 *   cloud    — opt-in only (never default)
 *
 * All checks are non-permission-triggering where possible. Mic and camera
 * only call enumerateDevices() to probe presence without triggering a
 * permission prompt. Actual getUserMedia() is deferred to the relevant
 * capture flow.
 */

export type Tier = "field" | "desktop" | "cloud";

export interface Capabilities {
  webgpu: { available: boolean; adapterInfo: string | null };
  camera: { present: boolean };
  mic: { present: boolean };
  connection: { effectiveType: string | null; downlinkMbps: number | null; saveData: boolean };
  deviceMemoryGb: number | null;
  hardwareConcurrency: number;
  recommendedTier: Tier;
}

type NavigatorConnection = {
  effectiveType?: string;
  downlink?: number;
  saveData?: boolean;
};

type NavigatorWithExtras = Navigator & {
  gpu?: {
    requestAdapter(): Promise<GPUAdapterLike | null>;
  };
  deviceMemory?: number;
  connection?: NavigatorConnection;
};

type GPUAdapterLike = {
  info?: { vendor?: string; architecture?: string };
  requestAdapterInfo?: () => Promise<{ vendor?: string; architecture?: string }>;
};

async function probeWebGPU(): Promise<Capabilities["webgpu"]> {
  const nav = globalThis.navigator as NavigatorWithExtras | undefined;
  if (!nav || !nav.gpu) return { available: false, adapterInfo: null };
  try {
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) return { available: false, adapterInfo: null };

    let info: { vendor?: string; architecture?: string } | undefined = adapter.info;
    if (!info && adapter.requestAdapterInfo) {
      info = await adapter.requestAdapterInfo();
    }
    const parts = [info?.vendor, info?.architecture].filter(Boolean);
    return {
      available: true,
      adapterInfo: parts.length > 0 ? parts.join(" / ") : "unknown GPU",
    };
  } catch {
    return { available: false, adapterInfo: null };
  }
}

async function probeMedia(): Promise<{ camera: boolean; mic: boolean }> {
  if (!globalThis.navigator?.mediaDevices?.enumerateDevices) {
    return { camera: false, mic: false };
  }
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return {
      camera: devices.some((d) => d.kind === "videoinput"),
      mic: devices.some((d) => d.kind === "audioinput"),
    };
  } catch {
    return { camera: false, mic: false };
  }
}

function probeConnection(): Capabilities["connection"] {
  const nav = globalThis.navigator as NavigatorWithExtras | undefined;
  const c = nav?.connection;
  return {
    effectiveType: c?.effectiveType ?? null,
    downlinkMbps: typeof c?.downlink === "number" ? c.downlink : null,
    saveData: c?.saveData === true,
  };
}

function pickTier(input: Omit<Capabilities, "recommendedTier">): Tier {
  const hasWebGPU = input.webgpu.available;
  const mem = input.deviceMemoryGb ?? 0;
  const eff = input.connection.effectiveType ?? "";
  const patchy = input.connection.saveData || eff === "2g" || eff === "slow-2g" || eff === "3g";

  if (patchy) return "field";
  if (!hasWebGPU) return "field";
  if (mem && mem < 4) return "field";
  return "desktop";
}

export async function detectCapabilities(): Promise<Capabilities> {
  const nav = globalThis.navigator as NavigatorWithExtras | undefined;
  const [webgpu, media] = await Promise.all([probeWebGPU(), probeMedia()]);
  const partial: Omit<Capabilities, "recommendedTier"> = {
    webgpu,
    camera: { present: media.camera },
    mic: { present: media.mic },
    connection: probeConnection(),
    deviceMemoryGb: typeof nav?.deviceMemory === "number" ? nav.deviceMemory : null,
    hardwareConcurrency: nav?.hardwareConcurrency ?? 1,
  };
  return { ...partial, recommendedTier: pickTier(partial) };
}

/** Minimum capabilities to proceed past the gate. */
export function meetsMinimumBar(c: Capabilities): boolean {
  return c.camera.present && c.mic.present;
}
