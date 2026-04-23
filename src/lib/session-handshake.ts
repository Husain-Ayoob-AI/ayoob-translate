/**
 * Session handshake.
 *
 * Day-1 transport is a same-origin BroadcastChannel — so two tabs in the
 * same browser can pair via QR without any backend. When Firebase is wired,
 * the handshake becomes a Firestore session doc + realtime listener, and
 * this module grows a second transport.
 *
 * The URL format in the QR is `${origin}?s={code}`. Opening that URL on the
 * join device drops it straight into the join flow.
 */

import type { SessionHandshake } from "@/stores/session-store";

const CHANNEL_PREFIX = "ayoob-session-";
const CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"; // Crockford-ish; no 0/O, 1/I
const CODE_LEN = 8;

export function generateSessionCode(): string {
  const arr = new Uint8Array(CODE_LEN);
  crypto.getRandomValues(arr);
  let out = "";
  for (const n of arr) out += CODE_ALPHABET[n % CODE_ALPHABET.length];
  return out;
}

export function joinUrlFor(code: string): string {
  if (typeof window === "undefined") return `?s=${code}`;
  const u = new URL(window.location.href);
  u.search = `?s=${code}`;
  u.hash = "";
  return u.toString();
}

export function parseSessionCodeFromUrl(url: string): string | null {
  try {
    const u = new URL(url);
    const s = u.searchParams.get("s");
    return s && /^[A-Z0-9]{6,12}$/.test(s) ? s : null;
  } catch {
    return null;
  }
}

export function createLocalSession(role: "host" | "join", code?: string): SessionHandshake {
  const c = code ?? generateSessionCode();
  return {
    code: c,
    joinUrl: joinUrlFor(c),
    role,
    peerConnected: false,
  };
}

type Message =
  | { type: "join"; from: "join" }
  | { type: "ack"; from: "host" };

type Listener = () => void;

/**
 * Opens a BroadcastChannel for the given code. Resolves when the peer pings.
 * Returns a close() to tear down.
 */
export function openLocalPairChannel(
  code: string,
  role: "host" | "join",
  onPeerConnected: Listener,
): () => void {
  if (typeof BroadcastChannel === "undefined") {
    return () => {};
  }
  const channel = new BroadcastChannel(CHANNEL_PREFIX + code);
  let settled = false;

  function handle(event: MessageEvent<Message>) {
    const msg = event.data;
    if (role === "host" && msg?.type === "join") {
      channel.postMessage({ type: "ack", from: "host" } satisfies Message);
      if (!settled) {
        settled = true;
        onPeerConnected();
      }
    }
    if (role === "join" && msg?.type === "ack") {
      if (!settled) {
        settled = true;
        onPeerConnected();
      }
    }
  }

  channel.addEventListener("message", handle);

  if (role === "join") {
    channel.postMessage({ type: "join", from: "join" } satisfies Message);
  }

  return () => {
    channel.removeEventListener("message", handle);
    channel.close();
  };
}
