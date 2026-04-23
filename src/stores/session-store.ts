/**
 * Global app state machine for the bootstrap flow.
 *
 * Stages: splash → capability-gate → language-select → home
 *   → hosting (QR displayed) OR joining (QR scanner) → session (post-pair)
 *
 * This is Day-1 scaffolding; the session stage is a placeholder until
 * Firestore sync lands.
 */
"use client";

import { create } from "zustand";
import type { Capabilities, Tier } from "@/lib/capabilities";
import type { LanguageCodeOrUnknown } from "@/lib/languages";

export type Stage =
  | "splash"
  | "capability-gate"
  | "language-select"
  | "home"
  | "hosting"
  | "joining"
  | "session";

export interface SessionHandshake {
  /** 8-char session code, embedded in the QR. */
  code: string;
  /** URL that peers scan to join. */
  joinUrl: string;
  /** Local role for this device. */
  role: "host" | "join";
  /** Set when the peer has connected. */
  peerConnected: boolean;
}

interface AppState {
  stage: Stage;
  capabilities: Capabilities | null;
  tier: Tier;
  myLanguage: LanguageCodeOrUnknown | null;
  session: SessionHandshake | null;
  /** Populated when the app is opened via a `?s=CODE` deep link. */
  pendingJoinCode: string | null;

  setStage: (s: Stage) => void;
  setCapabilities: (c: Capabilities) => void;
  setMyLanguage: (l: LanguageCodeOrUnknown) => void;
  setTier: (t: Tier) => void;
  setSession: (s: SessionHandshake | null) => void;
  setPendingJoinCode: (c: string | null) => void;
  markPeerConnected: () => void;
  reset: () => void;
}

const INITIAL: Omit<
  AppState,
  | "setStage"
  | "setCapabilities"
  | "setMyLanguage"
  | "setTier"
  | "setSession"
  | "setPendingJoinCode"
  | "markPeerConnected"
  | "reset"
> = {
  stage: "splash",
  capabilities: null,
  tier: "field",
  myLanguage: null,
  session: null,
  pendingJoinCode: null,
};

export const useSession = create<AppState>((set) => ({
  ...INITIAL,
  setStage: (stage) => set({ stage }),
  setCapabilities: (capabilities) =>
    set({ capabilities, tier: capabilities.recommendedTier }),
  setMyLanguage: (myLanguage) => set({ myLanguage }),
  setTier: (tier) => set({ tier }),
  setSession: (session) => set({ session }),
  setPendingJoinCode: (pendingJoinCode) => set({ pendingJoinCode }),
  markPeerConnected: () =>
    set((state) =>
      state.session
        ? { session: { ...state.session, peerConnected: true } }
        : {},
    ),
  reset: () => set(INITIAL),
}));
