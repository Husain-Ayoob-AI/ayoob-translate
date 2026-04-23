/**
 * Firebase client — lazy init.
 *
 * Day 1: the app boots without Firebase config. Every helper here returns
 * null when unconfigured, and callers degrade gracefully (in-memory pair loop
 * via BroadcastChannel for same-origin tabs).
 */
import { initializeApp, getApps, type FirebaseApp } from "firebase/app";
import { getAuth, type Auth } from "firebase/auth";
import { getFirestore, type Firestore } from "firebase/firestore";
import { getStorage, type FirebaseStorage } from "firebase/storage";

import { env, isFirebaseConfigured } from "@/lib/env";

let appInstance: FirebaseApp | null = null;

function getApp(): FirebaseApp | null {
  if (!isFirebaseConfigured()) return null;
  if (appInstance) return appInstance;
  const existing = getApps();
  appInstance = existing.length > 0 ? existing[0] : initializeApp({
    apiKey: env.NEXT_PUBLIC_FIREBASE_API_KEY,
    authDomain: env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN,
    projectId: env.NEXT_PUBLIC_FIREBASE_PROJECT_ID,
    storageBucket: env.NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET,
    messagingSenderId: env.NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID,
    appId: env.NEXT_PUBLIC_FIREBASE_APP_ID,
  });
  return appInstance;
}

export function getAuthClient(): Auth | null {
  const app = getApp();
  return app ? getAuth(app) : null;
}

export function getDb(): Firestore | null {
  const app = getApp();
  return app ? getFirestore(app) : null;
}

export function getBucket(): FirebaseStorage | null {
  const app = getApp();
  return app ? getStorage(app) : null;
}

export { isFirebaseConfigured };
