"use client";

import { useEffect } from "react";
import { SplashScreen } from "@/components/screens/splash-screen";
import { CapabilityGateScreen } from "@/components/screens/capability-gate";
import { LanguageSelectScreen } from "@/components/screens/language-select";
import { HomeScreen } from "@/components/screens/home-screen";
import { HostSessionScreen } from "@/components/screens/host-session";
import { JoinSessionScreen } from "@/components/screens/join-session";
import { InSessionScreen } from "@/components/screens/in-session";
import { useSession } from "@/stores/session-store";
import {
  createLocalSession,
  parseSessionCodeFromUrl,
} from "@/lib/session-handshake";

export default function Page() {
  const stage = useSession((s) => s.stage);
  const myLanguage = useSession((s) => s.myLanguage);
  const capabilities = useSession((s) => s.capabilities);
  const session = useSession((s) => s.session);
  const pendingJoinCode = useSession((s) => s.pendingJoinCode);
  const setPendingJoinCode = useSession((s) => s.setPendingJoinCode);
  const setSession = useSession((s) => s.setSession);
  const setStage = useSession((s) => s.setStage);

  useEffect(() => {
    const code = parseSessionCodeFromUrl(window.location.href);
    if (code) setPendingJoinCode(code);
  }, [setPendingJoinCode]);

  useEffect(() => {
    if (
      stage === "home" &&
      pendingJoinCode &&
      capabilities &&
      myLanguage &&
      !session
    ) {
      setSession(createLocalSession("join", pendingJoinCode));
      setPendingJoinCode(null);
      setStage("joining");
    }
  }, [
    stage,
    pendingJoinCode,
    capabilities,
    myLanguage,
    session,
    setSession,
    setPendingJoinCode,
    setStage,
  ]);

  switch (stage) {
    case "splash":
      return <SplashScreen />;
    case "capability-gate":
      return <CapabilityGateScreen />;
    case "language-select":
      return <LanguageSelectScreen />;
    case "home":
      return <HomeScreen />;
    case "hosting":
      return <HostSessionScreen />;
    case "joining":
      return <JoinSessionScreen />;
    case "session":
      return <InSessionScreen />;
    default:
      return <SplashScreen />;
  }
}
