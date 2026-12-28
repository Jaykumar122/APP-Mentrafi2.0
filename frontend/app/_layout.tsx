import AsyncStorage from "@react-native-async-storage/async-storage";
import { Stack, usePathname, useRouter } from "expo-router";
import * as SplashScreen from "expo-splash-screen";
import { useEffect, useRef, useState } from "react";
import { ThemeProvider } from "../context/ThemeContext";
import "../global.css";
import { GestureHandlerRootView } from "react-native-gesture-handler";
import LaunchSplashOverlay from "../components/LaunchSplashOverlay";

// Screens a web reload (or deep link) may stay on when signed in.
const SIGNED_IN_PATHS = [
  "/home", "/explore", "/portfolio", "/ai-advisor", "/profile", "/sip-dashboard",
  "/sip-calculator", "/invest", "/redeem", "/switch", "/transactions",
];

// Prevent splash screen from auto-hiding until initial auth & routing checks resolve
SplashScreen.preventAutoHideAsync().catch(() => {});

export default function RootLayout() {
  const [isLoggedIn, setIsLoggedIn] = useState<boolean | null>(null);
  const [hasSeenOnboarding, setHasSeenOnboarding] = useState<boolean | null>(null);
  const [pendingProfileSetup, setPendingProfileSetup] = useState<boolean | null>(null);
  const [showLaunchSplash, setShowLaunchSplash] = useState(true);
  const router = useRouter();
  // The path the app was opened on; later navigation must not re-run the redirect.
  const openedOn = useRef(usePathname());

  const routesReady =
    isLoggedIn !== null && hasSeenOnboarding !== null && pendingProfileSetup !== null;

  useEffect(() => {
    // Check auth, onboarding and pending profile setup flags
    Promise.all([
      AsyncStorage.getItem("userToken"),
      AsyncStorage.getItem("hasSeenOnboarding"),
      AsyncStorage.getItem("pendingProfileSetup"),
    ]).then(([token, onboarding, pending]) => {
      setIsLoggedIn(!!token);
      setHasSeenOnboarding(!!onboarding);
      setPendingProfileSetup(!!pending);
    });
  }, []);

  useEffect(() => {
    // Wait for checks to complete
    if (isLoggedIn === null || hasSeenOnboarding === null || pendingProfileSetup === null) return;

    // Smoothly hide native splash once route is ready
    SplashScreen.hideAsync().catch(() => {});

    // If user has a pending profile-setup flow, send them there first
    if (pendingProfileSetup && isLoggedIn) {
      router.replace("/profile-setup");
      return;
    }

    if (isLoggedIn && SIGNED_IN_PATHS.includes(openedOn.current)) return;

    if (isLoggedIn) {
      // User is logged in → go to home
      router.replace("/(tabs)/home");
    } else if (!hasSeenOnboarding) {
      // First launch → show the onboarding carousel before the auth screen
      router.replace("/onboarding");
    } else {
      // User is not logged in → go to auth
      router.replace("/(auth)/login" as any);
    }
  }, [isLoggedIn, hasSeenOnboarding, pendingProfileSetup, router]);

  return (
    <GestureHandlerRootView style={{ flex: 1 }}>
      <ThemeProvider>
        <Stack screenOptions={{ headerShown: false }} />
        {showLaunchSplash && (
          <LaunchSplashOverlay
            ready={routesReady}
            onFinish={() => setShowLaunchSplash(false)}
          />
        )}
      </ThemeProvider>
    </GestureHandlerRootView>
  );
}