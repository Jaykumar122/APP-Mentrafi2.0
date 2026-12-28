import { Platform } from "react-native";
import Constants from "expo-constants";

// In development the API runs on the same machine as the Expo dev server, so its
// address comes from there. Set EXPO_PUBLIC_API_URL to override (release builds,
// or a backend on another machine).
const devServerHost = Constants.expoConfig?.hostUri?.split(":")[0];

// Inside the Android emulator "localhost" is the emulator itself; 10.0.2.2 is the host PC.
const isLoopback = !devServerHost || devServerHost === "localhost" || devServerHost === "127.0.0.1";
const nativeHost = Platform.OS === "android" && isLoopback ? "10.0.2.2" : devServerHost || "localhost";

export const API_URL =
  process.env.EXPO_PUBLIC_API_URL ||
  (Platform.OS === "web" ? "http://localhost:3001" : `http://${nativeHost}:3001`);
