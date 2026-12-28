import { useRouter } from "expo-router";
import { LinearGradient } from "expo-linear-gradient";
import { ArrowLeft } from "lucide-react-native";
import {
  Dimensions,
  KeyboardAvoidingView,
  Platform,
  ScrollView,
  Text,
  TouchableOpacity,
  View,
} from "react-native";
import Animated, { FadeIn, LinearTransition } from "react-native-reanimated";
import Svg, { Circle, Defs, Ellipse, LinearGradient as SvgGrad, Path, RadialGradient, Stop } from "react-native-svg";
import {
  AuthBackground,
  C,
  cardTilt,
  depthShadow,
  GlowBackdrop,
} from "./login";

const { width: SCREEN_WIDTH } = Dimensions.get("window");
const CARD_WIDTH = SCREEN_WIDTH - 44;

// ─────────────────────────────────────────────
// KEY ICON — isometric extruded key, built the same way as LockIcon
// (front/top/side faces + gradient sheen) so the hero matches login
// ─────────────────────────────────────────────
function KeyIcon() {
  return (
    <Svg width="130" height="130" viewBox="0 0 150 150">
      <Defs>
        <SvgGrad id="keyHead" x1="0" y1="0" x2="1" y2="1">
          <Stop offset="0%" stopColor="#ff9dbc" />
          <Stop offset="100%" stopColor={C.pink} />
        </SvgGrad>
        <SvgGrad id="keyHeadSide" x1="0" y1="0" x2="0" y2="1">
          <Stop offset="0%" stopColor="#b23360" />
          <Stop offset="100%" stopColor="#7a1f42" />
        </SvgGrad>
        <SvgGrad id="keyShaft" x1="0" y1="0" x2="1" y2="1">
          <Stop offset="0%" stopColor="#c9b3ff" />
          <Stop offset="100%" stopColor={C.violet} />
        </SvgGrad>
      </Defs>

      {/* shaft */}
      <Path d="M78,66 L120,108 L108,120 L100,112 L92,120 L82,110 L94,98 L78,82 Z" fill="url(#keyShaft)" />
      <Path d="M120,108 L124,104 L108,88 L104,92 Z" fill="#4c2794" opacity="0.6" />

      {/* teeth */}
      <Path d="M100,112 L92,120 L86,114 L94,106 Z" fill="url(#keyShaft)" />
      <Path d="M108,120 L98,130 L92,124 L102,114 Z" fill="url(#keyShaft)" opacity="0.9" />

      {/* bow (head) — isometric ring */}
      <Ellipse cx="54" cy="58" rx="30" ry="30" fill="url(#keyHeadSide)" />
      <Ellipse cx="54" cy="52" rx="30" ry="30" fill="url(#keyHead)" />
      <Circle cx="54" cy="52" r="13" fill="#050310" opacity="0.85" />
      <Circle cx="54" cy="52" r="13" stroke="#fff" strokeOpacity="0.25" strokeWidth="1.5" fill="none" />

      {/* highlight sheen */}
      <Ellipse cx="44" cy="44" rx="10" ry="5" fill="#fff" opacity="0.35" />
    </Svg>
  );
}

// ─────────────────────────────────────────────
// FORGOT PASSWORD SCREEN — same dark glass-card material, gradient
// background, and hero construction as the login screen
// ─────────────────────────────────────────────
export default function ForgotPasswordScreen() {
  const router = useRouter();

  return (
    <View style={{ flex: 1, backgroundColor: C.bgBottom }}>
      <AuthBackground />

      <KeyboardAvoidingView behavior={Platform.OS === "ios" ? "padding" : undefined} style={{ flex: 1 }}>
        <ScrollView
          contentContainerStyle={{
            flexGrow: 1,
            alignItems: "center",
            justifyContent: "center",
            paddingVertical: 40,
          }}
          keyboardShouldPersistTaps="handled"
        >
          <View
            style={{
              width: CARD_WIDTH,
              ...depthShadow("lg"),
              ...cardTilt,
            }}
          >
            <LinearGradient
              colors={[C.card, "#050508"]}
              start={{ x: 0.2, y: 0 }}
              end={{ x: 0.8, y: 1 }}
              style={{
                borderRadius: 36,
                borderWidth: 1,
                borderColor: C.cardEdge,
                overflow: "hidden",
                paddingBottom: 30,
              }}
            >
              <View
                pointerEvents="none"
                style={{
                  position: "absolute",
                  top: -40,
                  left: -60,
                  width: 140,
                  height: 700,
                  backgroundColor: "rgba(255,255,255,0.05)",
                  transform: [{ rotate: "18deg" }],
                }}
              />

              {/* Back button, floating above the hero */}
              <TouchableOpacity
                onPress={() => router.back()}
                activeOpacity={0.7}
                style={{
                  position: "absolute",
                  top: 18,
                  left: 18,
                  width: 36,
                  height: 36,
                  borderRadius: 18,
                  backgroundColor: C.input,
                  borderWidth: 1,
                  borderColor: C.inputBorder,
                  alignItems: "center",
                  justifyContent: "center",
                  zIndex: 5,
                }}
              >
                <ArrowLeft size={16} color="#fff" />
              </TouchableOpacity>

              <View style={{ height: 190, alignItems: "center", justifyContent: "flex-end" }}>
                <View style={{ position: "absolute", bottom: 0 }}>
                  <GlowBackdrop from={C.pink} to={C.violet} />
                </View>
                <View style={{ marginBottom: 26, ...depthShadow("md") }}>
                  <KeyIcon />
                </View>
              </View>

              <View style={{ paddingHorizontal: 26 }}>
                <Animated.View entering={FadeIn.duration(250)} layout={LinearTransition.duration(250)}>
                  <Text
                    style={{
                      color: C.pink,
                      fontSize: 10,
                      fontWeight: "700",
                      letterSpacing: 1.2,
                      marginBottom: 10,
                      textAlign: "center",
                    }}
                  >
                    RESET PASSWORD
                  </Text>
                  <Text
                    style={{
                      color: "#fff",
                      fontSize: 23,
                      lineHeight: 29,
                      fontWeight: "700",
                      marginBottom: 6,
                      textAlign: "center",
                    }}
                  >
                    Forgot your password?
                  </Text>
                  <Text
                    style={{
                      color: C.textMuted,
                      fontSize: 12.5,
                      lineHeight: 19,
                      textAlign: "center",
                      marginBottom: 26,
                    }}
                  >
                    Password reset is not available yet. No code or email will be sent.
                  </Text>
                </Animated.View>

                <TouchableOpacity onPress={() => router.replace("/(auth)/login")} activeOpacity={0.88} style={{ ...depthShadow("md") }}>
                  <LinearGradient
                    colors={["#8b5cf6", "#06b6d4", "#10b981"]}
                    start={{ x: 0, y: 0 }}
                    end={{ x: 1, y: 1 }}
                    style={{ height: 54, borderRadius: 27, alignItems: "center", justifyContent: "center" }}
                  >
                    <Text style={{ color: "#fff", fontSize: 14, fontWeight: "700" }}>Back to login</Text>
                  </LinearGradient>
                </TouchableOpacity>

                <Text
                  style={{
                    marginTop: 22,
                    textAlign: "center",
                    color: C.textFaint,
                    fontSize: 10,
                    lineHeight: 15,
                  }}
                >
                  SEBI Reg. No. MF/021/05 · Investments subject to market risks. Please read all
                  scheme documents carefully.
                </Text>
              </View>
            </LinearGradient>
          </View>
        </ScrollView>
      </KeyboardAvoidingView>
    </View>
  );
}