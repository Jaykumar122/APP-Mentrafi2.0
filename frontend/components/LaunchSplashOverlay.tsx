import { LinearGradient } from "expo-linear-gradient";
import React, { useCallback, useEffect, useRef, useState } from "react";
import { Image, StyleSheet, Text, View } from "react-native";
import Animated, {
  Easing,
  cancelAnimation,
  runOnJS,
  useAnimatedStyle,
  useSharedValue,
  withDelay,
  withSequence,
  withSpring,
  withTiming,
} from "react-native-reanimated";
import Svg, {
  Circle,
  Defs,
  LinearGradient as SvgLinearGradient,
  RadialGradient,
  Stop,
} from "react-native-svg";

interface LaunchSplashOverlayProps {
  ready: boolean;
  onFinish: () => void;
}

/**
 * Full-screen opening brand reveal displayed once on app launch.
 * Coordinates with expo-splash-screen's #050310 obsidian backdrop, animates the
 * new Mentrafi emblem with aurora orbital rings and a shimmer sweep, then fades
 * cleanly into the active route.
 */
export default function LaunchSplashOverlay({
  ready,
  onFinish,
}: LaunchSplashOverlayProps) {
  const onFinishRef = useRef(onFinish);
  onFinishRef.current = onFinish;
  const finishedRef = useRef(false);
  const startedRef = useRef(false);
  const [isExiting, setIsExiting] = useState(false);

  const finishOnce = useCallback(() => {
    if (finishedRef.current) return;
    finishedRef.current = true;
    onFinishRef.current();
  }, []);

  const containerOpacity = useSharedValue(1);
  const containerScale = useSharedValue(1);

  const glowScale = useSharedValue(0.45);
  const glowOpacity = useSharedValue(0);

  const outerRingScale = useSharedValue(0.72);
  const outerRingRotate = useSharedValue(0);
  const outerRingOpacity = useSharedValue(0);

  const innerRingScale = useSharedValue(0.78);
  const innerRingRotate = useSharedValue(0);
  const innerRingOpacity = useSharedValue(0);

  const logoScale = useSharedValue(0.56);
  const logoOpacity = useSharedValue(0);
  const logoTranslateY = useSharedValue(18);
  const logoRotate = useSharedValue(-8);

  const shimmerTranslateX = useSharedValue(-150);
  const shimmerOpacity = useSharedValue(0);

  const titleOpacity = useSharedValue(0);
  const titleTranslateY = useSharedValue(14);
  const ruleScaleX = useSharedValue(0);
  const subtitleOpacity = useSharedValue(0);
  const subtitleTranslateY = useSharedValue(10);

  useEffect(() => {
    if (!ready || startedRef.current) return;
    startedRef.current = true;

    const easeOut = Easing.out(Easing.cubic);
    const easeInOut = Easing.inOut(Easing.cubic);

    // 1. Aurora glow bloom
    glowOpacity.value = withTiming(0.95, { duration: 480, easing: easeOut });
    glowScale.value = withSequence(
      withTiming(1.14, { duration: 620, easing: easeOut }),
      withTiming(1.0, { duration: 480, easing: easeInOut })
    );

    // 2. Dual counter-rotating orbital rings
    outerRingOpacity.value = withDelay(80, withTiming(0.85, { duration: 420, easing: easeOut }));
    outerRingScale.value = withDelay(80, withSpring(1, { damping: 15, stiffness: 120 }));
    outerRingRotate.value = withTiming(150, { duration: 1750, easing: easeOut });

    innerRingOpacity.value = withDelay(120, withTiming(0.9, { duration: 420, easing: easeOut }));
    innerRingScale.value = withDelay(120, withSpring(1, { damping: 14, stiffness: 135 }));
    innerRingRotate.value = withTiming(-115, { duration: 1750, easing: easeOut });

    // 3. New emblem spring entrance
    logoOpacity.value = withTiming(1, { duration: 320, easing: easeOut });
    logoScale.value = withSpring(1, { damping: 12, stiffness: 155, mass: 0.78 });
    logoTranslateY.value = withSpring(0, { damping: 14, stiffness: 140 });
    logoRotate.value = withTiming(0, { duration: 440, easing: easeOut });

    // 4. Specular shimmer sweep across the emblem tile
    shimmerOpacity.value = withDelay(
      360,
      withSequence(
        withTiming(0.75, { duration: 140 }),
        withTiming(0.75, { duration: 280 }),
        withTiming(0, { duration: 150 })
      )
    );
    shimmerTranslateX.value = withDelay(
      360,
      withTiming(160, { duration: 560, easing: easeInOut })
    );

    // 5. Wordmark, aurora bar, and tagline reveal
    titleOpacity.value = withDelay(280, withTiming(1, { duration: 380, easing: easeOut }));
    titleTranslateY.value = withDelay(280, withSpring(0, { damping: 16, stiffness: 140 }));

    ruleScaleX.value = withDelay(380, withTiming(1, { duration: 420, easing: easeOut }));

    subtitleOpacity.value = withDelay(450, withTiming(1, { duration: 360, easing: easeOut }));
    subtitleTranslateY.value = withDelay(450, withSpring(0, { damping: 16, stiffness: 140 }));

    // 6. Smooth exit fade & lift into the app
    containerScale.value = withDelay(
      1420,
      withTiming(1.05, { duration: 360, easing: easeInOut })
    );
    containerOpacity.value = withDelay(
      1420,
      withTiming(0, { duration: 340, easing: easeInOut }, (finished) => {
        if (finished) {
          runOnJS(finishOnce)();
        }
      })
    );

    // Safety fallback so reduced-motion or interrupted callbacks never lock the UI
    const exitPointerTimer = setTimeout(() => setIsExiting(true), 1420);
    const safetyTimer = setTimeout(finishOnce, 2250);

    return () => {
      clearTimeout(exitPointerTimer);
      clearTimeout(safetyTimer);
      cancelAnimation(containerOpacity);
      cancelAnimation(containerScale);
      cancelAnimation(glowScale);
      cancelAnimation(glowOpacity);
      cancelAnimation(outerRingScale);
      cancelAnimation(outerRingRotate);
      cancelAnimation(outerRingOpacity);
      cancelAnimation(innerRingScale);
      cancelAnimation(innerRingRotate);
      cancelAnimation(innerRingOpacity);
      cancelAnimation(logoScale);
      cancelAnimation(logoOpacity);
      cancelAnimation(logoTranslateY);
      cancelAnimation(logoRotate);
      cancelAnimation(shimmerTranslateX);
      cancelAnimation(shimmerOpacity);
      cancelAnimation(titleOpacity);
      cancelAnimation(titleTranslateY);
      cancelAnimation(ruleScaleX);
      cancelAnimation(subtitleOpacity);
      cancelAnimation(subtitleTranslateY);
    };
  }, [
    ready,
    finishOnce,
    containerOpacity,
    containerScale,
    glowScale,
    glowOpacity,
    outerRingScale,
    outerRingRotate,
    outerRingOpacity,
    innerRingScale,
    innerRingRotate,
    innerRingOpacity,
    logoScale,
    logoOpacity,
    logoTranslateY,
    logoRotate,
    shimmerTranslateX,
    shimmerOpacity,
    titleOpacity,
    titleTranslateY,
    ruleScaleX,
    subtitleOpacity,
    subtitleTranslateY,
  ]);

  const containerStyle = useAnimatedStyle(() => ({
    opacity: containerOpacity.value,
    transform: [{ scale: containerScale.value }],
  }));

  const glowStyle = useAnimatedStyle(() => ({
    opacity: glowOpacity.value,
    transform: [{ scale: glowScale.value }],
  }));

  const outerRingStyle = useAnimatedStyle(() => ({
    opacity: outerRingOpacity.value,
    transform: [
      { scale: outerRingScale.value },
      { rotate: `${outerRingRotate.value}deg` },
    ],
  }));

  const innerRingStyle = useAnimatedStyle(() => ({
    opacity: innerRingOpacity.value,
    transform: [
      { scale: innerRingScale.value },
      { rotate: `${innerRingRotate.value}deg` },
    ],
  }));

  const logoStyle = useAnimatedStyle(() => ({
    opacity: logoOpacity.value,
    transform: [
      { translateY: logoTranslateY.value },
      { scale: logoScale.value },
      { rotate: `${logoRotate.value}deg` },
    ],
  }));

  const shimmerStyle = useAnimatedStyle(() => ({
    opacity: shimmerOpacity.value,
    transform: [{ translateX: shimmerTranslateX.value }, { rotate: "24deg" }],
  }));

  const titleStyle = useAnimatedStyle(() => ({
    opacity: titleOpacity.value,
    transform: [{ translateY: titleTranslateY.value }],
  }));

  const ruleStyle = useAnimatedStyle(() => ({
    transform: [{ scaleX: ruleScaleX.value }],
  }));

  const subtitleStyle = useAnimatedStyle(() => ({
    opacity: subtitleOpacity.value,
    transform: [{ translateY: subtitleTranslateY.value }],
  }));

  return (
    <Animated.View
      style={[styles.overlay, containerStyle]}
      pointerEvents={isExiting ? "none" : "auto"}
    >
      <LinearGradient
        colors={["#0a0f1d", "#050310", "#000000"]}
        start={{ x: 0.2, y: 0 }}
        end={{ x: 0.8, y: 1 }}
        style={StyleSheet.absoluteFillObject}
      />

      <View style={styles.centerStage}>
        {/* Ambient Aurora Glow */}
        <Animated.View pointerEvents="none" style={[styles.glowWrap, glowStyle]}>
          <Svg width={290} height={290} viewBox="0 0 290 290">
            <Defs>
              <RadialGradient id="launchAuroraGlow" cx="50%" cy="50%" r="50%">
                <Stop offset="0%" stopColor="#8b5cf6" stopOpacity="0.52" />
                <Stop offset="45%" stopColor="#06b6d4" stopOpacity="0.28" />
                <Stop offset="72%" stopColor="#10b981" stopOpacity="0.12" />
                <Stop offset="100%" stopColor="#050310" stopOpacity="0" />
              </RadialGradient>
            </Defs>
            <Circle cx="145" cy="145" r="145" fill="url(#launchAuroraGlow)" />
          </Svg>
        </Animated.View>

        {/* Orbital Ring Stage + Logo Tile */}
        <View style={styles.emblemStage}>
          {/* Outer Dashed Aurora Ring */}
          <Animated.View pointerEvents="none" style={[styles.ringLayer, outerRingStyle]}>
            <Svg width={196} height={196} viewBox="0 0 196 196">
              <Defs>
                <SvgLinearGradient id="outerRingGrad" x1="0" y1="0" x2="1" y2="1">
                  <Stop offset="0%" stopColor="#8b5cf6" stopOpacity="0.75" />
                  <Stop offset="50%" stopColor="#06b6d4" stopOpacity="0.55" />
                  <Stop offset="100%" stopColor="#10b981" stopOpacity="0.75" />
                </SvgLinearGradient>
              </Defs>
              <Circle
                cx="98"
                cy="98"
                r="92"
                stroke="url(#outerRingGrad)"
                strokeWidth={1.5}
                strokeDasharray="10 8"
                fill="none"
              />
            </Svg>
          </Animated.View>

          {/* Inner Accent Arc */}
          <Animated.View pointerEvents="none" style={[styles.ringLayer, innerRingStyle]}>
            <Svg width={160} height={160} viewBox="0 0 160 160">
              <Defs>
                <SvgLinearGradient id="innerRingGrad" x1="0" y1="1" x2="1" y2="0">
                  <Stop offset="0%" stopColor="#06b6d4" stopOpacity="0.9" />
                  <Stop offset="100%" stopColor="#10b981" stopOpacity="0.85" />
                </SvgLinearGradient>
              </Defs>
              <Circle
                cx="80"
                cy="80"
                r="74"
                stroke="url(#innerRingGrad)"
                strokeWidth={2}
                strokeDasharray="96 380"
                strokeLinecap="round"
                fill="none"
              />
            </Svg>
          </Animated.View>

          {/* Glassmorphic Medallion + New Emblem */}
          <Animated.View style={[styles.logoTile, logoStyle]}>
            <LinearGradient
              colors={["rgba(139, 92, 246, 0.16)", "rgba(6, 182, 212, 0.10)", "rgba(16, 20, 36, 0.88)"]}
              start={{ x: 0, y: 0 }}
              end={{ x: 1, y: 1 }}
              style={styles.logoTileInner}
            >
              <Image
                source={require("../assets/images/mentrafi-emblem.png")}
                style={styles.emblemImage}
                resizeMode="contain"
              />

              {/* Diagonal Shimmer Beam */}
              <Animated.View pointerEvents="none" style={[styles.shimmerBeam, shimmerStyle]}>
                <LinearGradient
                  colors={["transparent", "rgba(255, 255, 255, 0.36)", "transparent"]}
                  start={{ x: 0, y: 0.5 }}
                  end={{ x: 1, y: 0.5 }}
                  style={StyleSheet.absoluteFillObject}
                />
              </Animated.View>
            </LinearGradient>
          </Animated.View>
        </View>

        {/* Brand Typography */}
        <Animated.View style={[styles.titleWrap, titleStyle]}>
          <Text style={styles.brandWordmark}>Mentrafi</Text>
        </Animated.View>

        <Animated.View style={[styles.accentRuleWrap, ruleStyle]}>
          <LinearGradient
            colors={["#8b5cf6", "#06b6d4", "#10b981"]}
            start={{ x: 0, y: 0 }}
            end={{ x: 1, y: 0 }}
            style={styles.accentRule}
          />
        </Animated.View>

        <Animated.View style={subtitleStyle}>
          <Text style={styles.tagline}>DIRECT MUTUAL FUNDS • SMART COMPOUNDING</Text>
        </Animated.View>
      </View>
    </Animated.View>
  );
}

const styles = StyleSheet.create({
  overlay: {
    ...StyleSheet.absoluteFillObject,
    zIndex: 9999,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "#050310",
  },
  centerStage: {
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: 24,
  },
  glowWrap: {
    position: "absolute",
    top: -47,
    alignItems: "center",
    justifyContent: "center",
  },
  emblemStage: {
    width: 196,
    height: 196,
    alignItems: "center",
    justifyContent: "center",
    marginBottom: 20,
  },
  ringLayer: {
    position: "absolute",
    alignItems: "center",
    justifyContent: "center",
  },
  logoTile: {
    width: 118,
    height: 118,
    borderRadius: 34,
    overflow: "hidden",
    borderWidth: 1.25,
    borderColor: "rgba(255, 255, 255, 0.16)",
    shadowColor: "#06b6d4",
    shadowOffset: { width: 0, height: 10 },
    shadowOpacity: 0.38,
    shadowRadius: 22,
    elevation: 12,
  },
  logoTileInner: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    padding: 18,
    backgroundColor: "rgba(11, 15, 30, 0.9)",
  },
  emblemImage: {
    width: 78,
    height: 70,
  },
  shimmerBeam: {
    position: "absolute",
    top: -30,
    bottom: -30,
    width: 48,
  },
  titleWrap: {
    alignItems: "center",
  },
  brandWordmark: {
    color: "#ffffff",
    fontSize: 34,
    fontWeight: "800",
    letterSpacing: 0.8,
  },
  accentRuleWrap: {
    width: 76,
    height: 3,
    borderRadius: 2,
    overflow: "hidden",
    marginTop: 10,
    marginBottom: 12,
  },
  accentRule: {
    flex: 1,
  },
  tagline: {
    color: "rgba(255, 255, 255, 0.58)",
    fontSize: 11,
    fontWeight: "700",
    letterSpacing: 1.5,
    textAlign: "center",
  },
});
