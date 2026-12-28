import AsyncStorage from "@react-native-async-storage/async-storage";
import { useLocalSearchParams, useRouter } from "expo-router";
import { LinearGradient } from "expo-linear-gradient";
import {
  ArrowLeft,
  Check,
  CheckCircle2,
  ChevronRight,
  CreditCard,
  History,
  Info,
  Landmark,
  Search,
  ShieldCheck,
  Smartphone,
  X,
  Zap,
} from "lucide-react-native";
import React, { useEffect, useState } from "react";
import {
  ActivityIndicator,
  Modal,
  ScrollView,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from "react-native";
import { SafeAreaView } from "react-native-safe-area-context";
import { AuthBackground, C, depthShadow } from "../(auth)/login";
import { API_URL } from "../../utils/api";
import { formatReturn, returnColor } from "../../utils/format";

const GREEN = "#4ade80";
const AMBER = "#fbbf24";

type Fund = {
  id: number;
  scheme_code: number;
  name: string;
  category: string;
  subcategory?: string;
  nav: number | string;
  oneYearReturn?: number | string;
  rating?: number | string;
};

type PaymentMethodItem = {
  id: string;
  name: string;
  shortName: string;
  type: "UPI" | "UPI_MANUAL" | "NET_BANKING" | "CARD";
  icon: typeof Smartphone;
  subtitle: string;
  accent: string;
};

const AMOUNT_PRESETS = [1000, 2500, 5000, 10000, 25000, 50000];

const PAYMENT_METHODS: PaymentMethodItem[] = [
  { id: "UPI_GPAY", name: "Google Pay", shortName: "Google Pay", type: "UPI", icon: Smartphone, subtitle: "Demo UPI", accent: "#06b6d4" },
  { id: "UPI_PHONEPE", name: "PhonePe", shortName: "PhonePe", type: "UPI", icon: Smartphone, subtitle: "Demo UPI", accent: "#8b5cf6" },
  { id: "UPI_PAYTM", name: "Paytm UPI", shortName: "Paytm UPI", type: "UPI", icon: Smartphone, subtitle: "Demo UPI", accent: "#38bdf8" },
  { id: "UPI_CUSTOM", name: "Other UPI ID / VPA", shortName: "Other UPI ID", type: "UPI_MANUAL", icon: Zap, subtitle: "Enter VPA", accent: "#10b981" },
  { id: "NET_BANKING_HDFC", name: "HDFC NetBanking", shortName: "HDFC", type: "NET_BANKING", icon: Landmark, subtitle: "Demo Bank", accent: "#60a5fa" },
  { id: "NET_BANKING_SBI", name: "SBI NetBanking", shortName: "SBI", type: "NET_BANKING", icon: Landmark, subtitle: "Demo Bank", accent: "#38bdf8" },
  { id: "NET_BANKING_ICICI", name: "ICICI NetBanking", shortName: "ICICI", type: "NET_BANKING", icon: Landmark, subtitle: "Demo Bank", accent: "#a78bfa" },
  { id: "DEBIT_CARD", name: "Debit Card / RuPay", shortName: "Debit Card / RuPay", type: "CARD", icon: CreditCard, subtitle: "Visa • Mastercard • RuPay (Simulated)", accent: "#10b981" },
];

const UPI_METHODS = PAYMENT_METHODS.filter((m) => m.type === "UPI" || m.type === "UPI_MANUAL");
const BANK_METHODS = PAYMENT_METHODS.filter((m) => m.type === "NET_BANKING");
const CARD_METHODS = PAYMENT_METHODS.filter((m) => m.type === "CARD");

export default function InvestScreen() {
  const router = useRouter();
  const params = useLocalSearchParams<{ schemeCode?: string; amount?: string; at?: string }>();

  const [selectedFund, setSelectedFund] = useState<Fund | null>(null);
  const [loadingInitialFund, setLoadingInitialFund] = useState(false);

  // Search funds modal
  const [showFundSearch, setShowFundSearch] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<Fund[]>([]);
  const [searching, setSearching] = useState(false);

  // Amount
  const [amountStr, setAmountStr] = useState("5000");

  // Payment method
  const [selectedMethod, setSelectedMethod] = useState("UPI_GPAY");
  const [customUpiId, setCustomUpiId] = useState("");

  // Payment process modal
  const [processing, setProcessing] = useState(false);
  const [processStep, setProcessStep] = useState<"connecting" | "authorizing" | "confirming">("connecting");
  const [successData, setSuccessData] = useState<any | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Load fund if schemeCode was passed as query param, or fetch starter fund
  useEffect(() => {
    async function loadFund() {
      try {
        setLoadingInitialFund(true);
        const query = params.schemeCode ? `schemeCode=${params.schemeCode}` : "limit=1";
        const res = await fetch(`${API_URL}/api/funds?${query}`);
        if (res.ok) {
          const data = await res.json();
          if (data.funds && data.funds.length > 0) {
            setSelectedFund(data.funds[0]);
            setErrorMessage(null);
          } else if (params.schemeCode) {
            setSelectedFund(null);
            setErrorMessage("That fund is not available. Please choose a fund.");
          }
        }
      } catch (e) {
        console.error("Error loading fund:", e);
      } finally {
        setLoadingInitialFund(false);
      }
    }
    loadFund();
  }, [params.schemeCode, params.at]);

  // Seed the amount when another screen (e.g. the SIP calculator) passes one
  useEffect(() => {
    const seeded = Number(params.amount);
    if (Number.isFinite(seeded) && seeded > 0) setAmountStr(String(Math.round(seeded)));
  }, [params.amount, params.at]);

  // Search funds
  useEffect(() => {
    if (!searchQuery.trim() || searchQuery.length < 2) {
      setSearchResults([]);
      return;
    }
    const timer = setTimeout(async () => {
      try {
        setSearching(true);
        const res = await fetch(`${API_URL}/api/funds?q=${encodeURIComponent(searchQuery)}&limit=15`);
        if (res.ok) {
          const data = await res.json();
          setSearchResults(data.funds || []);
        }
      } catch (e) {
        console.error("Search error:", e);
      } finally {
        setSearching(false);
      }
    }, 250);
    return () => clearTimeout(timer);
  }, [searchQuery]);

  const amountNum = parseFloat(amountStr) || 0;
  const navNum = selectedFund ? parseFloat(String(selectedFund.nav)) || 10 : 10;
  const estimatedUnits = navNum > 0 ? (amountNum / navNum).toFixed(4) : "0.0000";
  const selectedMethodObj = PAYMENT_METHODS.find((m) => m.id === selectedMethod);

  async function handleProceedPayment() {
    if (!selectedFund) {
      setErrorMessage("Please select a mutual fund to invest in");
      return;
    }
    if (amountNum < 100) {
      setErrorMessage("Minimum investment amount is ₹100");
      return;
    }
    if (selectedMethod === "UPI_CUSTOM" && (!customUpiId.includes("@") || customUpiId.length < 4)) {
      setErrorMessage("Please enter a valid UPI ID (e.g. mobile@upi)");
      return;
    }

    setErrorMessage(null);
    setProcessing(true);
    setProcessStep("connecting");

    try {
      const token = await AsyncStorage.getItem("userToken");
      if (!token) {
        setProcessing(false);
        router.replace("/(auth)/login");
        return;
      }

      // Step 1: Simulated gateway handshake
      await new Promise((r) => setTimeout(r, 650));
      setProcessStep("authorizing");

      // Step 2: Simulated bank authorization
      await new Promise((r) => setTimeout(r, 750));
      setProcessStep("confirming");

      // Step 3: Record simulated investment on backend
      const res = await fetch(`${API_URL}/api/portfolio/invest`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          schemeCode: selectedFund.scheme_code,
          amount: amountNum,
          paymentMethod: selectedMethod,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Investment request failed");
      }

      await new Promise((r) => setTimeout(r, 400));
      setSuccessData({
        ...data,
        amount: amountNum,
        units: estimatedUnits,
        fundName: selectedFund.name,
        nav: navNum,
      });
    } catch (err: any) {
      console.error("Investment error:", err);
      setErrorMessage(err.message || "Failed to complete transaction");
      setProcessing(false);
    }
  }

  return (
    <View style={{ flex: 1, backgroundColor: C.bgBottom }}>
      <AuthBackground />
      <SafeAreaView style={{ flex: 1 }} edges={["top", "bottom"]}>
        {/* Header */}
        <View
          style={{
            flexDirection: "row",
            alignItems: "center",
            justifyContent: "space-between",
            paddingHorizontal: 20,
            paddingVertical: 14,
            borderBottomWidth: 1,
            borderBottomColor: C.cardEdge,
          }}
        >
          <TouchableOpacity
            onPress={() => router.back()}
            style={{
              width: 40,
              height: 40,
              borderRadius: 20,
              backgroundColor: C.input,
              alignItems: "center",
              justifyContent: "center",
              borderWidth: 1,
              borderColor: C.inputBorder,
            }}
          >
            <ArrowLeft size={20} color="#fff" />
          </TouchableOpacity>
          <View style={{ alignItems: "center" }}>
            <Text style={{ color: "#fff", fontSize: 17, fontWeight: "700" }}>Checkout (Simulated)</Text>
            <Text style={{ color: AMBER, fontSize: 10.5, fontWeight: "700", letterSpacing: 0.4, marginTop: 1 }}>
              DEMO MODE • NO REAL PAYMENT
            </Text>
          </View>
          <TouchableOpacity
            onPress={() => router.push("/transactions" as any)}
            style={{
              width: 40,
              height: 40,
              borderRadius: 20,
              backgroundColor: C.input,
              alignItems: "center",
              justifyContent: "center",
              borderWidth: 1,
              borderColor: C.inputBorder,
            }}
          >
            <History size={18} color={C.cyan} />
          </TouchableOpacity>
        </View>

        <ScrollView
          showsVerticalScrollIndicator={false}
          contentContainerStyle={{ paddingHorizontal: 20, paddingVertical: 18, paddingBottom: 40 }}
        >
          {/* Simulated Payment Disclosure Card */}
          <LinearGradient
            colors={["rgba(245, 158, 11, 0.14)", "rgba(139, 92, 246, 0.10)"]}
            start={{ x: 0, y: 0 }}
            end={{ x: 1, y: 1 }}
            style={{
              borderRadius: 18,
              borderWidth: 1,
              borderColor: "rgba(251, 191, 36, 0.35)",
              paddingHorizontal: 14,
              paddingVertical: 12,
              flexDirection: "row",
              alignItems: "center",
              gap: 12,
              marginBottom: 20,
            }}
          >
            <View
              style={{
                width: 34,
                height: 34,
                borderRadius: 11,
                backgroundColor: "rgba(251, 191, 36, 0.16)",
                borderWidth: 1,
                borderColor: "rgba(251, 191, 36, 0.35)",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <Info size={17} color={AMBER} />
            </View>
            <View style={{ flex: 1 }}>
              <Text style={{ color: AMBER, fontSize: 11.5, fontWeight: "800", letterSpacing: 0.4 }}>
                FAKE / SIMULATED PAYMENT ONLY
              </Text>
              <Text style={{ color: C.textMuted, fontSize: 11.5, lineHeight: 16, marginTop: 2 }}>
                No real bank debit or UPI payment is made. Units are recorded only in your app portfolio.
              </Text>
            </View>
          </LinearGradient>

          {/* Fund Selection Section */}
          <Text style={{ color: C.cyan, fontSize: 11, fontWeight: "700", letterSpacing: 1.2, marginBottom: 8 }}>
            SELECTED SCHEME
          </Text>

          {loadingInitialFund ? (
            <View
              style={{
                backgroundColor: C.card,
                padding: 24,
                borderRadius: 22,
                alignItems: "center",
                borderWidth: 1,
                borderColor: C.cardEdge,
                marginBottom: 20,
              }}
            >
              <ActivityIndicator size="small" color={C.pink} />
              <Text style={{ color: C.textMuted, fontSize: 12, marginTop: 8 }}>Loading scheme details...</Text>
            </View>
          ) : selectedFund ? (
            <View
              style={{
                backgroundColor: C.card,
                borderRadius: 22,
                borderWidth: 1,
                borderColor: C.cardEdge,
                padding: 16,
                marginBottom: 20,
                ...depthShadow("sm"),
              }}
            >
              <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 12 }}>
                <View style={{ flex: 1, marginRight: 12 }}>
                  <View
                    style={{
                      alignSelf: "flex-start",
                      paddingHorizontal: 8,
                      paddingVertical: 3,
                      borderRadius: 8,
                      backgroundColor: "rgba(139, 92, 246, 0.16)",
                      borderWidth: 1,
                      borderColor: "rgba(139, 92, 246, 0.35)",
                      marginBottom: 7,
                    }}
                  >
                    <Text style={{ color: "#c4b5fd", fontSize: 10, fontWeight: "700" }}>
                      {selectedFund.category} • Direct Growth
                    </Text>
                  </View>
                  <Text style={{ color: "#fff", fontSize: 15, fontWeight: "700", lineHeight: 21 }} numberOfLines={2}>
                    {selectedFund.name}
                  </Text>
                </View>
                <TouchableOpacity
                  onPress={() => setShowFundSearch(true)}
                  style={{
                    backgroundColor: "rgba(6, 182, 212, 0.12)",
                    paddingHorizontal: 12,
                    paddingVertical: 6,
                    borderRadius: 999,
                    borderWidth: 1,
                    borderColor: "rgba(6, 182, 212, 0.35)",
                  }}
                >
                  <Text style={{ color: C.cyan, fontSize: 11, fontWeight: "700" }}>Change</Text>
                </TouchableOpacity>
              </View>

              <View
                style={{
                  flexDirection: "row",
                  justifyContent: "space-between",
                  paddingTop: 12,
                  borderTopWidth: 1,
                  borderTopColor: C.inputBorder,
                }}
              >
                <View>
                  <Text style={{ color: C.textFaint, fontSize: 11, marginBottom: 2 }}>Current NAV</Text>
                  <Text style={{ color: "#fff", fontWeight: "700", fontSize: 14 }}>
                    ₹{parseFloat(String(selectedFund.nav || 0)).toFixed(4)}
                  </Text>
                </View>
                {selectedFund.oneYearReturn != null && (
                  <View style={{ alignItems: "flex-end" }}>
                    <Text style={{ color: C.textFaint, fontSize: 11, marginBottom: 2 }}>1Y Return</Text>
                    <Text style={{ color: returnColor(selectedFund.oneYearReturn), fontWeight: "700", fontSize: 14 }}>
                      {formatReturn(selectedFund.oneYearReturn)}
                    </Text>
                  </View>
                )}
              </View>
            </View>
          ) : (
            <TouchableOpacity
              onPress={() => setShowFundSearch(true)}
              style={{
                backgroundColor: C.card,
                padding: 18,
                borderRadius: 22,
                borderWidth: 1,
                borderColor: C.cardEdge,
                flexDirection: "row",
                alignItems: "center",
                justifyContent: "space-between",
                marginBottom: 20,
              }}
            >
              <View style={{ flexDirection: "row", alignItems: "center", gap: 12 }}>
                <Search size={20} color={C.cyan} />
                <Text style={{ color: C.textMuted, fontSize: 14 }}>Search and select a mutual fund...</Text>
              </View>
              <ChevronRight size={18} color={C.textMuted} />
            </TouchableOpacity>
          )}

          {/* Investment Amount Input */}
          <Text style={{ color: C.cyan, fontSize: 11, fontWeight: "700", letterSpacing: 1.2, marginBottom: 8 }}>
            INVESTMENT AMOUNT
          </Text>

          <View
            style={{
              backgroundColor: C.card,
              borderRadius: 22,
              borderWidth: 1,
              borderColor: C.cardEdge,
              padding: 18,
              marginBottom: 14,
              ...depthShadow("sm"),
            }}
          >
            <View
              style={{
                flexDirection: "row",
                alignItems: "center",
                backgroundColor: C.input,
                borderWidth: 1,
                borderColor: C.inputBorder,
                borderRadius: 16,
                paddingHorizontal: 14,
                paddingVertical: 10,
                marginBottom: 14,
              }}
            >
              <Text style={{ color: C.cyan, fontSize: 28, fontWeight: "700", marginRight: 8 }}>₹</Text>
              <TextInput
                keyboardType="numeric"
                value={amountStr}
                onChangeText={setAmountStr}
                placeholder="5000"
                placeholderTextColor={C.textFaint}
                style={{
                  flex: 1,
                  color: "#fff",
                  fontSize: 28,
                  fontWeight: "700",
                  padding: 0,
                }}
              />
            </View>

            {/* Amount Presets */}
            <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 8 }}>
              {AMOUNT_PRESETS.map((p) => {
                const isSelected = amountNum === p;
                return (
                  <TouchableOpacity
                    key={p}
                    onPress={() => setAmountStr(String(p))}
                    style={{
                      paddingHorizontal: 12,
                      paddingVertical: 7,
                      borderRadius: 999,
                      backgroundColor: isSelected ? "rgba(139, 92, 246, 0.25)" : C.input,
                      borderWidth: 1,
                      borderColor: isSelected ? C.pink : C.inputBorder,
                    }}
                  >
                    <Text
                      style={{
                        color: isSelected ? "#fff" : C.textMuted,
                        fontSize: 12,
                        fontWeight: isSelected ? "700" : "500",
                      }}
                    >
                      ₹{p.toLocaleString("en-IN")}
                    </Text>
                  </TouchableOpacity>
                );
              })}
            </View>
          </View>

          {/* Order Breakdown Card */}
          <LinearGradient
            colors={["rgba(139, 92, 246, 0.10)", "rgba(6, 182, 212, 0.08)"]}
            start={{ x: 0, y: 0 }}
            end={{ x: 1, y: 1 }}
            style={{
              borderRadius: 20,
              borderWidth: 1,
              borderColor: C.cardEdge,
              padding: 16,
              marginBottom: 24,
              gap: 9,
            }}
          >
            <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
              <Text style={{ color: C.textMuted, fontSize: 12.5 }}>Estimated Units Allotted</Text>
              <Text style={{ color: C.cyan, fontSize: 15, fontWeight: "700" }}>{estimatedUnits} units</Text>
            </View>
            <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
              <Text style={{ color: C.textFaint, fontSize: 12 }}>Applicable NAV</Text>
              <Text style={{ color: "#fff", fontSize: 12.5, fontWeight: "600" }}>₹{navNum.toFixed(4)} {"(Today's NAV)"}</Text>
            </View>
            <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
              <Text style={{ color: C.textFaint, fontSize: 12 }}>Platform Fee & Charges</Text>
              <Text style={{ color: GREEN, fontSize: 12.5, fontWeight: "700" }}>₹0 (Free)</Text>
            </View>
            <View
              style={{
                flexDirection: "row",
                justifyContent: "space-between",
                alignItems: "center",
                paddingTop: 9,
                borderTopWidth: 1,
                borderTopColor: "rgba(255,255,255,0.06)",
              }}
            >
              <Text style={{ color: C.textFaint, fontSize: 12 }}>Checkout Mode</Text>
              <View
                style={{
                  backgroundColor: "rgba(251, 191, 36, 0.14)",
                  borderWidth: 1,
                  borderColor: "rgba(251, 191, 36, 0.35)",
                  paddingHorizontal: 8,
                  paddingVertical: 3,
                  borderRadius: 999,
                }}
              >
                <Text style={{ color: AMBER, fontSize: 10.5, fontWeight: "700" }}>Simulated • No Debit</Text>
              </View>
            </View>
          </LinearGradient>

          {/* Payment Method Selector */}
          <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", marginBottom: 12 }}>
            <Text style={{ color: C.cyan, fontSize: 11, fontWeight: "700", letterSpacing: 1.2 }}>
              SIMULATED PAYMENT METHOD
            </Text>
            <Text style={{ color: AMBER, fontSize: 10.5, fontWeight: "700" }}>Demo Only</Text>
          </View>

          {/* UPI Quick Grid (2 columns) */}
          <Text style={{ color: C.textFaint, fontSize: 11, fontWeight: "600", marginBottom: 8 }}>
            UPI APPS (SIMULATED)
          </Text>
          <View style={{ flexDirection: "row", flexWrap: "wrap", justifyContent: "space-between", rowGap: 10, marginBottom: 14 }}>
            {UPI_METHODS.map((method) => {
              const active = selectedMethod === method.id;
              const Icon = method.icon;
              return (
                <TouchableOpacity
                  key={method.id}
                  onPress={() => setSelectedMethod(method.id)}
                  activeOpacity={0.85}
                  style={{
                    width: "48.5%",
                    backgroundColor: active ? "rgba(139, 92, 246, 0.16)" : C.card,
                    borderWidth: 1,
                    borderColor: active ? C.pink : C.cardEdge,
                    borderRadius: 18,
                    padding: 12,
                    flexDirection: "row",
                    alignItems: "center",
                    justifyContent: "space-between",
                  }}
                >
                  <View style={{ flexDirection: "row", alignItems: "center", gap: 10, flex: 1 }}>
                    <View
                      style={{
                        width: 34,
                        height: 34,
                        borderRadius: 11,
                        backgroundColor: active ? method.accent : C.input,
                        borderWidth: 1,
                        borderColor: active ? "rgba(255,255,255,0.2)" : C.inputBorder,
                        alignItems: "center",
                        justifyContent: "center",
                      }}
                    >
                      <Icon size={16} color={active ? "#fff" : method.accent} />
                    </View>
                    <View style={{ flex: 1 }}>
                      <Text style={{ color: "#fff", fontWeight: "600", fontSize: 12.5 }} numberOfLines={1}>
                        {method.shortName}
                      </Text>
                      <Text style={{ color: C.textFaint, fontSize: 10 }}>{method.subtitle}</Text>
                    </View>
                  </View>
                  {active && (
                    <View
                      style={{
                        width: 18,
                        height: 18,
                        borderRadius: 9,
                        backgroundColor: C.pink,
                        alignItems: "center",
                        justifyContent: "center",
                        marginLeft: 4,
                      }}
                    >
                      <Check size={11} color="#fff" strokeWidth={3} />
                    </View>
                  )}
                </TouchableOpacity>
              );
            })}
          </View>

          {selectedMethod === "UPI_CUSTOM" && (
            <View
              style={{
                backgroundColor: C.card,
                borderRadius: 18,
                borderWidth: 1,
                borderColor: "rgba(16, 185, 129, 0.35)",
                padding: 14,
                marginBottom: 14,
              }}
            >
              <Text style={{ color: C.textMuted, fontSize: 12, marginBottom: 8 }}>
                Enter demo VPA / UPI ID (no charge):
              </Text>
              <TextInput
                value={customUpiId}
                onChangeText={setCustomUpiId}
                placeholder="e.g. demo@okaxis"
                placeholderTextColor={C.textFaint}
                autoCapitalize="none"
                style={{
                  backgroundColor: C.input,
                  borderWidth: 1,
                  borderColor: C.inputBorder,
                  borderRadius: 12,
                  paddingHorizontal: 14,
                  paddingVertical: 10,
                  color: "#fff",
                  fontSize: 14,
                }}
              />
            </View>
          )}

          {/* NetBanking 3-Tile Row */}
          <Text style={{ color: C.textFaint, fontSize: 11, fontWeight: "600", marginBottom: 8 }}>
            NETBANKING (SIMULATED)
          </Text>
          <View style={{ flexDirection: "row", gap: 8, marginBottom: 14 }}>
            {BANK_METHODS.map((method) => {
              const active = selectedMethod === method.id;
              const Icon = method.icon;
              return (
                <TouchableOpacity
                  key={method.id}
                  onPress={() => setSelectedMethod(method.id)}
                  activeOpacity={0.85}
                  style={{
                    flex: 1,
                    backgroundColor: active ? "rgba(6, 182, 212, 0.14)" : C.card,
                    borderWidth: 1,
                    borderColor: active ? C.cyan : C.cardEdge,
                    borderRadius: 16,
                    paddingVertical: 12,
                    paddingHorizontal: 8,
                    alignItems: "center",
                    gap: 6,
                  }}
                >
                  <View
                    style={{
                      width: 32,
                      height: 32,
                      borderRadius: 10,
                      backgroundColor: active ? C.cyan : C.input,
                      alignItems: "center",
                      justifyContent: "center",
                    }}
                  >
                    <Icon size={16} color={active ? "#050310" : method.accent} />
                  </View>
                  <Text style={{ color: "#fff", fontWeight: "700", fontSize: 12 }}>{method.shortName}</Text>
                  <Text style={{ color: C.textFaint, fontSize: 10 }}>{method.subtitle}</Text>
                </TouchableOpacity>
              );
            })}
          </View>

          {/* Debit Card Option */}
          <Text style={{ color: C.textFaint, fontSize: 11, fontWeight: "600", marginBottom: 8 }}>
            CARDS (SIMULATED)
          </Text>
          <View style={{ gap: 10, marginBottom: 24 }}>
            {CARD_METHODS.map((method) => {
              const active = selectedMethod === method.id;
              const Icon = method.icon;
              return (
                <TouchableOpacity
                  key={method.id}
                  onPress={() => setSelectedMethod(method.id)}
                  activeOpacity={0.85}
                  style={{
                    backgroundColor: active ? "rgba(16, 185, 129, 0.14)" : C.card,
                    borderWidth: 1,
                    borderColor: active ? C.emerald : C.cardEdge,
                    borderRadius: 18,
                    padding: 14,
                    flexDirection: "row",
                    alignItems: "center",
                    justifyContent: "space-between",
                  }}
                >
                  <View style={{ flexDirection: "row", alignItems: "center", gap: 12, flex: 1 }}>
                    <View
                      style={{
                        width: 36,
                        height: 36,
                        borderRadius: 11,
                        backgroundColor: active ? C.emerald : C.input,
                        alignItems: "center",
                        justifyContent: "center",
                      }}
                    >
                      <Icon size={17} color={active ? "#050310" : C.emerald} />
                    </View>
                    <View style={{ flex: 1 }}>
                      <Text style={{ color: "#fff", fontWeight: "600", fontSize: 13.5 }}>{method.name}</Text>
                      <Text style={{ color: C.textFaint, fontSize: 11 }}>{method.subtitle}</Text>
                    </View>
                  </View>

                  <View
                    style={{
                      width: 20,
                      height: 20,
                      borderRadius: 10,
                      borderWidth: 2,
                      borderColor: active ? C.emerald : C.textFaint,
                      alignItems: "center",
                      justifyContent: "center",
                    }}
                  >
                    {active && <View style={{ width: 10, height: 10, borderRadius: 5, backgroundColor: C.emerald }} />}
                  </View>
                </TouchableOpacity>
              );
            })}
          </View>

          {errorMessage && (
            <View
              style={{
                backgroundColor: "rgba(239, 68, 68, 0.14)",
                borderWidth: 1,
                borderColor: "rgba(248, 113, 113, 0.4)",
                padding: 14,
                borderRadius: 16,
                marginBottom: 16,
              }}
            >
              <Text style={{ color: "#f87171", fontSize: 13, fontWeight: "600" }}>{errorMessage}</Text>
            </View>
          )}

          {/* Simulated Checkout CTA */}
          <TouchableOpacity
            onPress={handleProceedPayment}
            activeOpacity={0.85}
            style={{ borderRadius: 22, overflow: "hidden", ...depthShadow("md") }}
          >
            <LinearGradient
              colors={["#8b5cf6", "#06b6d4", "#10b981"]}
              start={{ x: 0, y: 0 }}
              end={{ x: 1, y: 1 }}
              style={{
                paddingVertical: 17,
                alignItems: "center",
                justifyContent: "center",
                flexDirection: "row",
                gap: 8,
              }}
            >
              <ShieldCheck size={20} color="#fff" />
              <Text style={{ color: "#fff", fontSize: 15.5, fontWeight: "700" }}>
                Simulate ₹{amountNum.toLocaleString("en-IN")} Payment
              </Text>
            </LinearGradient>
          </TouchableOpacity>
          <Text style={{ color: C.textFaint, fontSize: 11, textAlign: "center", marginTop: 10 }}>
            Simulated transaction only — no real money will be charged.
          </Text>
        </ScrollView>

        {/* Modal 1: Fund Search Modal */}
        <Modal visible={showFundSearch} animationType="slide" transparent>
          <View style={{ flex: 1, backgroundColor: "rgba(0,0,0,0.85)", justifyContent: "flex-end" }}>
            <View
              style={{
                backgroundColor: "#0a0f1d",
                borderTopLeftRadius: 30,
                borderTopRightRadius: 30,
                borderTopWidth: 1,
                borderColor: C.cardEdge,
                paddingTop: 20,
                paddingHorizontal: 20,
                height: "80%",
              }}
            >
              <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", marginBottom: 16 }}>
                <Text style={{ color: "#fff", fontSize: 18, fontWeight: "700" }}>Select Fund</Text>
                <TouchableOpacity
                  onPress={() => setShowFundSearch(false)}
                  style={{
                    width: 36,
                    height: 36,
                    borderRadius: 18,
                    backgroundColor: C.input,
                    alignItems: "center",
                    justifyContent: "center",
                  }}
                >
                  <X size={18} color="#fff" />
                </TouchableOpacity>
              </View>

              {/* Search input */}
              <View
                style={{
                  backgroundColor: C.input,
                  borderWidth: 1,
                  borderColor: C.inputBorder,
                  borderRadius: 16,
                  flexDirection: "row",
                  alignItems: "center",
                  paddingHorizontal: 14,
                  paddingVertical: 10,
                  marginBottom: 16,
                }}
              >
                <Search size={18} color={C.textMuted} style={{ marginRight: 10 }} />
                <TextInput
                  value={searchQuery}
                  onChangeText={setSearchQuery}
                  placeholder="Search funds by name or AMC..."
                  placeholderTextColor={C.textFaint}
                  autoFocus
                  style={{ flex: 1, color: "#fff", fontSize: 14, padding: 0 }}
                />
                {searching && <ActivityIndicator size="small" color={C.cyan} />}
              </View>

              <ScrollView keyboardShouldPersistTaps="handled" showsVerticalScrollIndicator={false}>
                {searchResults.length > 0 ? (
                  searchResults.map((fund) => (
                    <TouchableOpacity
                      key={fund.scheme_code}
                      onPress={() => {
                        setSelectedFund(fund);
                        setShowFundSearch(false);
                      }}
                      style={{
                        paddingVertical: 14,
                        borderBottomWidth: 1,
                        borderBottomColor: C.cardEdge,
                      }}
                    >
                      <Text style={{ color: "#fff", fontSize: 14, fontWeight: "600", marginBottom: 4 }}>
                        {fund.name}
                      </Text>
                      <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
                        <Text style={{ color: C.cyan, fontSize: 11, fontWeight: "600" }}>{fund.category}</Text>
                        <Text style={{ color: C.textFaint, fontSize: 11 }}>•</Text>
                        <Text style={{ color: C.textMuted, fontSize: 11 }}>NAV: ₹{parseFloat(String(fund.nav || 0)).toFixed(2)}</Text>
                      </View>
                    </TouchableOpacity>
                  ))
                ) : (
                  <View style={{ alignItems: "center", paddingTop: 40 }}>
                    <Text style={{ color: C.textMuted, fontSize: 13 }}>
                      {searchQuery.length < 2 ? "Type to search mutual funds" : "No matching funds found"}
                    </Text>
                  </View>
                )}
              </ScrollView>
            </View>
          </View>
        </Modal>

        {/* Modal 2: Simulated Payment Gateway Processing & Receipt */}
        <Modal visible={processing || !!successData} transparent animationType="fade">
          <View
            style={{
              flex: 1,
              backgroundColor: "rgba(0,0,0,0.92)",
              alignItems: "center",
              justifyContent: "center",
              paddingHorizontal: 24,
            }}
          >
            {processing && !successData && (
              <View
                style={{
                  width: "100%",
                  backgroundColor: "#0d1324",
                  borderRadius: 28,
                  borderWidth: 1,
                  borderColor: C.cardEdge,
                  padding: 26,
                  alignItems: "center",
                  ...depthShadow("lg"),
                }}
              >
                <View
                  style={{
                    backgroundColor: "rgba(251, 191, 36, 0.14)",
                    borderWidth: 1,
                    borderColor: "rgba(251, 191, 36, 0.35)",
                    paddingHorizontal: 10,
                    paddingVertical: 4,
                    borderRadius: 999,
                    marginBottom: 18,
                  }}
                >
                  <Text style={{ color: AMBER, fontSize: 10.5, fontWeight: "800", letterSpacing: 0.6 }}>
                    SIMULATED GATEWAY • NO REAL CHARGE
                  </Text>
                </View>

                <ActivityIndicator size="large" color={C.cyan} style={{ marginBottom: 18 }} />
                <Text style={{ color: "#fff", fontSize: 18, fontWeight: "700", marginBottom: 6, textAlign: "center" }}>
                  {processStep === "connecting"
                    ? "Opening Demo Payment..."
                    : processStep === "authorizing"
                    ? "Simulating Approval..."
                    : "Recording Demo Units..."}
                </Text>
                <Text style={{ color: C.textMuted, fontSize: 12, textAlign: "center", marginBottom: 18, lineHeight: 17 }}>
                  Fake checkout via {selectedMethodObj?.name || selectedMethod}. No money leaves your bank.
                </Text>

                {/* Step Indicators */}
                <View style={{ flexDirection: "row", width: "100%", justifyContent: "space-between", marginBottom: 10 }}>
                  {[
                    { key: "connecting", label: "Gateway" },
                    { key: "authorizing", label: "Approval" },
                    { key: "confirming", label: "Units" },
                  ].map((s, idx) => {
                    const active =
                      processStep === s.key ||
                      (processStep === "authorizing" && idx === 0) ||
                      processStep === "confirming";
                    return (
                      <Text
                        key={s.key}
                        style={{
                          color: active ? C.cyan : C.textFaint,
                          fontSize: 11,
                          fontWeight: active ? "700" : "500",
                        }}
                      >
                        {idx + 1}. {s.label}
                      </Text>
                    );
                  })}
                </View>

                <View
                  style={{
                    width: "100%",
                    height: 5,
                    backgroundColor: C.input,
                    borderRadius: 3,
                    overflow: "hidden",
                  }}
                >
                  <LinearGradient
                    colors={["#8b5cf6", "#06b6d4", "#10b981"]}
                    start={{ x: 0, y: 0 }}
                    end={{ x: 1, y: 0 }}
                    style={{
                      width: processStep === "connecting" ? "33%" : processStep === "authorizing" ? "68%" : "96%",
                      height: "100%",
                    }}
                  />
                </View>
              </View>
            )}

            {successData && (
              <View
                style={{
                  width: "100%",
                  backgroundColor: "#0d1324",
                  borderRadius: 28,
                  borderWidth: 1,
                  borderColor: C.cardEdge,
                  padding: 26,
                  alignItems: "center",
                  ...depthShadow("lg"),
                }}
              >
                <View
                  style={{
                    backgroundColor: "rgba(251, 191, 36, 0.14)",
                    borderWidth: 1,
                    borderColor: "rgba(251, 191, 36, 0.35)",
                    paddingHorizontal: 10,
                    paddingVertical: 4,
                    borderRadius: 999,
                    marginBottom: 16,
                  }}
                >
                  <Text style={{ color: AMBER, fontSize: 10, fontWeight: "800", letterSpacing: 0.6 }}>
                    SIMULATED RECEIPT • NOT A REAL PAYMENT
                  </Text>
                </View>

                <View
                  style={{
                    width: 60,
                    height: 60,
                    borderRadius: 30,
                    backgroundColor: "rgba(74,222,128,0.15)",
                    borderWidth: 1,
                    borderColor: "rgba(74,222,128,0.35)",
                    alignItems: "center",
                    justifyContent: "center",
                    marginBottom: 14,
                  }}
                >
                  <CheckCircle2 size={32} color={GREEN} />
                </View>

                <Text style={{ color: "#fff", fontSize: 20, fontWeight: "700", marginBottom: 4 }}>
                  Simulated Payment Complete
                </Text>
                <Text style={{ color: C.textMuted, fontSize: 13, textAlign: "center", marginBottom: 18 }}>
                  ₹{successData.amount.toLocaleString("en-IN")} demo order recorded in {successData.fundName}
                </Text>

                {/* Receipt Card */}
                <View
                  style={{
                    width: "100%",
                    backgroundColor: C.input,
                    borderRadius: 18,
                    borderWidth: 1,
                    borderColor: C.inputBorder,
                    padding: 16,
                    gap: 10,
                    marginBottom: 22,
                  }}
                >
                  <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                    <Text style={{ color: C.textFaint, fontSize: 12 }}>Units Recorded</Text>
                    <Text style={{ color: C.cyan, fontWeight: "700", fontSize: 13 }}>{successData.units} Units</Text>
                  </View>
                  <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                    <Text style={{ color: C.textFaint, fontSize: 12 }}>Allotment NAV</Text>
                    <Text style={{ color: "#fff", fontWeight: "600", fontSize: 13 }}>₹{successData.nav.toFixed(4)}</Text>
                  </View>
                  <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                    <Text style={{ color: C.textFaint, fontSize: 12 }}>Demo Ref</Text>
                    <Text style={{ color: C.textMuted, fontSize: 12 }}>SIM-{successData.transaction?.id || Date.now()}</Text>
                  </View>
                  <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                    <Text style={{ color: C.textFaint, fontSize: 12 }}>Payment Method</Text>
                    <Text style={{ color: "#fff", fontWeight: "600", fontSize: 12 }}>
                      {selectedMethodObj?.name || selectedMethod}
                    </Text>
                  </View>
                  <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                    <Text style={{ color: C.textFaint, fontSize: 12 }}>Charge Status</Text>
                    <Text style={{ color: AMBER, fontWeight: "700", fontSize: 12 }}>Fake / No Real Charge</Text>
                  </View>
                </View>

                <View style={{ width: "100%", gap: 10 }}>
                  <TouchableOpacity
                    onPress={() => {
                      setSuccessData(null);
                      setProcessing(false);
                      router.replace("/portfolio" as any);
                    }}
                    style={{
                      borderRadius: 16,
                      overflow: "hidden",
                    }}
                  >
                    <LinearGradient
                      colors={["#8b5cf6", "#06b6d4", "#10b981"]}
                      start={{ x: 0, y: 0 }}
                      end={{ x: 1, y: 0 }}
                      style={{ paddingVertical: 14, alignItems: "center" }}
                    >
                      <Text style={{ color: "#fff", fontSize: 15, fontWeight: "700" }}>Go to My Portfolio</Text>
                    </LinearGradient>
                  </TouchableOpacity>

                  <TouchableOpacity
                    onPress={() => {
                      setSuccessData(null);
                      setProcessing(false);
                      router.replace("/transactions" as any);
                    }}
                    style={{
                      paddingVertical: 14,
                      alignItems: "center",
                      backgroundColor: C.input,
                      borderRadius: 16,
                      borderWidth: 1,
                      borderColor: C.inputBorder,
                    }}
                  >
                    <Text style={{ color: C.textMuted, fontSize: 14, fontWeight: "600" }}>View Transaction History</Text>
                  </TouchableOpacity>
                </View>
              </View>
            )}
          </View>
        </Modal>
      </SafeAreaView>
    </View>
  );
}
