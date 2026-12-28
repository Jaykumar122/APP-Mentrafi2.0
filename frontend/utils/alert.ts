import { Alert, AlertButton, Platform } from "react-native";

// Alert.alert does nothing on web, so use the browser's own dialogs there.
// With two or more buttons, OK runs the first non-cancel button.
export function showAlert(title: string, message: string, buttons?: AlertButton[]) {
  if (Platform.OS !== "web") {
    Alert.alert(title, message, buttons);
    return;
  }
  const text = `${title}\n\n${message}`;
  if (!buttons || buttons.length < 2) {
    window.alert(text);
    buttons?.[0]?.onPress?.();
    return;
  }
  const accepted = window.confirm(text);
  buttons.find((b) => (b.style === "cancel") !== accepted)?.onPress?.();
}
