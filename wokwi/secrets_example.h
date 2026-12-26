/*
 * secrets_example.h — copy to secrets.h and fill in your own values.
 * secrets.h is listed in .gitignore so keys never reach GitHub.
 */
#pragma once

// Wi-Fi. In Wokwi use the built-in open gateway "Wokwi-GUEST".
#define WIFI_SSID      "Wokwi-GUEST"
#define WIFI_PASSWORD  ""

// ThingSpeak: Channels > (your channel) > API Keys > Write API Key
#define THINGSPEAK_WRITE_KEY "PASTE_YOUR_WRITE_API_KEY_HERE"

// Node identifier sent with each upload (no personal or location data).
#define NODE_ID "WF-NODE-01"

// Root CA certificate (PEM) of api.thingspeak.com for verified TLS.
// Leave empty to fall back to encrypted-but-unverified TLS (lab use only;
// see the report, Section 5.3).
static const char THINGSPEAK_ROOT_CA[] = "";
