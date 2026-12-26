# Wildfire Early-Warning Edge Node (ESP32-S3 + TinyML + ThingSpeak)

AI for IoT (EdgeAI) assignment, MSc Artificial Intelligence Technology with Advanced Practice, Northumbria University London.
Author: Lalataaksh S

**Live simulation:** https://wokwi.com/projects/484470126827287553  
**Cloud dashboard:** ThingSpeak channel 3629558 (private; see `evidence/thingspeak_dashboard.png`)  
**Report:** submitted separately through the university portal (not published here)

A low-cost sensor node that fuses humidity, gas (TVOC, eCO2, raw H2, raw ethanol) and PM2.5 readings. After a 30 s
self-calibration it runs a 257-parameter neural network **on the ESP32-S3** every second, raises a debounced local alarm
(LEDs, buzzer, OLED) backed by an independent heat-detector rule, and streams summarised data to **ThingSpeak** over HTTPS.

## Key results
| | |
|---|---|
| Data audit | 49 % of the Kaggle smoke dataset is duplicated recordings with an altered temperature column |
| Random split (as in the literature) | Random forest F1 1.000, MLP F1 0.997 (inflated by leakage) |
| Blocked time split (primary) | MLP recall 0.995, F1 0.921; mean F1 0.980 ± 0.029 over five splits |
| Unseen recording | All models fail (AUC 0.43–0.56); no cross-site generalisation claimed |
| On device | median 0.46 ms per inference; device matches Colab within 4.8e-7; alarm confirmed in 2.0 s |
| Cloud | 9/9 ThingSpeak uploads acknowledged (HTTP 200, ~2.9 s each) |
| Integration testing | 11 tests; one buzzer/DHT22 fault found and fixed (fault-tolerant sensor fallback) |

## Repository layout
| Folder | Contents |
|---|---|
| `colab/` | Training notebook, device-log analysis (`analyse_device_log.py`), parity test (`replay_parity_test.c`), false-alarm analysis |
| `wokwi/` | `sketch.ino`, `fire_model.h`, `model_params.h`, `test_vectors.h`, `diagram.json`, `libraries.txt`, `secrets_example.h` |
| `evidence/` | Colab outputs, Wokwi screenshots, ThingSpeak dashboard, serial log and its Python analysis, report diagrams |

## Quick start
1. **Train (optional):** open `colab/WildfireNode_TinyML_Training.ipynb` in Google Colab, then choose *Runtime > Run all*.
2. **Simulate:** create an ESP32-S3 project on wokwi.com and upload every file in `wokwi/`.
   Rename `secrets_example.h` to `secrets.h` and add your ThingSpeak Write API key.
3. **Run:** wait 30 s for calibration, then move the sliders or the DHT22 values.
   Press **REPLAY** for the on-device parity test and **SILENCE** to mute the buzzer.

The full user guide is in Appendix A of the submitted report.

## Security note
`secrets.h` is excluded by `.gitignore`. Never commit API keys.
