# phyphox_realtime.py
"""
Real-time activity recognition using phyphox app.
Pulls accelerometer data from phone → predicts activity → shows on dashboard.
Sends email summary to caretaker when session ends (Ctrl+C).

Run with:
    python src/phyphox_realtime.py
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import joblib
import requests
import smtplib
from collections import deque, Counter
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from scipy.stats import skew, kurtosis
from scipy.fft import rfft, rfftfreq

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
PHYPHOX_URL  = "http://192.0.0.4:8080"
POLL_RATE    = 0.02
WINDOW_SIZE  = 128

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR  = os.path.abspath(os.path.join(BASE_DIR, ".."))
MODELS_DIR   = os.path.join(PROJECT_DIR, "models")
STATE_FILE   = os.path.join(PROJECT_DIR, "data", "processed", "live_state.json")
EMAIL_CONFIG = os.path.join(PROJECT_DIR, "src", "email_config.json")
os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)

# ── Load Models ───────────────────────────────────────────────────────────────
print("Loading models...")
model = joblib.load(os.path.join(MODELS_DIR, "xgb_model.pkl"))
model.verbose = 0
scaler  = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
iso     = joblib.load(os.path.join(MODELS_DIR, "anomaly_model.pkl"))
print(f"✅ Models loaded | {len(encoder.classes_)} classes")

# ── Session Tracking ──────────────────────────────────────────────────────────
buffer           = deque(maxlen=WINDOW_SIZE)
sample_count     = 0
pred_count       = 0
activity_log     = []   # list of {time, activity, confidence, is_anomaly}
anomaly_events   = []   # list of anomaly timestamps
session_start    = datetime.now()


# ── Feature Extraction ────────────────────────────────────────────────────────

def time_features(signal):
    return [
        np.mean(signal), np.std(signal), np.var(signal),
        np.max(signal), np.min(signal),
        np.max(signal) - np.min(signal),
        np.median(signal),
        np.sqrt(np.mean(signal ** 2)),
        np.mean(np.abs(signal - np.mean(signal))),
        float(skew(signal)), float(kurtosis(signal)),
        np.percentile(signal, 25), np.percentile(signal, 75),
    ]

def freq_features(signal, fs=50.0):
    n        = len(signal)
    freqs    = rfftfreq(n, d=1.0 / fs)
    fft_vals = np.abs(rfft(signal))
    power    = fft_vals ** 2
    total    = np.sum(power) + 1e-10
    dom_freq = freqs[np.argmax(fft_vals[1:]) + 1] if len(fft_vals) > 1 else 0.0
    bands    = [(0, 5), (5, 15), (15, 25)]
    band_e   = [np.sum(power[(freqs >= lo) & (freqs < hi)]) / total
                for lo, hi in bands]
    return [dom_freq, np.sum(power) / n,
            -np.sum((power / total) * np.log(power / total + 1e-10)),
            *band_e]

def cross_features(window):
    x, y, z = window[:, 0], window[:, 1], window[:, 2]
    def safe_corr(a, b):
        c = np.corrcoef(a, b)[0, 1]
        return 0.0 if np.isnan(c) else float(c)
    svm = np.sqrt(x**2 + y**2 + z**2)
    return [safe_corr(x,y), safe_corr(x,z), safe_corr(y,z),
            np.mean(svm), np.std(svm), np.max(svm)]

def extract_features(window):
    feat = []
    for ch in range(window.shape[1]):
        feat.extend(time_features(window[:, ch]))
        feat.extend(freq_features(window[:, ch]))
    feat.extend(cross_features(window))
    return np.array(feat)


# ── Prediction ────────────────────────────────────────────────────────────────

def predict_window(window):
    import pandas as pd
    df       = pd.DataFrame(window, columns=["acc_x", "acc_y", "acc_z"])
    scaled   = scaler.transform(df)
    features = extract_features(scaled).reshape(1, -1)

    pred_enc   = model.predict(features)[0]
    pred_proba = model.predict_proba(features)[0]
    confidence = float(np.max(pred_proba))
    activity   = encoder.inverse_transform([pred_enc])[0]

    anom_score = float(iso.decision_function(features)[0])
    is_anomaly = anom_score < 0

    return {
        "activity":      activity,
        "confidence":    round(confidence * 100, 1),
        "anomaly_score": round(anom_score, 4),
        "is_anomaly":    bool(is_anomaly),
        "alert":         "ANOMALY DETECTED" if is_anomaly else None,
        "timestamp":     time.strftime("%H:%M:%S"),
        "samples":       sample_count,
        "predictions":   pred_count,
        "buffer_size":   len(buffer),
    }

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


# ── Email ─────────────────────────────────────────────────────────────────────

def load_email_config():
    if not os.path.exists(EMAIL_CONFIG):
        print(f"\n⚠️  Email config not found at: {EMAIL_CONFIG}")
        print("Create email_config.json to enable email reports.")
        return None
    with open(EMAIL_CONFIG) as f:
        return json.load(f)


def build_email_html(config, stats):
    """Build a beautiful HTML email report."""
    patient      = config.get("patient_name", "Patient")
    duration_min = stats["duration_sec"] / 60
    top_acts     = stats["top_activities"]

    # Activity rows for table
    act_rows = ""
    for act, count in top_acts:
        pct = round(count / stats["total_predictions"] * 100, 1) if stats["total_predictions"] > 0 else 0
        act_rows += f"""
        <tr>
            <td style="padding:10px 15px; border-bottom:1px solid #eee;">{act.replace('_',' ').title()}</td>
            <td style="padding:10px 15px; border-bottom:1px solid #eee; text-align:center;">{count}</td>
            <td style="padding:10px 15px; border-bottom:1px solid #eee; text-align:center;">{pct}%</td>
        </tr>"""

    # Anomaly section
    if stats["total_anomalies"] > 0:
        anomaly_section = f"""
        <div style="background:#fff3f3; border-left:4px solid #e74c3c; padding:15px; margin:20px 0; border-radius:4px;">
            <h3 style="color:#e74c3c; margin:0 0 8px;">⚠️ {stats['total_anomalies']} Anomalies Detected</h3>
            <p style="color:#666; margin:0;">Unusual movements were detected during this session. Please review if necessary.</p>
            <p style="color:#999; font-size:0.85em; margin:8px 0 0;">Times: {', '.join(stats['anomaly_times'][:5])}</p>
        </div>"""
    else:
        anomaly_section = """
        <div style="background:#f0fff4; border-left:4px solid #27ae60; padding:15px; margin:20px 0; border-radius:4px;">
            <h3 style="color:#27ae60; margin:0 0 8px;">✅ No Anomalies Detected</h3>
            <p style="color:#666; margin:0;">All activities were normal during this session.</p>
        </div>"""

    html = f"""
    <!DOCTYPE html>
    <html>
    <head><meta charset="UTF-8"></head>
    <body style="font-family: 'Segoe UI', Arial, sans-serif; background:#f5f5f5; margin:0; padding:20px;">

    <div style="max-width:600px; margin:0 auto; background:white; border-radius:12px; overflow:hidden; box-shadow:0 4px 20px rgba(0,0,0,0.1);">

        <!-- Header -->
        <div style="background:linear-gradient(135deg,#1e3c72,#2a5298); padding:30px; text-align:center; color:white;">
            <div style="font-size:3em; margin-bottom:10px;">👴</div>
            <h1 style="margin:0; font-size:1.5em;">Activity Monitoring Report</h1>
            <p style="margin:8px 0 0; opacity:0.85;">Patient: <b>{patient}</b></p>
            <p style="margin:5px 0 0; opacity:0.7; font-size:0.85em;">
                {stats['session_start']} → {stats['session_end']}
            </p>
        </div>

        <!-- Summary Stats -->
        <div style="display:grid; grid-template-columns:repeat(3,1fr); background:#f8f9fa; border-bottom:1px solid #eee;">
            <div style="padding:20px; text-align:center; border-right:1px solid #eee;">
                <div style="font-size:2em; font-weight:800; color:#2a5298;">{round(duration_min, 1)}</div>
                <div style="color:#666; font-size:0.85em; margin-top:4px;">Minutes Monitored</div>
            </div>
            <div style="padding:20px; text-align:center; border-right:1px solid #eee;">
                <div style="font-size:2em; font-weight:800; color:#2a5298;">{stats['total_predictions']}</div>
                <div style="color:#666; font-size:0.85em; margin-top:4px;">Total Predictions</div>
            </div>
            <div style="padding:20px; text-align:center;">
                <div style="font-size:2em; font-weight:800; color:{'#e74c3c' if stats['total_anomalies']>0 else '#27ae60'};">
                    {stats['total_anomalies']}
                </div>
                <div style="color:#666; font-size:0.85em; margin-top:4px;">Anomalies</div>
            </div>
        </div>

        <!-- Body -->
        <div style="padding:25px;">

            {anomaly_section}

            <!-- Top Activities Table -->
            <h2 style="color:#333; font-size:1.1em; margin:20px 0 12px;">📊 Activity Summary</h2>
            <table style="width:100%; border-collapse:collapse; font-size:0.9em;">
                <thead>
                    <tr style="background:#f8f9fa;">
                        <th style="padding:10px 15px; text-align:left; color:#666; font-weight:600;">Activity</th>
                        <th style="padding:10px 15px; text-align:center; color:#666; font-weight:600;">Count</th>
                        <th style="padding:10px 15px; text-align:center; color:#666; font-weight:600;">% of Session</th>
                    </tr>
                </thead>
                <tbody>{act_rows}</tbody>
            </table>

            <!-- Avg Confidence -->
            <div style="background:#f8f9fa; border-radius:8px; padding:15px; margin:20px 0;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="color:#666;">Average Prediction Confidence</span>
                    <span style="font-size:1.3em; font-weight:700; color:#2a5298;">{stats['avg_confidence']}%</span>
                </div>
            </div>

            <!-- Footer note -->
            <p style="color:#999; font-size:0.8em; margin-top:20px; text-align:center;">
                This report was automatically generated by the Elderly Activity Monitoring System.<br>
                Model: Random Forest · Accuracy: 88.87% · 26 activity classes
            </p>
        </div>

        <!-- Footer -->
        <div style="background:#f8f9fa; padding:15px; text-align:center; border-top:1px solid #eee;">
            <p style="color:#999; font-size:0.8em; margin:0;">
                Generated on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}
            </p>
        </div>

    </div>
    </body>
    </html>
    """
    return html


def send_email_report():
    """Send activity summary email to caretaker."""
    config = load_email_config()
    if not config:
        return

    if len(activity_log) == 0:
        print("⚠️  No activity data to send.")
        return

    print("\nPreparing email report...")

    # Build stats
    session_end  = datetime.now()
    duration_sec = (session_end - session_start).total_seconds()
    activities   = [e["activity"] for e in activity_log]
    confidences  = [e["confidence"] for e in activity_log]
    top_acts     = Counter(activities).most_common(8)
    anom_times   = [e["timestamp"] for e in activity_log if e["is_anomaly"]]

    stats = {
        "session_start":     session_start.strftime("%I:%M %p"),
        "session_end":       session_end.strftime("%I:%M %p"),
        "duration_sec":      duration_sec,
        "total_predictions": len(activity_log),
        "total_anomalies":   len(anomaly_events),
        "top_activities":    top_acts,
        "avg_confidence":    round(sum(confidences) / len(confidences), 1),
        "anomaly_times":     anom_times,
    }

    # Build email
    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"🏃 Activity Report — {config.get('patient_name','Patient')} — {datetime.now().strftime('%b %d, %Y')}"
    msg["From"]    = config["sender_email"]
    msg["To"]      = config["caretaker_email"]

    # Plain text fallback
    plain = f"""
Activity Monitoring Report
Patient: {config.get('patient_name','Patient')}
Session: {stats['session_start']} to {stats['session_end']}
Duration: {round(duration_sec/60, 1)} minutes
Total Predictions: {stats['total_predictions']}
Anomalies: {stats['total_anomalies']}
Avg Confidence: {stats['avg_confidence']}%

Top Activities:
{chr(10).join([f"  {act}: {count}" for act, count in top_acts])}
    """

    html = build_email_html(config, stats)

    msg.attach(MIMEText(plain, "plain"))
    msg.attach(MIMEText(html,  "html"))

    # Send via Gmail SMTP
    try:
        print(f"Sending email to {config['caretaker_email']}...")
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(config["sender_email"], config["sender_password"])
            server.sendmail(
                config["sender_email"],
                config["caretaker_email"],
                msg.as_string()
            )
        print(f"✅ Email sent successfully to {config['caretaker_email']}!")

    except smtplib.SMTPAuthenticationError:
        print("❌ Gmail authentication failed!")
        print("   Make sure you're using an App Password, not your regular password.")
        print("   Go to: https://myaccount.google.com/apppasswords")
    except Exception as e:
        print(f"❌ Failed to send email: {e}")


# ── phyphox API ───────────────────────────────────────────────────────────────

def get_phyphox_data():
    url  = f"{PHYPHOX_URL}/get?accX&accY&accZ"
    resp = requests.get(url, timeout=3)
    resp.raise_for_status()
    return resp.json()

def start_phyphox():
    try:
        requests.get(f"{PHYPHOX_URL}/control?cmd=start", timeout=3)
        print("✅ phyphox experiment started remotely")
    except:
        print("ℹ️  Start experiment manually on phone")

def check_phyphox():
    try:
        resp = requests.get(f"{PHYPHOX_URL}/get?accX", timeout=3)
        return resp.status_code == 200
    except:
        return False


# ── Main Loop ─────────────────────────────────────────────────────────────────

def run():
    global sample_count, pred_count

    print(f"\n{'='*55}")
    print(f"  Elderly Activity Monitor — phyphox Mode")
    print(f"{'='*55}")
    print(f"  Phone URL  : {PHYPHOX_URL}")
    print(f"  Window     : {WINDOW_SIZE} samples")
    print(f"  Email      : {'✅ Configured' if os.path.exists(EMAIL_CONFIG) else '⚠️  Not configured (create email_config.json)'}")
    print(f"{'='*55}\n")

    if not check_phyphox():
        print(f"❌ Cannot reach phyphox at {PHYPHOX_URL}")
        print("  1. Phone and PC on same WiFi?")
        print("  2. phyphox Remote Access ON?")
        print("  3. Experiment running (press ▶)?")
        sys.exit(1)

    print("✅ Connected to phyphox!")
    start_phyphox()

    print(f"\nPress Ctrl+C to stop and send email report.\n")
    print(f"{'─'*55}")
    print(f"{'Time':<10} {'Activity':<22} {'Conf':>6} {'Status':>12}")
    print(f"{'─'*55}")

    save_state({
        "activity": "starting...", "confidence": 0,
        "is_anomaly": False, "anomaly_score": 0,
        "alert": None, "timestamp": time.strftime("%H:%M:%S"),
        "samples": 0, "predictions": 0, "buffer_size": 0,
        "acc_x": 0, "acc_y": 0, "acc_z": 0,
    })

    consecutive_errors = 0

    try:
        while True:
            try:
                data      = get_phyphox_data()
                buf       = data.get("buffer", {})
                acc_x_buf = buf.get("accX", {}).get("buffer", [])
                acc_y_buf = buf.get("accY", {}).get("buffer", [])
                acc_z_buf = buf.get("accZ", {}).get("buffer", [])

                if not acc_x_buf:
                    time.sleep(POLL_RATE)
                    continue

                for i in range(len(acc_x_buf)):
                    x = float(acc_x_buf[i]) / 9.81
                    y = float(acc_y_buf[i]) / 9.81
                    z = float(acc_z_buf[i]) / 9.81
                    buffer.append([x, y, z])
                    sample_count += 1

                consecutive_errors = 0

                if len(buffer) == WINDOW_SIZE:
                    window     = np.array(buffer)
                    prediction = predict_window(window)
                    prediction.update({
                        "acc_x": round(float(acc_x_buf[-1]), 3),
                        "acc_y": round(float(acc_y_buf[-1]), 3),
                        "acc_z": round(float(acc_z_buf[-1]), 3),
                    })
                    save_state(prediction)
                    pred_count += 1

                    # Track for email report
                    activity_log.append({
                        "timestamp":  prediction["timestamp"],
                        "activity":   prediction["activity"],
                        "confidence": prediction["confidence"],
                        "is_anomaly": prediction["is_anomaly"],
                    })
                    if prediction["is_anomaly"]:
                        anomaly_events.append(prediction["timestamp"])

                    status = "⚠️  ANOMALY" if prediction["is_anomaly"] else "✅ Normal"
                    print(f"{prediction['timestamp']:<10} "
                          f"{prediction['activity'].upper():<22} "
                          f"{prediction['confidence']:>5}% "
                          f"{status:>12}")

                time.sleep(POLL_RATE)

            except requests.exceptions.ConnectionError:
                consecutive_errors += 1
                if consecutive_errors <= 3:
                    print(f"⚠️  Connection lost... retrying")
                if consecutive_errors > 10:
                    print("❌ Too many errors. Stopping.")
                    break
                time.sleep(1)

            except Exception as e:
                print(f"⚠️  Error: {e}")
                time.sleep(0.5)

    except KeyboardInterrupt:
        pass

    # ── Session End ───────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  Session Summary")
    print(f"{'='*55}")
    print(f"  Total samples    : {sample_count}")
    print(f"  Total predictions: {pred_count}")
    print(f"  Total anomalies  : {len(anomaly_events)}")
    if activity_log:
        from collections import Counter
        top = Counter(e["activity"] for e in activity_log).most_common(3)
        print(f"  Top activities   : {', '.join([f'{a}({c})' for a,c in top])}")
    print(f"{'='*55}")

    # Send email
    send_email_report()


if __name__ == "__main__":
    run()