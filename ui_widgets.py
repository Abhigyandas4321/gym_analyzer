"""
Reusable UI widgets for the Gym Pose Estimator.
Draws overlay elements directly onto OpenCV frames.
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
COLORS = {
    "bg":           (20, 20, 30),
    "panel":        (30, 30, 45),
    "accent":       (0, 200, 120),
    "accent2":      (50, 150, 255),
    "warning":      (0, 165, 255),
    "danger":       (50, 50, 220),
    "text_light":   (240, 240, 240),
    "text_dim":     (150, 150, 160),
    "white":        (255, 255, 255),
    "green":        (0, 210, 100),
    "red":          (60, 60, 210),
    "yellow":       (0, 210, 210),
    "landmark":     (0, 220, 140),
    "connection":   (180, 180, 200),
}

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX


def score_color(score):
    if score >= 80:
        return COLORS["green"]
    elif score >= 50:
        return COLORS["yellow"]
    else:
        return COLORS["red"]


def draw_rounded_rect(img, x, y, w, h, r, color, alpha=1.0, thickness=-1):
    """Draw a filled rounded rectangle on img."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x + r, y), (x + w - r, y + h), color, thickness)
    cv2.rectangle(overlay, (x, y + r), (x + w, y + h - r), color, thickness)
    cv2.circle(overlay, (x + r, y + r), r, color, thickness)
    cv2.circle(overlay, (x + w - r, y + r), r, color, thickness)
    cv2.circle(overlay, (x + r, y + h - r), r, color, thickness)
    cv2.circle(overlay, (x + w - r, y + h - r), r, color, thickness)
    if alpha < 1.0:
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    else:
        img[:] = overlay[:]


def put_text_shadow(img, text, pos, font_scale=0.6, color=COLORS["text_light"],
                    thickness=1, font=FONT):
    x, y = pos
    cv2.putText(img, text, (x + 1, y + 1), font, font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def draw_score_gauge(img, score, cx, cy, radius=50):
    """Draw a circular gauge for posture score."""
    bg_color = (50, 50, 65)
    color = score_color(score)

    # Background arc
    cv2.circle(img, (cx, cy), radius, bg_color, 8)

    # Score arc (sweeps from -135 deg to 135 deg, total 270 deg)
    angle_start = -135
    angle_end = int(angle_start + (score / 100.0) * 270)
    cv2.ellipse(img, (cx, cy), (radius, radius), 0, angle_start, angle_end, color, 8)

    # Score text
    text = f"{score}"
    (tw, th), _ = cv2.getTextSize(text, FONT_BOLD, 0.9, 2)
    put_text_shadow(img, text, (cx - tw // 2, cy + th // 2), 0.9, color, 2, FONT_BOLD)

    label = "SCORE"
    (lw, _), _ = cv2.getTextSize(label, FONT, 0.35, 1)
    put_text_shadow(img, label, (cx - lw // 2, cy + radius - 8), 0.35, COLORS["text_dim"], 1)


def draw_progress_bar(img, x, y, w, h, value, max_val=180, color=COLORS["accent2"], label=""):
    """Horizontal progress bar for angle values."""
    cv2.rectangle(img, (x, y), (x + w, y + h), (50, 50, 65), -1)
    fill_w = int((value / max_val) * w)
    fill_w = max(0, min(fill_w, w))
    if fill_w > 0:
        cv2.rectangle(img, (x, y), (x + fill_w, y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (80, 80, 100), 1)
    if label:
        put_text_shadow(img, f"{label}: {value:.0f} deg", (x, y - 5), 0.38, COLORS["text_dim"])


def draw_left_panel(img, exercise_name, rep_count, score, phase, feedback, angles, joints_of_interest):
    """Draw the semi-transparent left info panel."""
    h, w = img.shape[:2]
    panel_w = 280
    panel_x = 10

    overlay = img.copy()
    cv2.rectangle(overlay, (panel_x, 10), (panel_x + panel_w, h - 10), COLORS["panel"], -1)
    cv2.addWeighted(overlay, 0.80, img, 0.20, 0, img)

    # Title bar
    cv2.rectangle(img, (panel_x, 10), (panel_x + panel_w, 52), COLORS["accent"], -1)
    put_text_shadow(img, "GYM POSE ESTIMATOR", (panel_x + 10, 36), 0.55, COLORS["bg"], 1, FONT_BOLD)

    # Exercise name
    put_text_shadow(img, exercise_name.upper(), (panel_x + 10, 80), 0.65, COLORS["accent2"], 2, FONT_BOLD)

    # Phase badge
    phase_color = COLORS["accent"] if phase in ("up", "hold") else COLORS["warning"]
    cv2.rectangle(img, (panel_x + 10, 90), (panel_x + 100, 112), phase_color, -1)
    put_text_shadow(img, phase.upper(), (panel_x + 14, 107), 0.45, COLORS["bg"], 1, FONT_BOLD)

    # Rep counter
    put_text_shadow(img, "REPS", (panel_x + 10, 145), 0.45, COLORS["text_dim"])
    put_text_shadow(img, str(rep_count), (panel_x + 10, 185), 1.4, COLORS["white"], 3, FONT_BOLD)

    # Score gauge
    draw_score_gauge(img, score, panel_x + panel_w - 70, 160, radius=50)

    # Divider
    cv2.line(img, (panel_x + 10, 220), (panel_x + panel_w - 10, 220), (70, 70, 90), 1)

    # Joint angle bars
    y_off = 240
    put_text_shadow(img, "JOINT ANGLES", (panel_x + 10, y_off), 0.42, COLORS["text_dim"])
    y_off += 18
    for joint in joints_of_interest:
        if joint in angles:
            val = angles[joint]
            label = joint.replace("_", " ").title()
            col = COLORS["accent2"] if val > 90 else COLORS["warning"]
            draw_progress_bar(img, panel_x + 10, y_off + 8, panel_w - 25, 10, val, 180, col, label)
            y_off += 32

    # Divider
    cv2.line(img, (panel_x + 10, y_off + 5), (panel_x + panel_w - 10, y_off + 5), (70, 70, 90), 1)
    y_off += 18

    # Feedback section
    put_text_shadow(img, "FEEDBACK", (panel_x + 10, y_off), 0.42, COLORS["text_dim"])
    y_off += 18

    for fb in feedback[:5]:
        icon_col = COLORS["green"] if any(w in fb.lower() for w in ["good", "great", "perfect", "excellent", "full"]) else COLORS["warning"]
        cv2.circle(img, (panel_x + 16, y_off - 4), 4, icon_col, -1)
        # Wrap text
        words = fb.split()
        line, lines = "", []
        for word in words:
            test = (line + " " + word).strip()
            (tw, _), _ = cv2.getTextSize(test, FONT, 0.38, 1)
            if tw > panel_w - 35:
                lines.append(line)
                line = word
            else:
                line = test
        if line:
            lines.append(line)
        for ln in lines:
            put_text_shadow(img, ln, (panel_x + 26, y_off), 0.38, COLORS["text_light"])
            y_off += 18
        y_off += 2


def draw_top_bar(img, fps):
    """Draw a small FPS / status bar at the top right."""
    h, w = img.shape[:2]
    bar_text = f"FPS: {fps:.1f}  |  Press Q to quit  |  1-6: Switch exercise"
    (tw, th), _ = cv2.getTextSize(bar_text, FONT, 0.38, 1)
    cv2.rectangle(img, (w - tw - 20, 0), (w, 22), (20, 20, 30), -1)
    put_text_shadow(img, bar_text, (w - tw - 10, 15), 0.38, COLORS["text_dim"])


def draw_exercise_selector(img, exercises, current_idx):
    """Draw exercise selector tabs at the bottom."""
    h, w = img.shape[:2]
    n = len(exercises)
    tab_w = min(130, (w - 300) // n)
    start_x = 300
    y = h - 40

    cv2.rectangle(img, (start_x - 5, y - 5), (start_x + n * tab_w + 5, h), (20, 20, 30), -1)

    for i, name in enumerate(exercises):
        x = start_x + i * tab_w
        active = (i == current_idx)
        bg = COLORS["accent"] if active else (50, 50, 65)
        txt_col = COLORS["bg"] if active else COLORS["text_dim"]
        cv2.rectangle(img, (x + 2, y), (x + tab_w - 2, h - 5), bg, -1)
        short = name[:9]
        (tw, th), _ = cv2.getTextSize(short, FONT, 0.38, 1)
        cv2.putText(img, f"{i+1}:{short}", (x + 6, h - 14), FONT, 0.38, txt_col, 1, cv2.LINE_AA)


def draw_no_pose(img):
    """Show a "No Pose Detected" overlay."""
    h, w = img.shape[:2]
    msg = "No pose detected -- step into frame"
    (tw, th), _ = cv2.getTextSize(msg, FONT_BOLD, 0.7, 2)
    x = (w - tw) // 2
    y = h // 2
    cv2.rectangle(img, (x - 15, y - th - 10), (x + tw + 15, y + 10), (20, 20, 30), -1)
    cv2.putText(img, msg, (x, y), FONT_BOLD, 0.7, COLORS["warning"], 2, cv2.LINE_AA)
