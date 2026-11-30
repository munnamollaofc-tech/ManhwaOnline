import io
import os
import uuid
import zipfile
from flask import Flask, jsonify, render_template, request, send_file
import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_DIR = os.path.join(BASE_DIR, "temp_sessions")
os.makedirs(TEMP_DIR, exist_ok=True)


def stitch_panels_vertically(image_files):
    pil_images = []
    for f in image_files:
        img = Image.open(f.stream)
        img.load()
        if img.mode != "RGB":
            img = img.convert("RGB")
        pil_images.append(img)

    if not pil_images:
        raise ValueError("No valid images provided.")

    max_width = max(im.width for im in pil_images)
    total_height = sum(im.height for im in pil_images)

    canvas = Image.new("RGB", (max_width, total_height), (255, 255, 255))
    y_cursor = 0
    for im in pil_images:
        x_offset = (max_width - im.width) // 2
        canvas.paste(im, (x_offset, y_cursor))
        y_cursor += im.height

    return canvas


def detect_middle_panels_between_text(pil_img):
    """
    Scans horizontal bands from top to bottom to distinguish upper/lower
    text/gutter zones from central artwork panels, placing crop boxes on
    the middle image panels.
    """
    rgb = np.array(pil_img)
    height, width, _ = rgb.shape
    if height < 40 or width < 40:
        return []

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Detect fine strokes/edges typical of text and panel details
    edges = cv2.Canny(gray, 50, 150)

    # Row-level edge density and color variance
    row_edge_ratio = np.mean(edges > 0, axis=1)
    row_std = np.std(gray.astype(np.float32), axis=1)

    # Smooth along vertical axis to form stable horizontal bands
    kernel_size = max(9, int(height * 0.004))
    if kernel_size % 2 == 0:
        kernel_size += 1

    smooth_edge = cv2.blur(row_edge_ratio.reshape(-1, 1), (1, kernel_size)).flatten()
    smooth_std = cv2.blur(row_std.reshape(-1, 1), (1, kernel_size)).flatten()

    # Horizontal content score: high for rich artwork, low for flat gutters/text bands
    content_score = (smooth_edge * 12.0) + (smooth_std / 35.0)
    is_content_row = content_score > 0.45

    boxes = []
    in_band = False
    start_y = 0

    for y in range(height):
        if is_content_row[y] and not in_band:
            start_y = y
            in_band = True
        elif not is_content_row[y] and in_band:
            end_y = y
            in_band = False
            boxes.append((start_y, end_y))

    if in_band:
        boxes.append((start_y, height))

    # Merge tiny vertical gaps (e.g., thin internal line or small pause inside a panel)
    merged_bands = []
    min_gap = max(14, int(height * 0.012))
    for s_y, e_y in boxes:
        if not merged_bands:
            merged_bands.append([s_y, e_y])
        else:
            prev_s, prev_e = merged_bands[-1]
            if s_y - prev_e <= min_gap:
                merged_bands[-1][1] = e_y
            else:
                merged_bands.append([s_y, e_y])

    # Filter out small text-only strips and keep central image panels
    min_panel_height = max(120, int(height * 0.03))
    crop_rects = []

    for s_y, e_y in merged_bands:
        band_h = e_y - s_y
        if band_h < min_panel_height:
            continue

        # Trim top/bottom subtle text/border edges if present inside the band
        sub_edge = row_edge_ratio[s_y:e_y]
        sub_std = row_std[s_y:e_y]

        top_trim = 0
        limit_trim = min(band_h // 5, 80)
        for offset in range(limit_trim):
            # If top rows have very sparse/scattered text-like activity before dense art
            if sub_std[offset] < 8.0 and sub_edge[offset] < 0.015:
                top_trim = offset + 1
            else:
                break

        bottom_trim = 0
        for offset in range(1, limit_trim + 1):
            idx = band_h - offset
            if sub_std[idx] < 8.0 and sub_edge[idx] < 0.015:
                bottom_trim += 1
            else:
                break

        final_y = max(0, s_y + top_trim)
        final_h = max(40, (e_y - bottom_trim) - final_y)

        # Horizontal trim for side whitespace/margins
        band_gray = gray[final_y : final_y + final_h, :]
        col_non_white = np.mean(band_gray < 245, axis=0)
        active_cols = np.where(col_non_white > 0.03)[0]

        if len(active_cols) > 20:
            x1 = max(0, int(active_cols[0]) - 4)
            x2 = min(width, int(active_cols[-1]) + 4)
            final_x = x1
            final_w = max(40, x2 - x1)
        else:
            final_x = 0
            final_w = width

        crop_rects.append({
            "x": int(final_x),
            "y": int(final_y),
            "w": int(final_w),
            "h": int(final_h),
        })

    # Fallback if no distinct bands crossed threshold
    if not crop_rects:
        crop_rects.append({
            "x": 0,
            "y": 0,
            "w": int(width),
            "h": int(height),
        })

    return crop_rects


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stitch", methods=["POST"])
def api_stitch():
    files = request.files.getlist("panels")
    if not files:
        return jsonify({"error": "No panels uploaded."}), 400

    # Sort naturally by filename so multi-panel order stays consistent
    files = sorted(files, key=lambda f: f.filename.lower())

    try:
        stitched = stitch_panels_vertically(files)
    except Exception as exc:
        return jsonify({"error": f"Failed to stitch images: {exc}"}), 400

    session_id = str(uuid.uuid4())
    session_path = os.path.join(TEMP_DIR, f"{session_id}.png")
    # Save uncompressed/high-quality master PNG for lossless cropping
    stitched.save(session_path, format="PNG", compress_level=1)

    return jsonify({
        "session_id": session_id,
        "width": stitched.width,
        "height": stitched.height,
        "panel_count": len(files),
    })


@app.route("/api/session/<session_id>/image")
def get_session_image(session_id):
    safe_id = os.path.basename(session_id)
    session_path = os.path.join(TEMP_DIR, f"{safe_id}.png")
    if not os.path.exists(session_path):
        return jsonify({"error": "Session image not found."}), 404
    return send_file(session_path, mimetype="image/png")


@app.route("/api/auto-detect", methods=["POST"])
def api_auto_detect():
    data = request.get_json(silent=True) or {}
    session_id = os.path.basename(data.get("session_id", ""))
    session_path = os.path.join(TEMP_DIR, f"{session_id}.png")

    if not session_id or not os.path.exists(session_path):
        return jsonify({"error": "Valid session_id is required."}), 400

    img = Image.open(session_path)
    img.load()
    rects = detect_middle_panels_between_text(img)
    return jsonify({"crops": rects})


@app.route("/api/export-zip", methods=["POST"])
def api_export_zip():
    data = request.get_json(silent=True) or {}
    session_id = os.path.basename(data.get("session_id", ""))
    crops = data.get("crops", [])

    session_path = os.path.join(TEMP_DIR, f"{session_id}.png")
    if not session_id or not os.path.exists(session_path):
        return jsonify({"error": "Session not found."}), 404

    if not crops:
        return jsonify({"error": "No crop boxes to export."}), 400

    master_img = Image.open(session_path)
    master_img.load()

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, box in enumerate(crops, start=1):
            x = max(0, int(box.get("x", 0)))
            y = max(0, int(box.get("y", 0)))
            w = max(1, int(box.get("w", 1)))
            h = max(1, int(box.get("h", 1)))

            x2 = min(master_img.width, x + w)
            y2 = min(master_img.height, y + h)
            if x2 <= x or y2 <= y:
                continue

            cropped_part = master_img.crop((x, y, x2, y2))
            img_bytes = io.BytesIO()
            # High-quality lossless PNG from full-resolution master image
            cropped_part.save(img_bytes, format="PNG", compress_level=1)
            img_bytes.seek(0)
            zf.writestr(f"image_{idx}.png", img_bytes.getvalue())

    zip_buffer.seek(0)
    return send_file(
        zip_buffer,
        mimetype="application/zip",
        as_attachment=True,
        download_name="manhwa_cropped_panels.zip",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
