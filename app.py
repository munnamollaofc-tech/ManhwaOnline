import os
import io
import json
import asyncio
import zipfile
from urllib.parse import urljoin

from flask import Flask, render_template, request, jsonify, send_file
import cloudscraper
from bs4 import BeautifulSoup
from PIL import Image
import cv2
import numpy as np
import edge_tts
import requests as req_lib

Image.MAX_IMAGE_PIXELS = None

app = Flask(__name__)
os.makedirs("static/temp/crops", exist_ok=True)
os.makedirs("static/temp/audio", exist_ok=True)
COMBINED_IMAGE_PATH = "static/temp/combined_panel.png"
scraper = cloudscraper.create_scraper()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/load_chapter", methods=["POST"])
def load_chapter():
    url = (request.json or {}).get("url")
    if not url:
        return jsonify({"error": "লিংক দেওয়া হয়নি!"}), 400
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Referer": url,
        }
        resp = scraper.get(url, headers=headers, timeout=25)
        soup = BeautifulSoup(resp.text, "html.parser")
        img_urls = []
        for img in soup.find_all("img"):
            src = (
                img.get("data-src")
                or img.get("data-lazy-src")
                or img.get("data-original")
                or img.get("src")
            )
            if src:
                full = urljoin(url, src.strip())
                if (
                    any(ext in full.lower() for ext in [".jpg", ".jpeg", ".png", ".webp"])
                    and full not in img_urls
                ):
                    img_urls.append(full)

        raw_images = []
        for u in img_urls:
            try:
                ir = scraper.get(u, headers=headers, timeout=20)
                im = Image.open(io.BytesIO(ir.content)).convert("RGB")
                if im.width >= 300 and im.height >= 200:
                    raw_images.append(im)
            except Exception:
                continue

        if not raw_images:
            return jsonify({"error": "কোনো প্যানেল খুঁজে পাওয়া যায়নি!"}), 404

        max_width = max(im.width for im in raw_images)
        processed_images = []
        for im in raw_images:
            if im.width != max_width:
                nh = int(max_width * (im.height / im.width))
                processed_images.append(
                    im.resize((max_width, nh), Image.Resampling.LANCZOS)
                )
            else:
                processed_images.append(im)

        total_height = sum(i.height for i in processed_images)
        comb = Image.new("RGB", (max_width, total_height))
        y = 0
        for i in processed_images:
            comb.paste(i, (0, y))
            y += i.height

        comb.save(COMBINED_IMAGE_PATH, "PNG", compress_level=1)
        return jsonify(
            {
                "success": True,
                "image_url": f"/{COMBINED_IMAGE_PATH}?t={os.urandom(4).hex()}",
                "total_panels_merged": len(processed_images),
                "resolution": f"{max_width}x{total_height}px",
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/auto_detect_panels", methods=["POST"])
def auto_detect_panels():
    if not os.path.exists(COMBINED_IMAGE_PATH):
        return jsonify({"error": "আগে চ্যাপ্টার লোড করুন!"}), 400
    try:
        img = cv2.imread(COMBINED_IMAGE_PATH)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        row_std = np.std(gray, axis=1)
        row_mean = np.mean(gray, axis=1)
        is_empty = (row_std < 6.0) & ((row_mean > 240) | (row_mean < 15))

        panels = []
        in_panel = False
        start_y = 0
        min_panel_h = 200
        min_gap_h = 12
        gap_count = 0

        for y in range(h):
            if not is_empty[y]:
                if not in_panel:
                    in_panel = True
                    start_y = y
                gap_count = 0
            else:
                if in_panel:
                    gap_count += 1
                    if gap_count >= min_gap_h:
                        end_y = y - gap_count
                        if (end_y - start_y) >= min_panel_h:
                            panels.append((start_y, end_y))
                        in_panel = False
                        gap_count = 0

        if in_panel and (h - start_y) >= min_panel_h:
            panels.append((start_y, h))

        final_crops = []
        max_h = int(w * 1.6)
        for sy, ey in panels:
            ph = ey - sy
            if ph > max_h * 1.4:
                chunks = max(2, round(ph / max_h))
                ch = ph // chunks
                for c in range(chunks):
                    cy1 = sy + c * ch
                    cy2 = ey if c == chunks - 1 else sy + (c + 1) * ch
                    final_crops.append(
                        {
                            "x": 0,
                            "y": int(cy1),
                            "width": int(w),
                            "height": int(cy2 - cy1),
                        }
                    )
            else:
                final_crops.append(
                    {"x": 0, "y": int(sy), "width": int(w), "height": int(ph)}
                )

        comb = Image.open(COMBINED_IMAGE_PATH)
        token = os.urandom(3).hex()
        for idx, c in enumerate(final_crops, 1):
            ci = comb.crop((c["x"], c["y"], c["x"] + c["width"], c["y"] + c["height"]))
            rel_path = f"static/temp/crops/image_{idx}.png"
            ci.save(rel_path, "PNG", compress_level=1)
            c["thumb_url"] = f"/{rel_path}?t={token}"

        return jsonify({"success": True, "crops": final_crops})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/save_single_crop", methods=["POST"])
def save_single_crop():
    data = request.json or {}
    idx = data.get("index", 1)
    c = data.get("crop")
    if not c or not os.path.exists(COMBINED_IMAGE_PATH):
        return jsonify({"error": "No image"}), 400
    comb = Image.open(COMBINED_IMAGE_PATH)
    x1, y1 = max(0, int(c["x"])), max(0, int(c["y"]))
    x2, y2 = min(comb.width, x1 + int(c["width"])), min(comb.height, y1 + int(c["height"]))
    ci = comb.crop((x1, y1, x2, y2))
    rel_path = f"static/temp/crops/image_{idx}.png"
    ci.save(rel_path, "PNG", compress_level=1)
    return jsonify({"success": True, "thumb_url": f"/{rel_path}?t={os.urandom(3).hex()}"})


async def _make_tts(text, voice, out_path):
    communicate = edge_tts.Communicate(text, voice, rate="+5%")
    await communicate.save(out_path)


@app.route("/analyze_batch", methods=["POST"])
def analyze_batch():
    data = request.json or {}
    batch = data.get("batch", [])
    settings = data.get("settings", {})
    cast_info = data.get("cast_info", "")

    service = settings.get("service", "google").lower()
    google_key = (settings.get("google_key") or os.environ.get("GEMINI_API_KEY") or "").strip()
    openai_key = (settings.get("openai_key") or os.environ.get("OPENAI_API_KEY") or "").strip()
    vision_model = settings.get("vision_model", "").strip()
    custom_prompt = settings.get("custom_prompt", "").strip()
    voice = settings.get("voice", "en-US-ChristopherNeural")

    if not batch or not os.path.exists(COMBINED_IMAGE_PATH):
        return jsonify({"error": "No panels to analyze"}), 400

    try:
        comb = Image.open(COMBINED_IMAGE_PATH)
        base_instruction = (
            "You are an expert Manhwa/Webtoon Recap Narrator. "
            "Analyze the provided sequential panels (actions, expressions, and speech bubbles). "
            "Write a cohesive, engaging, dramatic third-person narration in English. "
            f"Character Cast List: {cast_info if cast_info else 'Auto-detect characters from context.'}\n"
            f"Extra User Instructions: {custom_prompt}\n"
            f"Return ONLY a valid JSON array of objects with keys 'characters' (string of character names in panel) "
            f"and 'script' (1-2 engaging narration sentences) for each of the {len(batch)} panels in exact order."
        )

        parsed_items = []

        if service == "openai":
            if not openai_key:
                return jsonify(
                    {
                        "error": "Settings-এ গিয়ে OpenAI API Key দিন অথবা Active AI Service 'google' সিলেক্ট করুন!"
                    }
                ), 400
            import base64

            content_list = [{"type": "text", "text": base_instruction}]
            for item in batch:
                idx = item["index"]
                crop_path = f"static/temp/crops/image_{idx}.png"
                if not os.path.exists(crop_path):
                    ci = comb.crop(
                        (
                            int(item["x"]),
                            int(item["y"]),
                            int(item["x"]) + int(item["width"]),
                            int(item["y"]) + int(item["height"]),
                        )
                    )
                    ci.save(crop_path, "PNG")
                im = Image.open(crop_path).convert("RGB")
                im.thumbnail((768, 1152))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=85)
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                content_list.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                )

            m_name = vision_model if vision_model and "gpt" in vision_model else "gpt-4o-mini"
            r = req_lib.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {openai_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": m_name,
                    "messages": [{"role": "user", "content": content_list}],
                    "temperature": 0.6,
                },
                timeout=60,
            )
            r_json = r.json()
            if "error" in r_json:
                return jsonify({"error": r_json["error"].get("message", "OpenAI Error")}), 400
            raw_text = r_json["choices"][0]["message"]["content"].strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            parsed_items = json.loads(raw_text)

        else:
            if not google_key:
                return jsonify({"error": "Settings-এ গিয়ে আপনার Google AI API Key পেস্ট করুন!"}), 400
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=google_key)
            contents = [base_instruction]

            for item in batch:
                idx = item["index"]
                crop_path = f"static/temp/crops/image_{idx}.png"
                if not os.path.exists(crop_path):
                    ci = comb.crop(
                        (
                            int(item["x"]),
                            int(item["y"]),
                            int(item["x"]) + int(item["width"]),
                            int(item["y"]) + int(item["height"]),
                        )
                    )
                    ci.save(crop_path, "PNG")
                im = Image.open(crop_path).convert("RGB")
                im.thumbnail((768, 1152))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=85)
                contents.append(
                    types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")
                )

            candidate_models = []
            if vision_model and "gemini" in vision_model:
                candidate_models.append(vision_model)
            candidate_models.extend(
                [
                    "gemini-2.5-flash",
                    "gemini-2.0-flash",
                    "gemini-3-flash-preview",
                    "gemini-1.5-flash",
                ]
            )

            response = None
            last_err = None
            for m_name in candidate_models:
                try:
                    response = client.models.generate_content(
                        model=m_name,
                        contents=contents,
                        config=types.GenerateContentConfig(response_mime_type="application/json"),
                    )
                    break
                except Exception as err:
                    last_err = err
                    continue

            if response is None:
                raise last_err
            parsed_items = json.loads(response.text)

        results = []
        for i, item in enumerate(batch):
            idx = item["index"]
            ai_obj = (
                parsed_items[i]
                if (isinstance(parsed_items, list) and i < len(parsed_items))
                else {}
            )
            if isinstance(ai_obj, str):
                chars, script_txt = "Detected", ai_obj
            else:
                chars = ai_obj.get("characters", "Main Cast")
                script_txt = ai_obj.get("script", "The tension rises in the next moment.")

            audio_rel_path = f"static/temp/audio/voice_{idx}.mp3"
            asyncio.run(_make_tts(script_txt, voice, audio_rel_path))
            results.append(
                {
                    "index": idx,
                    "characters": chars,
                    "script": script_txt,
                    "audio_url": f"/{audio_rel_path}?t={os.urandom(3).hex()}",
                }
            )

        return jsonify({"success": True, "results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/regenerate_single_tts", methods=["POST"])
def regenerate_single_tts():
    data = request.json or {}
    idx = data.get("index", 1)
    text = (data.get("text") or "").strip()
    voice = data.get("voice", "en-US-ChristopherNeural")
    if not text:
        return jsonify({"error": "টেক্সট খালি!"}), 400
    try:
        audio_rel_path = f"static/temp/audio/voice_{idx}.mp3"
        asyncio.run(_make_tts(text, voice, audio_rel_path))
        return jsonify(
            {"success": True, "audio_url": f"/{audio_rel_path}?t={os.urandom(3).hex()}"}
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/export_pack", methods=["POST"])
def export_pack():
    data = request.json or {}
    mode = data.get("mode", "all")
    crops = data.get("crops", [])

    if not crops or not os.path.exists(COMBINED_IMAGE_PATH):
        return jsonify({"error": "এক্সপোর্ট করার মতো কোনো প্যানেল নেই!"}), 400

    comb = Image.open(COMBINED_IMAGE_PATH)
    zb = io.BytesIO()

    with zipfile.ZipFile(zb, "w", zipfile.ZIP_DEFLATED) as zf:
        full_script = []
        srt_lines = []
        curr_sec = 0.0

        for idx, c in enumerate(crops, 1):
            if not c.get("export_checked", True):
                continue

            if mode in ["all", "panels", "capcut"]:
                crop_path = f"static/temp/crops/image_{idx}.png"
                if os.path.exists(crop_path):
                    zf.write(crop_path, f"panels/panel_{idx:03d}.png")
                else:
                    ci = comb.crop(
                        (
                            int(c["x"]),
                            int(c["y"]),
                            int(c["x"]) + int(c["width"]),
                            int(c["y"]) + int(c["height"]),
                        )
                    )
                    ib = io.BytesIO()
                    ci.save(ib, format="PNG", compress_level=0)
                    zf.writestr(f"panels/panel_{idx:03d}.png", ib.getvalue())

            if mode in ["all", "narration", "capcut"]:
                audio_path = f"static/temp/audio/voice_{idx}.mp3"
                if os.path.exists(audio_path):
                    zf.write(audio_path, f"narration/voice_{idx:03d}.mp3")

                sc = (c.get("script") or "").strip()
                if sc:
                    full_script.append(
                        f"[Panel {idx:03d} | Cast: {c.get('characters', 'N/A')}]\n{sc}\n"
                    )
                    dur = max(2.5, len(sc.split()) * 0.38)
                    s_start = f"00:{int(curr_sec // 60):02d}:{int(curr_sec % 60):02d},000"
                    curr_sec += dur
                    s_end = f"00:{int(curr_sec // 60):02d}:{int(curr_sec % 60):02d},000"
                    srt_lines.append(f"{idx}\n{s_start} --> {s_end}\n{sc}\n")

        if full_script:
            zf.writestr("full_narration_script.txt", "\n".join(full_script))
        if srt_lines:
            zf.writestr("subtitles_capcut.srt", "\n".join(srt_lines))

    zb.seek(0)
    return send_file(
        zb,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"WTN_Suite_{mode.upper()}_Pack.zip",
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)