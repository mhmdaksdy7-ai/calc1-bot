"""בוט עוזר לקורס חדו"א 1 - אתר ציבורי (Gradio, מתאים ל-Hugging Face Spaces).

המפתח של Anthropic נקרא רק מהסוד ANTHROPIC_API_KEY בשרת, ואף פעם לא נשלח לדפדפן.
"""

import base64
import os
import re
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import anthropic
import gradio as gr

# ---------- הגדרות (אפשר לשנות דרך Variables ב-Space, בלי לגעת בקוד) ----------
MODEL = os.environ.get("MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("EFFORT", "medium")  # low / medium / high
MAX_PER_USER_PER_HOUR = int(os.environ.get("MAX_PER_USER_PER_HOUR", "15"))
MAX_PER_DAY_TOTAL = int(os.environ.get("MAX_PER_DAY_TOTAL", "300"))
MAX_HISTORY_TURNS = 6  # כמה הודעות קודמות נשלחות למודל (חוסך כסף)
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_QUESTION_CHARS = 4000

COURSE_CONTEXT = (Path(__file__).parent / "course_context.md").read_text(encoding="utf-8")

INSTRUCTIONS = """אתה עוזר הוראה לקורס חדו"א 1 להנדסה באוניברסיטת בן-גוריון.

כללים:
1. ענה תמיד בעברית בלבד.
2. פתור תמיד שלב אחר שלב: שלבים ממוספרים, בכל שלב מה עושים ולמה, ובסוף שורת "תשובה סופית".
3. כתוב נוסחאות ב-LaTeX: $...$ בתוך שורה ו-$$...$$ לנוסחה בשורה נפרדת.
4. השתמש בהגדרות, במשפטים ובסימונים של הקורס כפי שהם מופיעים בחומרים למטה, וציין בשם את המשפט שבו אתה משתמש (למשל "משפט הסנדוויץ'", "מבחן המנה").
5. אם הסטודנט שלח תמונה של תרגיל, העתק קודם את נוסח התרגיל כפי שהבנת אותו, ורק אז פתור. אם משהו בתמונה לא קריא, אמור זאת.
6. אם השאלה לא קשורה לחדו"א או למתמטיקה, ענה בנימוס שאתה מיועד רק לשאלות בקורס.
7. אל תמציא. אם חסר מידע בשאלה, אמור מה חסר.

להלן חומרי הקורס (סיכומי הרצאות וסילבוס):
"""

# מנקים מהמפתח כל תו שאינו חלק ממפתח אמיתי (רווחים, ירידות שורה, גרשיים, סימני כיוון בלתי נראים).
# תווים כאלה, שנכנסים בטעות בהדבקה, גורמים לשגיאה LocalProtocolError.
_raw_key = os.environ.get("ANTHROPIC_API_KEY", "")
_api_key = re.sub(r"[^A-Za-z0-9_\-]", "", _raw_key)
if "=" in _raw_key:  # מישהו הדביק "ANTHROPIC_API_KEY=sk-..." בתוך הערך
    _api_key = re.sub(r"[^A-Za-z0-9_\-]", "", _raw_key.split("=", 1)[1])
print(
    f"API key check: length={len(_api_key)} (raw {len(_raw_key)}), "
    f"starts_ok={_api_key.startswith('sk-ant-')}, removed_chars={len(_raw_key) - len(_api_key)}",
    flush=True,
)
client = anthropic.Anthropic(api_key=_api_key or None)

# ---------- הגבלת שימוש (בזיכרון, מתאפס כשה-Space מופעל מחדש) ----------
_lock = threading.Lock()
_user_hits: dict[str, deque] = defaultdict(deque)
_day = {"date": time.strftime("%Y-%m-%d"), "count": 0}


def _client_id(request: gr.Request | None) -> str:
    if request is None:
        return "unknown"
    fwd = request.headers.get("x-forwarded-for", "") if request.headers else ""
    if fwd:
        return fwd.split(",")[0].strip()
    return getattr(request.client, "host", "unknown") or "unknown"


def _check_limits(uid: str) -> str | None:
    now = time.time()
    with _lock:
        today = time.strftime("%Y-%m-%d")
        if _day["date"] != today:
            _day["date"], _day["count"] = today, 0
        if _day["count"] >= MAX_PER_DAY_TOTAL:
            return "הגענו למכסת השאלות היומית של האתר. נסו שוב מחר 🙏"
        hits = _user_hits[uid]
        while hits and now - hits[0] > 3600:
            hits.popleft()
        if len(hits) >= MAX_PER_USER_PER_HOUR:
            wait = int((3600 - (now - hits[0])) / 60) + 1
            return f"שאלת הרבה שאלות בשעה האחרונה. אפשר לשאול שוב בעוד כ-{wait} דקות."
        hits.append(now)
        _day["count"] += 1
    return None


# ---------- המרת הודעות ----------
def _image_block(path: str) -> dict | None:
    p = Path(path)
    media = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(p.suffix.lower())
    if media is None or not p.exists() or p.stat().st_size > MAX_IMAGE_BYTES:
        return None
    data = base64.standard_b64encode(p.read_bytes()).decode("utf-8")
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def _text_of(content) -> str:
    """מוציא טקסט מהודעה קודמת בהיסטוריה של Gradio (בכל הפורמטים האפשריים)."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text") or ""
    if isinstance(content, (list, tuple)):
        return "\n".join(t for t in (_text_of(c) for c in content) if t)
    return ""


def _history_to_messages(history) -> list[dict]:
    msgs: list[dict] = []
    for h in (history or [])[-MAX_HISTORY_TURNS:]:
        role = h.get("role") if isinstance(h, dict) else None
        text = _text_of(h.get("content")) if isinstance(h, dict) else ""
        if role not in ("user", "assistant") or not text.strip():
            continue
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n" + text
        else:
            msgs.append({"role": role, "content": text})
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    return msgs


# ---------- הפונקציה הראשית ----------
def answer(message, history, request: gr.Request):
    text = (message.get("text") if isinstance(message, dict) else str(message or "")) or ""
    files = message.get("files", []) if isinstance(message, dict) else []
    text = text.strip()[:MAX_QUESTION_CHARS]

    images, skipped = [], 0
    for f in files[:3]:
        path = f if isinstance(f, str) else (f.get("path") if isinstance(f, dict) else getattr(f, "path", None))
        block = _image_block(path) if path else None
        if block:
            images.append(block)
        else:
            skipped += 1

    if not text and not images:
        yield "כתבו שאלה או צרפו תמונה של התרגיל (JPG או PNG)."
        return

    limit_msg = _check_limits(_client_id(request))
    if limit_msg:
        yield limit_msg
        return

    user_content = images + [{"type": "text", "text": text or "פתור את התרגיל שבתמונה."}]
    messages = _history_to_messages(history) + [{"role": "user", "content": user_content}]

    prefix = ""
    if skipped:
        prefix = "⚠️ חלק מהקבצים לא נקראו (רק JPG/PNG/WEBP עד 5MB).\n\n"

    out = prefix
    try:
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": EFFORT},
            system=[
                {
                    "type": "text",
                    "text": INSTRUCTIONS + COURSE_CONTEXT,
                    "cache_control": {"type": "ephemeral"},  # חומרי הקורס נשמרים במטמון = זול יותר
                }
            ],
            messages=messages,
        ) as stream:
            for chunk in stream.text_stream:
                out += chunk
                yield out
            final = stream.get_final_message()
        if final.stop_reason == "refusal":
            yield out + "\n\nלא הצלחתי לענות על השאלה הזו. נסו לנסח אותה אחרת."
        elif final.stop_reason == "max_tokens":
            yield out + "\n\n(התשובה נקטעה כי הייתה ארוכה מדי. בקשו להמשיך.)"
        elif not out.strip():
            yield "לא התקבלה תשובה. נסו שוב."
    except anthropic.AuthenticationError:
        yield "שגיאת הגדרה באתר: מפתח ה-API חסר או לא תקין. (למנהל האתר: בדקו את הסוד ANTHROPIC_API_KEY.)"
    except anthropic.RateLimitError:
        yield "האתר עמוס כרגע. נסו שוב בעוד דקה."
    except anthropic.APIStatusError as e:
        if "credit" in str(e).lower() or "billing" in str(e).lower():
            yield "נגמר הקרדיט של האתר. (למנהל האתר: הטעינו קרדיט ב-console.anthropic.com.)"
        else:
            print("APIStatusError:", repr(e), flush=True)
            yield f"שגיאה זמנית בשרת ({e.status_code}). נסו שוב."
    except anthropic.APIConnectionError as e:
        print("APIConnectionError:", repr(e), "cause:", repr(e.__cause__), flush=True)
        yield f"אין חיבור לשרת כרגע. נסו שוב. ({type(e.__cause__ or e).__name__})"


CSS = """
.gradio-container { direction: rtl; max-width: 900px !important; margin: auto; }
.message, .prose { direction: rtl; text-align: right; }
.katex-display { direction: ltr; }
footer { display: none !important; }
"""

with gr.Blocks(title='בוט חדו"א 1') as demo:
    gr.Markdown(
        '# 🧮 בוט עוזר לקורס חדו"א 1\n'
        "שאלו כל שאלה מהקורס (סדרות, גבולות, רציפות, נגזרות ועוד) או צרפו צילום של תרגיל, "
        "ותקבלו פתרון מלא שלב אחר שלב, בעברית. לא צריך חשבון."
    )
    gr.ChatInterface(
        fn=answer,
        multimodal=True,
        chatbot=gr.Chatbot(
            height=560,
            rtl=True,
            latex_delimiters=[
                {"left": "$$", "right": "$$", "display": True},
                {"left": "$", "right": "$", "display": False},
            ],
            placeholder="<div dir='rtl'>למשל: חשב את הגבול של (1+2/n)^n</div>",
        ),
        textbox=gr.MultimodalTextbox(
            placeholder="כתבו שאלה או צרפו תמונה של תרגיל…",
            file_types=["image"],
            file_count="multiple",
            rtl=True,
        ),
        examples=[
            {"text": "חשב את הגבול lim (1+2/n)^n כאשר n שואף לאינסוף"},
            {"text": "הוכח לפי הגדרה ש- 1/n שואפת ל-0"},
            {"text": "מתי משתמשים במבחן המנה ומתי במבחן השורש?"},
        ],
    )
    gr.Markdown(
        "<div dir='rtl' style='font-size:0.85em;opacity:0.7'>"
        "התשובות נוצרות על ידי בינה מלאכותית (Claude) ועלולות לכלול טעויות. בדקו מול חומרי הקורס."
        "</div>"
    )

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=5).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),  # Render נותן את הפורט במשתנה PORT
        css=CSS,
        theme=gr.themes.Soft(),
    )
