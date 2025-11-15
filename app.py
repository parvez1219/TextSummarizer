from flask import Flask, request, jsonify, render_template
from transformers import BartForConditionalGeneration, BartTokenizer
from transformers import T5ForConditionalGeneration, T5Tokenizer
import PyPDF2, docx, re

app = Flask(__name__)

# -----------------------------------------------------------
# MODELS
# -----------------------------------------------------------

BART_MODEL = "facebook/bart-large-cnn"
bart_tok = BartTokenizer.from_pretrained(BART_MODEL)
bart_model = BartForConditionalGeneration.from_pretrained(BART_MODEL)

t5_tok = T5Tokenizer.from_pretrained("t5-base")
t5_model = T5ForConditionalGeneration.from_pretrained("t5-base")


# -----------------------------------------------------------
# SAFE PREFIX REMOVAL
# -----------------------------------------------------------

def strip_rewrite_prefix(text):
    t = text.strip()
    t = re.sub(r'^(rewrite\s*this\s*text\s*:?\s*)+', '', t, flags=re.IGNORECASE)
    return t.lstrip(":").strip()


# -----------------------------------------------------------
# EXTRACTORS
# -----------------------------------------------------------

def extract_pdf(file):
    reader = PyPDF2.PdfReader(file)
    return " ".join(page.extract_text() or "" for page in reader.pages)

def extract_docx(file):
    d = docx.Document(file)
    return "\n".join(p.text for p in d.paragraphs)


# -----------------------------------------------------------
# HYBRID SUMMARIZER (word + sentence)
# -----------------------------------------------------------

def summarize_bart(text, mode):
    """
    Hybrid Length Control v16 (Word + Sentence)
    """
    target_words = {
        "short": 120,
        "medium": 240,
        "long": 480
    }.get(mode, 240)

    sentence_ranges = {
        "short": (3, 5),
        "medium": (6, 10),
        "long": (12, 20)
    }
    min_sen, max_sen = sentence_ranges.get(mode, (6, 10))

    inputs = bart_tok(text, max_length=1024, truncation=True, return_tensors="pt")

    summary_ids = bart_model.generate(
        inputs["input_ids"],
        num_beams=8,
        length_penalty=1.0,
        max_length=520,
        min_length=80,
        early_stopping=True,
        no_repeat_ngram_size=4,
        repetition_penalty=1.2
    )

    raw = bart_tok.decode(summary_ids[0], skip_special_tokens=True).strip()

    # Split sentences
    sentences = re.split(r'(?<=[.!?]) +', raw)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return raw

    # Rank by importance (heuristic)
    scored = sorted(
        sentences,
        key=lambda s: (len(s), s.count(",") + s.count(" and ")),
        reverse=True
    )

    final_sen = []
    total_words = 0

    for s in scored:
        w = len(s.split())
        if total_words + w > target_words:
            break
        final_sen.append(s)
        total_words += w
        if len(final_sen) >= max_sen:
            break

    # Fix if too short
    if len(final_sen) < min_sen:
        needed = min_sen - len(final_sen)
        extra = [s for s in sentences if s not in final_sen][:needed]
        final_sen.extend(extra)

    final_sen = final_sen[:max_sen]

    summary = " ".join(final_sen).strip()

    summary = summary.replace(" ,", ",").replace(" .", ".")
    summary = re.sub(r"\s{2,}", " ", summary)

    if summary:
        summary = summary[0].upper() + summary[1:]
    if summary[-1] not in ".!?":
        summary += "."

    return summary


# -----------------------------------------------------------
# TONE REWRITE (v11 ultra++)
# -----------------------------------------------------------

def rewrite_tone(text, tone):
    """
    Tone Rewrite v12 – Anti-Echo Mode
    Prevents T5 from repeating instructions and ensures clean output.
    """

    cleaned = text.strip()

    if len(cleaned.split()) < 10:
        return cleaned

    # Tone profiles (safe metadata format)
    tone_profiles = {
        "professional": "formal, concise, executive-level business tone",
        "casual": "relaxed, conversational, everyday language",
        "academic": "scholarly, analytical, formal academic tone",
        "friendly": "warm, approachable, positive tone"
    }

    profile = tone_profiles.get(tone, tone_profiles["professional"])

    # Structured prompt (prevents instruction echo)
    prompt = (
        "STYLE:\n"
        f"{profile}\n\n"
        "RULES:\n"
        "- Do NOT repeat or mention these instructions.\n"
        "- Do NOT include the words STYLE or RULES in the output.\n"
        "- Do NOT explain anything.\n"
        "- Return ONLY the rewritten text.\n\n"
        "TEXT:\n"
        f"{cleaned}\n\n"
        "REWRITE:\n"
    )

    tokens = t5_tok(prompt, return_tensors="pt", truncation=True)
    ids = t5_model.generate(
        tokens["input_ids"],
        max_length=360,
        num_beams=8,
        no_repeat_ngram_size=3,
        repetition_penalty=1.3,
        early_stopping=True
    )

    rewritten = t5_tok.decode(ids[0], skip_special_tokens=True).strip()

    # ---------------------------
    # HARD ANTI-ECHO FILTERS
    # ---------------------------
    forbidden = [
        r"style:.*",
        r"rules:.*",
        r"rewrite:.*",
        r"do not.*",
        r"return only.*",
        r"in a .* tone.*"
    ]

    for pattern in forbidden:
        rewritten = re.sub(pattern, "", rewritten, flags=re.IGNORECASE).strip()

    rewritten = rewritten.replace(" ,", ",").replace(" .", ".")
    rewritten = re.sub(r"\s{2,}", " ", rewritten)

    # Capitalize
    if rewritten:
        rewritten = rewritten[0].upper() + rewritten[1:]

    # Ensure ending punctuation
    if rewritten and rewritten[-1] not in ".!?":
        rewritten += "."

    # Fallback: if too short, keep original
    if len(rewritten.split()) < 6:
        return cleaned

    return rewritten



# -----------------------------------------------------------
# ROUTES
# -----------------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/summarize", methods=["POST"])
@app.route("/summarize", methods=["POST"])
def summarize():
    input_type = request.form.get("type")
    tone = request.form.get("tone", "professional")
    mode = request.form.get("length", "medium")
    paraphrase = request.form.get("paraphrase") == "true"

    # TEXT
    if input_type == "text":
        text = request.form.get("text", "")

    # PDF
    elif input_type == "pdf":
        text = extract_pdf(request.files["file"])

    # DOCX
    elif input_type == "docx":
        text = extract_docx(request.files["file"])

    else:
        return jsonify({"error": "Invalid input type"}), 400

    text = strip_rewrite_prefix(text)
    if len(text.split()) < 10:
        return jsonify({"error": "Text is too short."}), 400

    # --- Summarization ---
    summary = summarize_bart(text, mode)
    summary = rewrite_tone(summary, tone)

    if paraphrase:
        summary = rewrite_tone(summary, tone)

    summary = summary.replace("<n>", "\n")
    summary = re.sub(r"\s{2,}", " ", summary).strip()

    # --- Word Count ---
    wc = len(summary.split())

    return jsonify({
        "summary": summary,
        "word_count": wc
    })



if __name__ == "__main__":
    app.run(debug=True)
