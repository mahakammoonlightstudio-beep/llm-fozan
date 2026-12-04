"""
fozan/meme_data.py — kurasi korpus meme Indonesia dan pembentukan pasangan SFT.

Sumber utama: wittalistiyaningrum/corpus-image-meme-indonesia (Hugging Face,
lisensi MIT). Dataset itu berisi deskripsi gambar meme, komentar/reaksi, dan
label toxic. Data mentahnya TIDAK langsung dipakai:

  1. hanya label Non Toxic / Neutral / Netral,
  2. blokir kata kasar, seksual, kekerasan, politik, dan agama,
  3. buang kalimat terpotong / tidak lengkap,
  4. buang pasangan caption-komentar yang tidak nyambung (overlap konten),
  5. deduplikasi ketat,
  6. split per-grup meme supaya validasi benar-benar held-out.

Dari satu meme yang lolos, dibuat beberapa tugas: menjelaskan makna,
menyebutkan tulisan di meme, memberi reaksi, membuat caption, dan melanjutkan
caption. Contoh obrolan inti ada di fozan/meme_core.py.
"""
from __future__ import annotations

import csv
import json
import random
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .config import SPLIT_SEED, VAL_FRACTION
from .data import BLOCK_SEP, split_group_ids
from .meme_core import CORE_EXAMPLES

# --------------------------------------------------------------------------- #
# normalisasi & filter
# --------------------------------------------------------------------------- #
QUOTE_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
})

SAFE_LABELS = {"non toxic", "neutral", "netral"}

BLOCK_TERMS = (
    # kasar / seksual / kekerasan
    "anjing", "babi", "monyet", "kunyuk", "asu", "bangsat", "goblok", "tolol",
    "idiot", "bego", "jancok", "cok", "anjir", "anjay", "kontol", "memek",
    "ngentot", "porno", "bokep", "cabul", "pelacur", "sundal", "pelecehan",
    "seksual", "pemerkosaan", "bunuh", "membunuh", "pembunuhan", "kekerasan",
    "perang", "senjata", "teror", "nazi", "rasis", "sara", "diskriminasi",
    "menghina", "hinaan", "bully", "bullying", "perundungan",
    "mati", "meninggal", "kematian",
    # iklan & berita (bukan meme, bikin topik caption melenceng)
    "iklan", "promosi", "promo", "sponsor", "diskon", "berlangganan",
    "produk", "berita", "kasus",
    # politik & agama (hindari konflik dan tokoh nyata)
    "politik", "politikus", "presiden", "menteri", "pemerintah", "dpr",
    "partai", "pemilu", "jokowi", "prabowo", "anies", "ganjar", "korupsi",
    "polisi", "tersangka", "hukum", "agama", "islam", "kristen", "hindu",
    "buddha", "yahudi", "allah", "tuhan", "nabi", "gereja", "masjid",
    "quran", "injil", "kafir", "penistaan",
)

BLOCK_RE = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in
                       sorted(BLOCK_TERMS, key=len, reverse=True)) + r")\b")

BAD_TARGET_STARTS = (
    "tidak jelas", "tidak bisa dipastikan", "tidak dapat dipastikan",
    "maaf", "sepertinya", "mungkin ini", "gambar ini mungkin",
    "aku tidak tahu", "saya tidak tahu", "konteks ",
)

BAD_TARGET_PHRASES = (
    "tidak jelas", "tidak bisa dipastikan", "tidak dapat dipastikan",
    "tidak ada informasi", "tidak ada konteks", "maaf, saya",
    "aku tidak bisa", "saya tidak bisa",
)

END_STOP = re.compile(
    r"\b(dan|yang|untuk|karena|dengan|di|ke|dari|atau|tapi|seperti|kalau|"
    r"jika|saat|sehingga|agar|supaya|jadi|malah|sambil|pada|oleh|buat|biar|"
    r"kalo)\s*[.!?]?$")

STOPWORDS = set("""
yang dan di ke dari untuk dengan ini itu ada adalah akan pada juga saya aku
kamu gue gw kita kami mereka dia ia nya sih deh dong ya kah lah kan tapi
tetapi atau karena kalau kalo jadi seperti dalam oleh sebagai bisa tidak
nggak gak enggak sudah udah belum masih lebih paling banget sangat cukup aja
saja pun para buat bikin sama namun sehingga setelah sebelum saat ketika
sebuah seorang dua tiga satu gambar meme caption teks tulisan komentar lucu
nya the and this that with for from into about
""".split())

ID_HINTS = {
    "yang", "aku", "kamu", "gue", "gw", "kita", "ini", "itu", "dan", "di",
    "ke", "dari", "untuk", "dengan", "nggak", "gak", "enggak", "banget",
    "sih", "deh", "dong", "kan", "jadi", "mau", "bisa", "lagi", "sama",
    "buat", "ada", "tidak", "ya", "nih", "kok", "lah", "pun", "juga",
    "kalau", "kalo", "biar", "sampai", "udah", "belum", "masih", "orang",
    "anak", "hari", "makan", "tidur", "kerja", "sekolah", "uang", "bang",
}

EN_WORDS = {
    "the", "and", "you", "your", "my", "me", "is", "are", "this", "that",
    "with", "for", "from", "when", "what", "how", "why", "girl", "girls",
    "boy", "boys", "waking", "up", "love", "life", "work", "school",
    "money", "sleep", "meme", "memes", "just", "like", "not", "have", "has",
    "was", "were", "will", "would", "can", "could", "should", "woke",
    "girlfriend", "boyfriend", "people", "time", "day", "night",
}

HUMOR_CUES = (
    "meme", "lucu", "ngakak", "humor", "sindir", "satir", "receh", "relate",
    "kocak", "absurd", "jokes", "lawak", "teks", "tulisan", "caption",
    "panel", "komik", "karakter", "ngeledek", "plesetan",
)

# Sinyal yang lebih ketat untuk memastikan sebuah baris memang meme, bukan
# foto/acara acak yang kebetulan masuk korpus. Kata netral seperti "teks" dan
# "gambar" sengaja tidak dipakai: hampir semua deskripsi memuatnya.
STRICT_MEME_CUES = (
    "meme", "lucu", "ngakak", "humor", "sindir", "satir", "receh", "relate",
    "kocak", "absurd", "jokes", "lawak", "ngeledek", "plesetan", "punchline",
    "maksudnya", "candaan", "lelucon", "guyon", "komedi",
)


def looks_indonesian(text: str) -> bool:
    """Filter ringan: buang kutipan yang jelas berbahasa Inggris."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    id_hits = len(words & ID_HINTS)
    en_hits = len(words & EN_WORDS)
    return id_hits >= 1 and id_hits >= en_hits


def normalize_text(text: str) -> str:
    """Rapikan teks: lowercase, buang URL/mention/emoji, sisakan tanda aman."""
    text = unicodedata.normalize("NFKC", str(text)).translate(QUOTE_MAP)
    text = text.replace("'", '"')
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.I)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = text.lower()
    out = []
    for ch in text:
        if ch in " \n\t\r":
            out.append(" ")
        elif ch.isalnum():
            out.append(ch)
        elif ch in '.,!?;:"()/-%&+':
            out.append(ch)
        else:
            out.append(" ")
    text = "".join(out)
    # "basa - basi" / "foto - foto" adalah artefak normalisasi sumber;
    # gabungkan kembali supaya bentuk kata Indonesia tetap wajar.
    text = re.sub(r"(?<=\w)\s+-\s+(?=\w)", "-", text)
    text = re.sub(r"\s+/\s*", "/", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r":{2,}", ":", text)
    return text.strip()


def is_blocked(text: str) -> bool:
    return bool(BLOCK_RE.search(text))


def is_complete(text: str, min_len: int, max_len: int) -> bool:
    if not (min_len <= len(text) <= max_len):
        return False
    if text.endswith("..."):
        return False
    if text.count('"') % 2 or text.count("(") != text.count(")"):
        return False
    if text[-1] not in '.?!")':
        return False
    if END_STOP.search(text):
        return False
    return True


def sentence_case(text: str) -> str:
    """Kapitalkan awal kalimat tanpa mengubah singkatan di tengah teks."""
    text = text.strip()
    if not text:
        return text
    return re.sub(r"(^|[.!?]\s+)([a-z])",
                  lambda m: m.group(1) + m.group(2).upper(), text)


def is_meme_like(row: "MemeRow") -> bool:
    """Saring foto/acara acak: harus ada teks meme, template, reaksi, atau cue humor.

    Filter ini tidak sempurna, tetapi membuang baris yang jelas hanya berupa
    deskripsi foto biasa. Baris yang lolos tetap diaudit lewat check_dataset.
    """
    text = (row.caption + " " + row.target).lower()
    return bool(row.quote or row.template or is_conversational(row.target)
                or any(c in text for c in STRICT_MEME_CUES))


def answer_is_clean(text: str, min_chars: int = 24,
                    min_words: int = 4) -> bool:
    """Tolak jawaban kosong, fragmen, atau kalimat yang menggantung."""
    text = text.strip()
    if len(text) < min_chars or len(text.split()) < min_words:
        return False
    if text[-1] not in '.?!)\"':
        return False
    return not END_STOP.search(text)


def target_is_clean(text: str) -> bool:
    low = text.lower()
    if any(low.startswith(s) for s in BAD_TARGET_STARTS):
        return False
    return not any(p in low for p in BAD_TARGET_PHRASES)


def balance_quotes(text: str) -> str:
    """Buang ekor setelah tanda kutip yang tidak punya pasangan."""
    while text.count('"') % 2:
        i = text.rfind('"')
        if i <= 0:
            return ""
        text = text[:i].rstrip(" ,;:-")
    return text


def shorten(text: str, limit: int, sentence: bool = True) -> str:
    """Potong di batas kalimat/kata terdekat; jangan tinggalkan kalimat gantung."""
    text = text.strip()
    if len(text) <= limit:
        return ensure_end(balance_quotes(text))
    cut = text[:limit]
    if sentence:
        ends = [m.end() for m in re.finditer(r"[.!?]", cut)]
        if ends and ends[-1] >= int(limit * 0.55):
            return ensure_end(balance_quotes(cut[:ends[-1]].strip()))
    if " " in cut:
        cut = cut[:cut.rfind(" ")]
    cut = cut.rstrip(" ,;:-")
    return ensure_end(balance_quotes(cut))


def ensure_end(text: str) -> str:
    text = balance_quotes(text.strip())
    if text and text[-1] not in '.?!)\'"':
        text += "."
    return text


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def fit_sentences(text: str, limit: int) -> str:
    """Ambil kalimat utuh sebanyak yang muat; jangan pernah potong di tengah."""
    text = balance_quotes(text.strip())
    parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text) if p.strip()]
    out = []
    for part in parts:
        candidate = " ".join(out + [part])
        if len(candidate) <= limit:
            out.append(part)
        else:
            break
    return ensure_end(" ".join(out)) if out else ""


def clean_answer(text: str, limit: int) -> str:
    """Jawaban naratif: buang tanda kutip bersarang, lalu ambil kalimat utuh."""
    text = text.replace('"', " ")
    text = re.sub(r"\s+", " ", text).strip()
    return fit_sentences(text, limit)


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower())
            if len(w) > 2 and w not in STOPWORDS}


def jaccard(a: str, b: str) -> tuple[float, int]:
    A, B = content_words(a), content_words(b)
    if not A or not B:
        return 0.0, 0
    inter = len(A & B)
    return inter / len(A | B), inter


# --------------------------------------------------------------------------- #
# ekstraksi fitur
# --------------------------------------------------------------------------- #
DOUBLE_QUOTE_RE = re.compile(r'"([^"]{3,180})"')


def extract_quotes(text: str) -> list[str]:
    """Ambil teks yang dikutip di dalam deskripsi meme (isi tulisan meme)."""
    found = [m.group(1) for m in DOUBLE_QUOTE_RE.finditer(text)]
    out = []
    for s in found:
        s = s.strip(" .,;:")
        if len(s) < 8 or is_blocked(s) or not looks_indonesian(s):
            continue
        if s.lower() in {"meme", "caption", "teks", "gambar"}:
            continue
        if s not in out:
            out.append(s)
    return out


TOPIC_KEYWORDS = {
    "kerja": ("kerja", "bekerja", "pekerjaan", "kantor", "lembur", "gaji",
              "bos", "deadline", "meeting", "resign", "magang", "interview"),
    "sekolah": ("sekolah", "kelas", "guru", "ujian", "pr", "tugas", "pelajaran"),
    "kuliah": ("kuliah", "kampus", "dosen", "mahasiswa", "skripsi",
               "semester", "ujian", "tugas"),
    "cinta": ("pacar", "gebetan", "cinta", "putus", "jomblo", "nikah",
              "hubungan", "mantan", "pdkt"),
    "keluarga": ("ibu", "ayah", "mama", "papa", "keluarga", "adik", "kakak",
                 "orang tua"),
    "uang": ("uang", "duit", "gaji", "miskin", "kaya", "dompet", "harga",
             "mahal", "hemat"),
    "makanan": ("makan", "nasi", "mie", "gorengan", "lapar", "diet", "kopi",
                "camilan", "jajan"),
    "tidur": ("tidur", "ngantuk", "insomnia", "bantal", "kasur", "mimpi",
              "rebahan"),
    "game": ("game", "rank", "mobile legends", "ml", "pubg", "ff",
             "valorant", "gamer", "mabar"),
    "medsos": ("instagram", "ig", "tiktok", "twitter", "wa", "whatsapp",
               "chat", "story", "posting", "followers"),
    "olahraga": ("bola", "futsal", "gym", "lari", "badminton", "olimpiade",
                 "sepak bola", "olahraga"),
    "transport": ("ojol", "motor", "mobil", "macet", "angkot",
                  "kereta", "bensin"),
    "liburan": ("liburan", "healing", "pantai", "jalan-jalan", "traveling",
                "wisata"),
    "cuaca": ("hujan", "panas", "banjir", "gerah", "mendung"),
    "hewan": ("kucing", "ayam", "ikan", "burung", "kelinci", "hamster"),
    "teknologi": ("hp", "laptop", "wifi", "sinyal", "baterai", "charger",
                  "aplikasi", "internet"),
    "fashion": ("baju", "sepatu", "hijab", "rambut", "makeup", "outfit"),
    "kesehatan": ("sakit", "dokter", "obat", "demam", "tidur"),
}


def detect_topic(text: str) -> str | None:
    scores = {}
    for topic, words in TOPIC_KEYWORDS.items():
        n = 0
        for w in words:
            if " " in w:
                n += text.count(w)
            else:
                n += len(re.findall(r"\b" + re.escape(w) + r"\b", text))
        if n:
            scores[topic] = n
    if not scores:
        return None
    return max(scores, key=lambda k: (scores[k], -len(k)))


def topic_in_text(topic: str, text: str) -> bool:
    for w in TOPIC_KEYWORDS.get(topic, ()):
        if " " in w:
            if w in text:
                return True
        elif re.search(r"\b" + re.escape(w) + r"\b", text):
            return True
    return False


MAX_SFT_CAPTION = 650


def compose_caption(row: "MemeRow", limit: int) -> str:
    """Prompt yang selalu memuat tulisan meme, walau deskripsi aslinya panjang.

    Tanpa ini, pemotongan di tengah deskripsi bisa membuang justru teks meme
    yang menjadi inti jawaban (bug yang terlihat di sampel pertama).
    """
    cap = row.caption
    quote = row.quote
    if len(cap) <= limit:
        return cap
    if quote and quote in cap[:limit]:
        return shorten(cap, limit)
    if quote:
        suffix = f' teks: "{quote}"'
        head_limit = max(100, limit - len(suffix) - 1)
        head = shorten(cap, head_limit)
        head = re.sub(
            r"\b(teksnya|tulisan|caption|judulnya)\s*"
            r"(bilang|bertuliskan|berbunyi)?[.,:]?\s*$", "", head).strip()
        if head:
            candidate = f'{head} teks: "{quote}"'
            if len(candidate) <= limit:
                return candidate
            q = shorten(quote, max(40, limit - len(head) - 10))
            return f'{head} teks: "{q}"'[:limit]
    return shorten(cap, limit)


TEMPLATES = (
    (("spongebob",), "SpongeBob SquarePants"),
    (("patrick star", "patrick"), "Patrick Star"),
    (("squidward",), "Squidward"),
    (("mr krabs", "mr. krabs", "krabs"), "Mr. Krabs"),
    (("plankton",), "Plankton"),
    (("doge",), "Doge"),
    (("cheems",), "Cheems"),
    (("drake",), "Drake"),
    (("pepe",), "Pepe the Frog"),
    (("among us", "amogus"), "Among Us"),
    (("naruto",), "Naruto"),
    (("doraemon",), "Doraemon"),
    (("upin", "ipin"), "Upin & Ipin"),
    (("boboiboy",), "Boboiboy"),
    (("shinchan", "shin-chan"), "Shinchan"),
    (("goku",), "Goku"),
    (("one piece", "luffy"), "One Piece"),
    (("joker",), "Joker"),
    (("pikachu",), "Pikachu"),
    # "kucing" saja terlalu longgar: banyak deskripsi menyebut kucing sebagai
    # objek, bukan template. Hanya hitung kalau frasa meme-nya eksplisit.
    (("meme kucing", "kucing meme", "template kucing"), "meme kucing"),
)


def detect_template(text: str) -> str | None:
    for keys, label in TEMPLATES:
        for k in keys:
            if " " in k or "." in k:
                if k in text:
                    return label
            elif re.search(r"\b" + re.escape(k) + r"\b", text):
                return label
    return None


CONVERSATIONAL_RE = re.compile(
    r"\b(wkwk+|ngakak|lucu|gemas|gila|banget|sih|nih|kan|deh|dong|aku|gue|"
    r"gw|kita|jadi|kayak|kaya|relate|receh)\b")


def is_conversational(text: str) -> bool:
    return bool(CONVERSATIONAL_RE.search(text))


# --------------------------------------------------------------------------- #
# baris terkurasi
# --------------------------------------------------------------------------- #
@dataclass
class MemeRow:
    idx: int
    caption: str
    target: str
    label: str
    quotes: list[str] = field(default_factory=list)
    topic: str | None = None
    template: str | None = None
    aligned: bool = False
    group: str = ""

    @property
    def quote(self) -> str:
        return self.quotes[0] if self.quotes else ""


def curate_rows(csv_path: Path, limit: int = 0) -> tuple[list[MemeRow], dict]:
    """Baca CSV mentah -> baris aman + statistik filter."""
    stats = {
        "raw": 0, "safe_label": 0, "blocked": 0, "incomplete": 0,
        "not_meme": 0, "duplicate": 0, "aligned": 0, "quotes": 0,
    }
    rows: list[MemeRow] = []
    seen_caption, seen_pair = set(), set()
    target_counts: dict[str, int] = {}

    with open(csv_path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for idx, raw in enumerate(reader):
            stats["raw"] += 1
            if limit and stats["raw"] > limit:
                break
            label = str(raw.get("label", "")).strip().lower()
            if label not in SAFE_LABELS:
                continue
            stats["safe_label"] += 1

            caption = normalize_text(raw.get("caption", ""))
            target = normalize_text(raw.get("target_caption", ""))
            # Lead-in seperti "konteks:" bukan jawaban; buang tanpa membuang
            # isi kalimatnya.
            target = re.sub(
                r"^(konteks|konteksnya|penjelasan|maksudnya)\s*:\s*",
                "", target).strip()
            if is_blocked(caption) or is_blocked(target):
                stats["blocked"] += 1
                continue
            # "penghinaan" tidak tertangkap BLOCK_RE yang berbasis kata dasar.
            if "penghinaan" in caption or "penghinaan" in target:
                stats["blocked"] += 1
                continue
            if not is_complete(caption, 60, 1200) or not is_complete(target, 70, 900):
                stats["incomplete"] += 1
                continue
            if not target_is_clean(target):
                stats["incomplete"] += 1
                continue

            cap_key = re.sub(r"[^a-z0-9]+", "", caption)[:160]
            pair_key = cap_key + "|" + re.sub(r"[^a-z0-9]+", "", target)[:120]
            if cap_key in seen_caption or pair_key in seen_pair:
                stats["duplicate"] += 1
                continue
            if target_counts.get(target, 0) >= 2:
                stats["duplicate"] += 1
                continue

            jac, shared = jaccard(caption, target)
            aligned = jac >= 0.055 and shared >= 2
            quotes = extract_quotes(caption)
            row = MemeRow(
                idx=idx, caption=caption, target=target, label=label,
                quotes=quotes,
                topic=detect_topic(caption) or detect_topic(target),
                template=detect_template(caption),
                aligned=aligned,
            )
            if not is_meme_like(row):
                stats["not_meme"] += 1
                continue
            rows.append(row)
            seen_caption.add(cap_key)
            seen_pair.add(pair_key)
            target_counts[target] = target_counts.get(target, 0) + 1
            stats["aligned"] += int(aligned)
            stats["quotes"] += int(bool(quotes))

    for i, row in enumerate(rows):
        row.group = f"meme-{i:04d}"
    stats["clean"] = len(rows)
    return rows, stats


# --------------------------------------------------------------------------- #
# pembentukan pasangan SFT
# --------------------------------------------------------------------------- #
EXPLAIN_TEMPLATES = (
    'Jelaskan meme ini: {caption}',
    'Apa makna meme berikut? {caption}',
    'Tolong artikan meme ini: {caption}',
    'Meme ini maksudnya apa? {caption}',
    'Bantu jelaskan meme ini ya: {caption}',
)

MESSAGE_TEMPLATES = (
    'Apa pesan yang mau disampaikan meme ini? {caption}',
    'Menurutmu, apa sindiran dari meme ini? {caption}',
    'Apa poin utama meme ini? {caption}',
)

REACTION_TEMPLATES = (
    'Kasih reaksi lucu buat meme ini: {caption}',
    'Kalau kamu lihat meme ini, reaksimu apa? {caption}',
    'Komentari meme ini dengan santai: {caption}',
)

TEXT_TEMPLATES = (
    'Apa tulisan yang ada di meme ini? {caption}',
    'Sebutkan teks utama meme ini: {caption}',
    'Teks di meme ini apa? {caption}',
)

CAPTION_TEMPLATES = (
    "Bikin caption meme tentang {topic} untuk meme ini: {caption}",
    "Kasih caption lucu soal {topic} berdasarkan meme ini: {caption}",
    "Tolong buat teks meme bertema {topic} dari deskripsi ini: {caption}",
)

TEMPLATE_TEMPLATES = (
    'Meme ini pakai karakter atau template apa? {caption}',
    'Template meme ini apa ya? {caption}',
)

TOPIC_TEMPLATES = (
    'Meme ini temanya apa? {caption}',
    'Meme ini paling cocok masuk kategori apa? {caption}',
)

CONTINUE_TEMPLATES = (
    'Lanjutkan caption meme ini: {first}',
    'Teruskan teks meme berikut: {first}',
)


def _pick(rng: random.Random, items):
    return items[rng.randrange(len(items))]


def make_pairs(row: MemeRow, max_question: int = 460,
               max_answer: int = 300) -> list[tuple[str, str]]:
    """Satu meme -> beberapa tugas SFT yang saling melengkapi."""
    rng = random.Random(row.idx * 1_000_003 + 7)
    if len(row.caption) > MAX_SFT_CAPTION:
        return []
    caption = compose_caption(row, max_question)
    target = shorten(row.target, max_answer)
    quote = shorten(row.quote, 180) if row.quote else ""
    caption_quote = (quote if len(quote) >= 20 and len(quote.split()) >= 3
                     else "")
    topic_ok = bool(row.topic and topic_in_text(row.topic, caption))
    pairs: list[tuple[str, str]] = []
    if not caption or not target:
        return pairs

    explain = ensure_end(target)
    if answer_is_clean(explain, 40, 8):
        pairs.append((_pick(rng, EXPLAIN_TEMPLATES).format(caption=caption),
                      explain))

    if any(k in row.target for k in ("pesan", "sindir", "satire", "kritik",
                                     "makna", "maksud", "tentang")) and \
            answer_is_clean(explain, 40, 8):
        pairs.append((_pick(rng, MESSAGE_TEMPLATES).format(caption=caption),
                      explain))

    reaction = ensure_end(shorten(target, 240))
    if is_conversational(row.target) and answer_is_clean(reaction, 30, 6):
        pairs.append((_pick(rng, REACTION_TEMPLATES).format(caption=caption),
                      reaction))

    if quote:
        pairs.append((
            _pick(rng, TEXT_TEMPLATES).format(caption=caption),
            f'Tulisan di meme itu: "{quote}"',
        ))

    if topic_ok and caption_quote:
        pairs.append((
            _pick(rng, CAPTION_TEMPLATES).format(
                topic=row.topic, caption=caption),
            ensure_end(caption_quote),
        ))

    if topic_ok:
        pairs.append((
            _pick(rng, TOPIC_TEMPLATES).format(caption=caption),
            f"Tema meme ini: {row.topic}.",
        ))

    if row.template:
        first = shorten(row.target.split(".")[0], 120)
        if len(first) >= 20 and len(first.split()) >= 3:
            pairs.append((
                _pick(rng, TEMPLATE_TEMPLATES).format(caption=caption),
                ensure_end(f"Template meme ini: {row.template}. {first}"),
            ))

    words = quote.split()
    if len(words) >= 10:
        cut = max(3, len(words) // 2)
        first, second = " ".join(words[:cut]), " ".join(words[cut:])
        if len(second) >= 12 and len(second.split()) >= 3:
            pairs.append((
                _pick(rng, CONTINUE_TEMPLATES).format(first=first),
                ensure_end(second),
            ))

    # buang pasangan yang kepanjangan / kosong / mengandung newline
    out = []
    for user, assistant in pairs:
        user = " ".join(user.split())
        assistant = sentence_case(" ".join(assistant.split()))
        if not user or not answer_is_clean(assistant, 10, 2):
            continue
        if assistant.lower() in user.lower():
            continue  # jawaban yang hanya mengulang pertanyaan bukan sinyal
        if len(user) > max_question or len(assistant) > max_answer:
            continue
        out.append((user, assistant))
    return out


def build_sft(rows: list[MemeRow], max_question: int = 460,
              max_answer: int = 300) -> tuple[list[tuple[str, str, str]], dict]:
    """Gabungkan pasangan dari meme + contoh obrolan inti, tanpa duplikat."""
    triples: list[tuple[str, str, str]] = []
    seen = set()
    generated = 0
    for row in rows:
        if not row.aligned:
            continue
        for user, assistant in make_pairs(row, max_question, max_answer):
            key = (user.lower(), assistant.lower())
            if key in seen:
                continue
            if assistant.lower() in user.lower():
                continue
            seen.add(key)
            triples.append((row.group, user, assistant))
            generated += 1

    core_added = 0
    for group, user, assistant in CORE_EXAMPLES:
        user = " ".join(user.split())
        assistant = " ".join(assistant.split())
        key = (user.lower(), assistant.lower())
        if key in seen:
            continue
        seen.add(key)
        triples.append((group, user, assistant))
        core_added += 1

    return triples, {"generated": generated, "core": core_added}


def make_eval_tasks(row: MemeRow, max_question: int = 460) -> list[dict]:
    """Tugas evaluasi dari meme held-out (tidak pernah masuk SFT)."""
    if len(row.caption) > MAX_SFT_CAPTION:
        return []
    caption = compose_caption(row, max_question)
    target = sentence_case(ensure_end(shorten(row.target, 300)))
    quote = sentence_case(shorten(row.quote, 180)) if row.quote else ""
    topic_ok = bool(row.topic and topic_in_text(row.topic, caption))
    tasks = []
    rng = random.Random(row.idx * 7_919 + 17)

    if answer_is_clean(target, 40, 8):
        tasks.append({
            "kind": "explain",
            "group": row.group,
            "prompt": _pick(rng, EXPLAIN_TEMPLATES).format(caption=caption),
            "reference": target,
        })
    if quote:
        tasks.append({
            "kind": "text",
            "group": row.group,
            "prompt": _pick(rng, TEXT_TEMPLATES).format(caption=caption),
            "reference": quote,
        })
    if topic_ok and quote and len(quote) >= 20:
        tasks.append({
            "kind": "caption",
            "group": row.group,
            "prompt": _pick(rng, CAPTION_TEMPLATES).format(
                topic=row.topic, caption=caption),
            "reference": ensure_end(quote),
        })
    if is_conversational(row.target) and answer_is_clean(target, 30, 6):
        tasks.append({
            "kind": "reaction",
            "group": row.group,
            "prompt": _pick(rng, REACTION_TEMPLATES).format(caption=caption),
            "reference": target,
        })
    if topic_ok:
        tasks.append({
            "kind": "topic",
            "group": row.group,
            "prompt": _pick(rng, TOPIC_TEMPLATES).format(caption=caption),
            "reference": row.topic,
        })
    return tasks


def build_eval_tasks(rows: list[MemeRow], val_groups: set[str],
                     max_per_kind: int = 40, seed: int = SPLIT_SEED) -> list[dict]:
    tasks = []
    for row in rows:
        if row.aligned and row.group in val_groups:
            tasks.extend(make_eval_tasks(row))
    rng = random.Random(seed)
    by_kind: dict[str, list[dict]] = {}
    for task in tasks:
        by_kind.setdefault(task["kind"], []).append(task)
    chosen = []
    for kind in sorted(by_kind):
        items = by_kind[kind]
        rng.shuffle(items)
        chosen.extend(items[:max_per_kind])
    return chosen


# --------------------------------------------------------------------------- #
# penulisan file
# --------------------------------------------------------------------------- #
def write_sft(path: Path, triples, header: str = "") -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = []
    if header:
        blocks.append(header.strip())
    for group, user, assistant in triples:
        blocks.append(
            f"GROUP: {group}\nUSER: {user}\nASSISTANT: {assistant}")
    path.write_text(("\n\n" + BLOCK_SEP + "\n\n").join(blocks) + "\n",
                    encoding="utf-8")
    return len(triples)


def write_extra(path: Path, rows: list[MemeRow], train_groups: set[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    docs = []
    for row in rows:
        if row.group not in train_groups:
            continue
        # caption selalu dipakai; komentar hanya kalau selaras dengan caption
        docs.append(row.caption + ("\n" + row.target if row.aligned else ""))
    path.write_text("\n\n".join(docs) + "\n", encoding="utf-8")
    return len(docs)


def write_eval(path: Path, tasks: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for task in tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")
    return len(tasks)


def write_split_manifest(path: Path, train_groups, val_groups,
                         seed: int = SPLIT_SEED,
                         val_fraction: float = VAL_FRACTION) -> None:
    """Simpan split per-grup supaya finetune, eval, dan build memakai set yang sama."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "val_fraction": val_fraction,
        "train": sorted(g for g in train_groups if g),
        "val": sorted(g for g in val_groups if g),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def split_rows(rows: list[MemeRow], val_fraction: float = VAL_FRACTION,
               seed: int = SPLIT_SEED):
    train_groups, val_groups = split_group_ids(
        [r.group for r in rows], val_fraction, seed)
    return train_groups, val_groups
