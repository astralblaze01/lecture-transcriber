"""
강의 노트 처리: 삼성노트(.sdocx) 풀기, PDF 텍스트 추출, 책 문서(md/html) 만들기.
transcribe_mcp.py가 불러서 씀.
"""
import html as _html
import re
import zipfile
from pathlib import Path

AUDIO, PDF, IMAGE = "audio", "pdf", "image"


def sniff(head: bytes):
    """확장자 대신 파일 앞부분(시그니처)으로 종류 판별. 삼성노트는 내부 파일 이름이 제각각이라서."""
    if head.startswith(b"%PDF"):
        return PDF, ".pdf"
    if head[4:8] == b"ftyp":  # m4a, mp4, 3gp 등 (삼성노트 녹음은 3gp4 브랜드의 m4a)
        return AUDIO, ".mp4" if head[8:12] in (b"mp41", b"mp42", b"isom", b"qt  ") else ".m4a"
    if head.startswith(b"ID3") or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return AUDIO, ".mp3"
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return AUDIO, ".wav"
    if head.startswith(b"#!AMR"):
        return AUDIO, ".amr"
    if head.startswith(b"OggS"):
        return AUDIO, ".ogg"
    if head.startswith(b"\x89PNG"):
        return IMAGE, ".png"
    if head.startswith(b"\xff\xd8\xff"):
        return IMAGE, ".jpg"
    return None, None


def extract_note(note: Path, out_dir: Path | None = None) -> dict:
    """sdocx(압축 파일) 안의 녹음·PDF를 out_dir(기본: 노트 옆 '<이름>_추출')로 꺼냄. 이미 꺼냈으면 재사용."""
    out_dir = Path(out_dir) if out_dir else note.with_name(note.stem + "_추출")
    if not zipfile.is_zipfile(note):
        with note.open("rb") as f:
            head = f.read(16)
        raise ValueError(f"압축 형식이 아니에요 (앞부분: {head!r}). 삼성노트 앱에서 PDF/녹음을 직접 내보내 주세요.")

    out_dir.mkdir(parents=True, exist_ok=True)
    found = {AUDIO: [], PDF: [], IMAGE: 0}
    with zipfile.ZipFile(note) as z:
        for i, info in enumerate(sorted(z.infolist(), key=lambda x: x.filename)):
            if info.is_dir() or info.file_size < 64:
                continue
            with z.open(info) as f:
                head = f.read(16)
            kind, ext = sniff(head)
            if kind == IMAGE:
                found[IMAGE] += 1
                continue
            if kind not in (AUDIO, PDF):
                continue
            # 압축 내부 경로는 버리고 안전한 이름만 사용 (경로 조작 방지)
            base = re.sub(r"[^\w.\-가-힣]", "_", Path(info.filename).name) or "file"
            stem = Path(base).stem
            target = out_dir / f"{i:02d}_{stem}{ext}"
            if not target.exists() or target.stat().st_size != info.file_size:
                with z.open(info) as src, target.open("wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
            found[kind].append(target)
    # 노트 안 파일 이름 순서는 녹음 순서와 달라서, 녹음 시각 순으로 정렬
    found[AUDIO].sort(key=_recorded_at)
    return {"dir": out_dir, "audio": found[AUDIO], "pdf": found[PDF], "images": found[IMAGE]}


def _recorded_at(path: Path) -> str:
    try:
        import av  # faster-whisper와 함께 설치됨
        with av.open(str(path)) as c:
            return c.metadata.get("creation_time", "") or path.name
    except Exception:  # noqa: BLE001
        return path.name


def _parse_pages(spec: str, n: int):
    if not spec:
        return list(range(1, n + 1))
    pages = []
    for part in spec.replace(" ", "").split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            pages.extend(range(int(a or 1), int(b or n) + 1))
        elif part:
            pages.append(int(part))
    return [p for p in pages if 1 <= p <= n]


def pdf_text(pdf: Path, pages: str = "") -> tuple[int, str]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    n = len(reader.pages)
    blocks = []
    for p in _parse_pages(pages, n):
        try:
            t = (reader.pages[p - 1].extract_text() or "").strip()
        except Exception as e:  # noqa: BLE001
            t = f"(추출 실패: {e})"
        if len(t) < 15:
            t += "\n(텍스트가 거의 없음 — 그림/도표 위주 슬라이드일 수 있음)"
        blocks.append(f"=== p.{p} ===\n{t}")
    return n, "\n\n".join(blocks)


# ---------- 슬라이드 용어 → 음성 인식 힌트 ----------
# 교수님이 한국어 문장 사이에 섞어 말하는 영어 전문 용어(TCP, sliding window, Go-Back-N 등)를
# 슬라이드에서 뽑아 음성 인식 모델에 미리 알려 줌. 한국어 용어는 형태소 분석 없이 뽑으면 잡음이 많아 제외.
_LATIN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:[-+/.#'][A-Za-z0-9]+)*[+#]*")
_STOPWORDS = set("""
a an the and or but nor not no yes of to in on at by for from with without into onto over under than then
is are was were be been being am do does did done has have had having can could will would shall should may
might must it its this that these those there here which who whom whose what when where why how all any both
each few more most other some such only own same so too very just also as if else while about above below
between through during before after again further once out up down off he she they them his her their we
our you your i me my mine us one two three first second third last next new old use used using via per etc
e.g i.e vs page pages slide slides figure fig table chapter section example examples note notes see
lecture week part ok yes
""".split())


_JOINERS = {"and", "of", "to", "by", "in", "on", "for"}


def _is_word(tok: str) -> bool:
    """용어 후보가 될 만한 단어인지. 한 글자, PDF에서 단어가 붙어 버린 덩어리(FlagFCSInformation…)는 제외."""
    if len(tok) < 2 or (len(tok) > 20 and "-" not in tok):
        return False
    return not (len(tok) == 2 and tok.islower())


def extract_terms(text: str, limit: int = 60) -> list[str]:
    """텍스트에서 영어 전문 용어를 중요한 순서로 뽑음.
    여러 단어 용어(2~3단어, 두 번 이상)와 약어·단어를 한 줄로 세워 (나온 횟수 × 가중치) 순으로 고름.
    가중치: 약어(TCP) 3, 여러 단어 용어·대문자/하이픈 표기 2, 평범한 소문자 단어 1.
    긴 용어에 포함되는 짧은 용어와, 고른 용어에 들어 있는 단어는 빼서 힌트 길이를 아낌."""
    from collections import Counter, defaultdict

    words, phrases = Counter(), Counter()
    forms, first = defaultdict(Counter), {}
    for line in text.splitlines():
        tokens = [m.group(0).rstrip(".") for m in _LATIN.finditer(line)]
        for i, tok in enumerate(tokens):
            key = tok.lower()
            first.setdefault(key, len(first))
            forms[key][tok] += 1
            if _is_word(tok) and key not in _STOPWORDS:
                words[key] += 1
            for n in (2, 3):
                group = tokens[i:i + n]
                if len(group) < n or not all(_is_word(g) or (0 < j < n - 1 and g.lower() in _JOINERS)
                                             for j, g in enumerate(group)):
                    continue
                # 앞뒤 단어는 불용어가 아니어야 하고, 가운데만 and/of 같은 연결어 허용 ('Stop and Wait')
                if any(g.lower() in _STOPWORDS for g in (group[0], group[-1])) or (
                        n == 3 and group[1].lower() in _STOPWORDS and group[1].lower() not in _JOINERS):
                    continue
                if len({g.lower() for g in group}) < n:   # 'TCP TCP' 같은 같은 단어 반복은 용어가 아님
                    continue
                phrase = " ".join(group)
                if phrase not in line:                    # 줄 안에서 실제로 붙어 있던 단어만
                    continue
                pkey = phrase.lower()
                first.setdefault(pkey, len(first))
                forms[pkey][phrase] += 1
                phrases[pkey] += 1

    # 두 번 이상 나온 구문만. 더 긴 구문에 늘 같이 나오는 짧은 구문('Send sequence' ⊂ 'Send sequence number')은 버림
    phrases = {k: c for k, c in phrases.items() if c >= 2}
    phrases = {k: c for k, c in phrases.items()
               if not any(k != o and f" {k} " in f" {o} " and oc >= c for o, oc in phrases.items())}
    in_phrase = {w for k in phrases for w in k.split()}

    def best(key):
        return forms[key].most_common(1)[0][0]

    def weight(key):
        surface = best(key)
        if " " not in surface and surface.isupper() and 2 <= len(surface) <= 8:
            return 3            # 약어(TCP, ARQ)
        if " " in surface or surface != surface.lower() or re.search(r"[-+#\d/]", surface):
            return 2            # 여러 단어 용어, 대문자·하이픈 표기(Go-Back-N, reQuest)
        return 1                # 평범한 소문자 단어는 뒤로

    candidates = list(phrases.items()) + [(k, c) for k, c in words.items() if k not in in_phrase]
    candidates.sort(key=lambda kc: (-kc[1] * weight(kc[0]), first[kc[0]]))
    return [best(k) for k, _ in candidates[:limit]]


def slide_terms(pdfs, limit: int = 60) -> str:
    """강의 PDF들에서 뽑은 용어를 쉼표로 이은 문자열 (음성 인식 힌트용). 읽을 수 없으면 빈 문자열."""
    texts = []
    for pdf in pdfs:
        try:
            texts.append(pdf_text(Path(pdf))[1])
        except Exception:  # noqa: BLE001  (힌트는 없어도 변환은 됨)
            continue
    text = re.sub(r"^=== p\.\d+ ===$", "", "\n".join(texts), flags=re.M)
    return ", ".join(extract_terms(text, limit))


BOOK_CSS = """
:root{--ink:#222;--muted:#666;--line:#e3ddd2;--paper:#fffdf8;--mark:#fff1a8;--key-bg:#fff4e5;--key:#c2410c;--note-bg:#f1f4f8;--note:#64748b}
@media (prefers-color-scheme:dark){:root{--ink:#e8e4dc;--muted:#a8a29a;--line:#3a3631;--paper:#1c1a17;--mark:#5c4d0f;--key-bg:#3a2a18;--key:#fb923c;--note-bg:#252a31;--note:#94a3b8}}
body{background:var(--paper);color:var(--ink);font-family:"Noto Serif KR","Nanum Myeongjo",Batang,serif;
  line-height:1.85;font-size:17px;max-width:760px;margin:0 auto;padding:48px 20px 96px;word-break:keep-all}
h1{font-size:2em;line-height:1.3;margin:0 0 .3em}
h2{font-size:1.45em;margin:2.4em 0 .6em;padding-bottom:.3em;border-bottom:1px solid var(--line)}
h3{font-size:1.15em;margin:1.8em 0 .4em}
h1,h2,h3{font-family:"Pretendard","Malgun Gothic",sans-serif}
mark{background:var(--mark);color:inherit;padding:0 .15em;border-radius:3px}
strong{color:var(--key)}
blockquote{margin:1.4em 0;padding:.9em 1.1em;background:var(--note-bg);border-left:4px solid var(--note);border-radius:0}
blockquote.exam{background:var(--key-bg);border-left-color:var(--key)}
blockquote p{margin:.3em 0}
.math.display{overflow-x:auto;overflow-y:hidden;margin:1em 0;text-align:center}
td .math.display,th .math.display{margin:0;text-align:left}
code{font-family:Consolas,monospace;font-size:.9em;background:var(--line);padding:.1em .3em;border-radius:3px}
pre{background:var(--line);padding:1em;overflow-x:auto;border-radius:6px}
pre code{background:none;padding:0}
table{border-collapse:collapse;margin:1.2em 0;width:100%}
th,td{border:1px solid var(--line);padding:.45em .7em;text-align:left}
.src{color:var(--muted);font-size:.8em;font-family:"Pretendard","Malgun Gothic",sans-serif}
@media print{body{max-width:none;padding:0;font-size:11pt;background:#fff;color:#000}
  mark{background:#fff1a8}blockquote{background:#f1f4f8}blockquote.exam{background:#fff4e5}
  h2,h3{break-after:avoid}table,blockquote,pre,.math.display{break-inside:avoid}}
"""


KATEX_CDN = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
_MATH_DISPLAY = re.compile(r"\$\$(.+?)\$\$", re.S)
_MATH_INLINE = re.compile(r"(?<![\\$])\$(?![\s$])([^$\n]+?)(?<!\s)\$(?!\d)")


def markdown_to_book_html(md_text: str, title: str) -> str:
    """책 원고(마크다운)를 인쇄용 HTML로. '==텍스트=='는 형광펜, $...$/$$...$$는 KaTeX 수식,
    '> **시험 포인트** ...' 인용은 주황 박스, 그 밖의 인용은 회색 메모 박스로 표시."""
    import markdown

    # 코드 → 수식 순서로 보호한 뒤 마크다운 변환 (수식 안의 _ * \\ 가 망가지지 않게)
    saved = []

    def keep(kind):
        def _f(m):
            saved.append((kind, m.group(1) if kind != "code" else m.group(0)))
            return f"KEEPTOKEN{len(saved) - 1}END"
        return _f

    text = re.sub(r"```.*?```|`[^`]*`", keep("code"), md_text, flags=re.S)
    text = _MATH_DISPLAY.sub(keep("display"), text)
    text = _MATH_INLINE.sub(keep("inline"), text)
    text = re.sub(r"==(.+?)==", r"<mark>\1</mark>", text)
    # Python-Markdown은 문단 바로 다음 줄의 목록을 목록으로 안 봐서, 그 앞에 빈 줄을 넣어 줌
    lines, fixed = text.split("\n"), []
    for ln in lines:
        is_item = re.match(r"\s*(?:[-*+]|\d+\.)\s", ln)
        prev = fixed[-1] if fixed else ""
        if is_item and prev.strip() and not re.match(r"\s*(?:[-*+]|\d+\.)\s", prev) \
                and not prev.lstrip().startswith(("|", ">")) and not ln.startswith((" ", "\t")):
            fixed.append("")
        # 빈 줄로만 나뉜 인용 두 개는 Markdown이 한 박스로 합쳐서, 사이에 주석을 넣어 따로 둠
        if ln.lstrip().startswith(">") and len(fixed) >= 2 and not fixed[-1].strip() \
                and fixed[-2].lstrip().startswith(">"):
            fixed += ["<!-- -->", ""]
        fixed.append(ln)
    text = "\n".join(fixed)

    def restore_code(t):
        return re.sub(r"KEEPTOKEN(\d+)END",
                      lambda m: saved[int(m.group(1))][1] if saved[int(m.group(1))][0] == "code" else m.group(0), t)

    body = markdown.markdown(restore_code(text), extensions=["tables", "fenced_code", "sane_lists"])

    def restore_math(m):
        kind, tex = saved[int(m.group(1))]
        tag = "div" if kind == "display" else "span"
        return f'<{tag} class="math {kind}">{_html.escape(tex.strip())}</{tag}>'

    body = re.sub(r"KEEPTOKEN(\d+)END", restore_math, body)
    body = re.sub(r"<p>(<div class=\"math display\">.*?</div>)</p>", r"\1", body, flags=re.S)
    body = body.replace("<blockquote>\n<p><strong>시험 포인트", '<blockquote class="exam">\n<p><strong>시험 포인트')

    katex = (f'<link rel="stylesheet" href="{KATEX_CDN}/katex.min.css">'
             f'<script defer src="{KATEX_CDN}/katex.min.js"></script>'
             "<script>addEventListener('DOMContentLoaded',()=>{if(!window.katex)return;"
             "document.querySelectorAll('.math').forEach(e=>{try{katex.render(e.textContent,e,"
             "{displayMode:e.classList.contains('display'),throwOnError:false})}catch(_){}})})</script>"
             if saved and any(k != "code" for k, _ in saved) else "")
    return (f"<!doctype html><html lang='ko'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{_html.escape(title)}</title><style>{BOOK_CSS}</style>{katex}</head>"
            f"<body>{body}</body></html>")
