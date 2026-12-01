"""속도·정확도 개선 테스트: 용어 힌트, qwen-fast(0.6B), OpenVINO 컴파일 캐시, 벤치마크 도우미."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench  # noqa: E402
import lecture_tools as lt  # noqa: E402
import transcribe as tr  # noqa: E402


@pytest.fixture(autouse=True)
def _output_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSCRIBE_OUTPUT_DIR", str(tmp_path / "output"))


SLIDES = """Data Link Control Protocols
Flow Control: Stop-and-Wait, Sliding Window
Sliding Window protocol uses sequence numbers
Error Control: ARQ (Automatic Repeat reQuest)
Go-Back-N ARQ and Selective Reject ARQ
Go-Back-N ARQ: the sender keeps a window of frames
HDLC frame structure, bit stuffing, FCS CRC
흐름 제어는 수신 버퍼가 넘치지 않도록 합니다
Page 3 of 40 Figure 7.2"""


# ---------- 용어 뽑기 ----------
def test_extract_terms_prefers_phrases_and_acronyms():
    terms = lt.extract_terms(SLIDES)
    assert {"Sliding Window", "Go-Back-N ARQ", "HDLC", "FCS", "CRC", "Stop-and-Wait", "reQuest"} <= set(terms)
    # 구문에 들어 있는 단어는 따로 넣지 않음
    assert "Sliding" not in terms and "Window" not in terms
    # 불용어·쪽 번호·한국어는 빠짐
    assert not {"the", "of", "Page", "Figure", "and"} & set(terms)
    assert all(t.isascii() for t in terms)
    # 약어가 평범한 소문자 단어보다 앞
    assert terms.index("HDLC") < terms.index("sender")


def test_extract_terms_joiners_and_junk():
    terms = lt.extract_terms("Stop and Wait ARQ\nStop and Wait flow\nbit is set\nbit is set\nFlagFCSInformationControlAddressFlag")
    assert terms[0] == "Stop and Wait" and "bit is set" not in terms
    assert not any(len(t) > 20 for t in terms)


def test_extract_terms_limit_and_case():
    text = "tcp TCP TCP udp\nTCP handshake"
    terms = lt.extract_terms(text, limit=2)
    # 같은 단어 반복은 구문이 아니고, 가장 흔한 표기(TCP)로 한 번만
    assert terms == ["TCP", "udp"]


def test_slide_terms_reads_pdfs_and_skips_broken(monkeypatch, tmp_path):
    good, bad = tmp_path / "a.pdf", tmp_path / "b.pdf"

    def fake_pdf_text(pdf, pages=""):
        if pdf == bad:
            raise ValueError("broken")
        return 1, "=== p.1 ===\n" + SLIDES
    monkeypatch.setattr(lt, "pdf_text", fake_pdf_text)
    terms = lt.slide_terms([good, bad])
    assert "Sliding Window" in terms.split(", ") and "Go-Back-N ARQ" in terms.split(", ")
    assert "p.1" not in terms


def test_clip_hints_cuts_on_word_boundary():
    hints = ", ".join(f"term{i}" for i in range(100))
    clipped = tr._clip_hints(hints, 40)
    assert len(clipped) <= 40 and not clipped.endswith(",") and clipped.startswith("term0, term1")
    assert tr._clip_hints("", 40) is None and tr._clip_hints(None, 40) is None
    assert "Sliding Window" in tr.qwen_context("Sliding Window, ARQ")
    assert tr.qwen_context("  ") is None


# ---------- Whisper 계열(ko 엔진)에 힌트 전달 ----------
class _FakeWhisper:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        return iter([SimpleNamespace(start=0, end=2, text="정상 문장")]), None


@pytest.mark.parametrize("hints, expected", [(None, None), ("Sliding Window, ARQ", "Sliding Window, ARQ")])
def test_faster_whisper_gets_hotwords_only_with_hints(monkeypatch, hints, expected):
    fake = _FakeWhisper()
    monkeypatch.setattr(tr, "_whisper_model", lambda *a, **k: fake)
    monkeypatch.setattr(tr, "_decode_from", lambda audio, s: (np.zeros(tr.SR * 5, np.float32), 5.0))
    assert list(tr.run_whisper("a.m4a", "ko", "m", hints=hints)) == [(0.0, "정상 문장")]
    assert fake.calls[0].get("hotwords") == expected


def test_openvino_whisper_hotwords_fall_back_when_unsupported():
    calls = []

    class Pipe:
        def generate(self, audio, **kw):
            calls.append(kw)
            if "hotwords" in kw:
                raise RuntimeError("Unsupported property hotwords")
            return SimpleNamespace(chunks=[SimpleNamespace(start_ts=0.0, text=" 문장 ")], texts=["문장"])

    assert tr._openvino_rows(Pipe(), np.zeros(tr.SR, np.float32), "ko", "ARQ") == [(0.0, "문장")]
    assert ["hotwords" in kw for kw in calls] == [True, False]
    with pytest.raises(RuntimeError):   # 힌트와 무관한 오류는 그대로 올려서 CPU로 넘어가게
        tr._openvino_rows(SimpleNamespace(generate=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("GPU lost"))),
                          np.zeros(tr.SR, np.float32), "ko", "ARQ")


def test_run_ko_passes_hints_to_every_backend(monkeypatch):
    seen = []
    monkeypatch.setattr(tr, "ensure_ko_model", lambda: "ct2")
    monkeypatch.setattr(tr, "run_whisper", lambda *a, **k: seen.append(k.get("hints")) or iter([]))
    monkeypatch.setattr(tr, "gpu_backend", lambda gpu=None: "cpu")
    list(tr.run_ko("a.m4a", hints="ARQ"))
    list(tr.run_ko("a.m4a"))
    assert seen == ["ARQ", None]


# ---------- Qwen: 0.6B 엔진과 context ----------
def _fake_audio(monkeypatch):
    monkeypatch.setattr(tr, "_qwen_language", lambda lang: "Korean")
    monkeypatch.setattr(tr, "_decode_from", lambda audio, start: (np.zeros(10 * tr.SR, np.float32), 10.0))
    monkeypatch.setattr(tr, "_speech_spans", lambda wav, sr: [(1.0, 3.0)])


@pytest.mark.parametrize("backend", ["cpu", "openvino", "mlx"])
def test_run_qwen_passes_variant_and_context_to_loader(monkeypatch, backend):
    _fake_audio(monkeypatch)
    seen = {}
    monkeypatch.setattr(tr, "gpu_backend", lambda gpu=None: backend)
    monkeypatch.setattr(tr, "ov_device", lambda: "GPU")

    def loader(name, result):
        def load(*args, **kwargs):
            seen[name] = kwargs
            return result
        return load
    monkeypatch.setattr(tr, "_qwen_torch", loader("torch", lambda piece, lang: "CPU"))
    monkeypatch.setattr(tr, "_qwen_mlx", loader("mlx", lambda piece, lang: "MLX"))
    monkeypatch.setattr(tr, "_qwen_openvino", loader("openvino", lambda piece, lang: ("GPU", "Korean")))
    rows = list(tr.transcribe("a.m4a", "qwen-fast", hints="Sliding Window, ARQ"))
    name = {"cpu": "torch"}.get(backend, backend)
    assert rows and seen[name]["variant"] == "qwen-fast"
    assert "Sliding Window, ARQ" in seen[name]["context"]


def test_qwen_default_engine_keeps_old_loader_calls(monkeypatch):
    """기본 qwen·힌트 없음이면 로더에 추가 인자를 안 넘김 (예전 동작 그대로)."""
    _fake_audio(monkeypatch)
    monkeypatch.setattr(tr, "gpu_backend", lambda gpu=None: "cpu")
    monkeypatch.setattr(tr, "_qwen_torch", lambda gpu=None: lambda piece, lang: "말")
    assert [t for _, t in tr.transcribe("a.m4a", "qwen")] == ["말"]


def test_qwen_variant_paths(monkeypatch, tmp_path):
    assert tr._qwen_variant("qwen")[1] == "Qwen/Qwen3-ASR-1.7B"
    assert tr._qwen_variant("qwen-fast")[1:4] == (
        "Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-0.6B-hf", "mlx-community/Qwen3-ASR-0.6B-8bit")
    monkeypatch.setattr(tr, "QWEN_FAST_OV_DIR", tmp_path / "fast")
    assert tr._qwen_variant("qwen-fast")[0] == tmp_path / "fast"
    with pytest.raises(ValueError):
        tr._qwen_variant("qwen-huge")


def test_export_qwen_fast_uses_small_checkpoint(monkeypatch, tmp_path):
    import subprocess
    commands = []
    out = tmp_path / "models" / "fast"
    monkeypatch.setattr(tr, "QWEN_FAST_OV_DIR", out)
    monkeypatch.setattr(tr, "ensure_export_env", lambda *a: "py")

    def fake_run(cmd, **kw):
        commands.append(cmd)
        # 한글 Windows에서 출력이 파일로 갈 때 변환기가 cp949로 죽지 않게 UTF-8 강제
        assert kw["env"]["PYTHONUTF8"] == "1" and kw["env"]["PYTHONIOENCODING"] == "utf-8"
        Path(cmd[-1]).mkdir(parents=True)
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert tr.ensure_qwen_ov_model("qwen-fast") == str(out)
    assert "Qwen/Qwen3-ASR-0.6B" in commands[0] and out.is_dir()


def test_qwen_openvino_sends_context_and_drops_it_if_unsupported(tmp_path, monkeypatch):
    statuses = SimpleNamespace(RUNNING=0, STOP=1)
    calls = []

    class Pipeline:
        def __init__(self, path, device):
            pass

        def generate(self, audio, *, max_new_tokens, streamer, **kwargs):
            calls.append(kwargs)
            if "context" in kwargs and len(calls) == 1:
                raise TypeError("generate() got an unexpected keyword argument 'context'")
            return SimpleNamespace(texts=["ok"], languages=["Korean"])

    monkeypatch.setitem(sys.modules, "openvino_genai",
                        SimpleNamespace(ASRPipeline=Pipeline, StreamingStatus=statuses))
    monkeypatch.setattr(tr, "QWEN_FAST_OV_DIR", tmp_path)
    monkeypatch.setattr(tr, "_models", {})
    run = tr._qwen_openvino("GPU", variant="qwen-fast", context="강의 자료의 용어: ARQ")
    wav = np.zeros(tr.SR, np.float32)
    assert run(wav, "Korean") == ("ok", "Korean")
    assert run(wav, "Korean") == ("ok", "Korean")
    assert [("context" in c) for c in calls] == [True, False, False]   # 한 번 거절되면 다시 안 보냄


def test_qwen_openvino_missing_fast_model_points_to_install_flag(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "openvino_genai",
                        SimpleNamespace(ASRPipeline=object, StreamingStatus=None))
    monkeypatch.setattr(tr, "QWEN_FAST_OV_DIR", tmp_path / "none")
    with pytest.raises(tr._OVStartError, match="--export-qwen-fast"):
        tr._qwen_openvino("GPU", variant="qwen-fast")


def test_qwen_torch_uses_prompt_for_context():
    class Processor:
        def apply_transcription_request(self, audio, language=None, prompt=None, tokenize=True, **kwargs):
            pass
    assert tr._accepts(Processor().apply_transcription_request, "prompt")
    assert not tr._accepts(lambda piece, language=None: None, "context")
    assert tr._accepts(lambda piece, **kw: None, "context")


# ---------- OpenVINO 컴파일 캐시 ----------
def test_ov_pipeline_uses_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(tr, "OV_CACHE_DIR", tmp_path / "cache")
    made = []

    class WithCache:
        def __init__(self, path, device, **props):
            made.append(props)

    class WithoutCache:
        def __init__(self, path, device):
            made.append({})

    tr._ov_pipeline(WithCache, "m", "GPU")
    tr._ov_pipeline(WithoutCache, "m", "GPU")
    assert made == [{"CACHE_DIR": str(tmp_path / "cache")}, {}]
    assert (tmp_path / "cache").is_dir()


def test_ov_pipeline_reraises_real_device_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(tr, "OV_CACHE_DIR", tmp_path / "cache")

    class Broken:
        def __init__(self, *a, **k):
            raise RuntimeError("GPU device not found")
    with pytest.raises(RuntimeError, match="GPU device"):
        tr._ov_pipeline(Broken, "m", "GPU")


def test_ov_cache_can_be_disabled(monkeypatch):
    monkeypatch.setenv("TRANSCRIBE_NO_OV_CACHE", "1")
    made = []

    class Pipe:
        def __init__(self, path, device, **props):
            made.append(props)
    tr._ov_pipeline(Pipe, "m", "GPU")
    assert made == [{}]


# ---------- 결과 저장·라우팅 ----------
def test_qwen_fast_has_its_own_result_file(tmp_path, monkeypatch):
    audio = tmp_path / "강의.m4a"
    audio.write_bytes(b"x")
    seen = {}
    monkeypatch.setattr(tr, "transcribe", lambda *a, **k: seen.update(args=a, kw=k) or iter([(0.0, "문장")]))
    out = tr.transcribe_to_file(str(audio), "qwen-fast", hints="ARQ")
    assert out.name == "강의.qwen-fast.txt"
    assert seen["args"][1] == "qwen-fast" and seen["kw"]["hints"] == "ARQ"
    assert tr.finished_outputs(audio) == ["qwen-fast"]


# ---------- 벤치마크 도우미 ----------
@pytest.mark.parametrize("spec, expected", [
    ("qwen", ("qwen", None, False)),
    ("qwen:ko", ("qwen", "ko", False)),
    ("qwen-fast+hints", ("qwen-fast", None, True)),
    ("ko:ko+hints", ("ko", "ko", True)),
])
def test_bench_parse_config(spec, expected):
    cfg = bench.parse_config(spec)
    assert (cfg["engine"], cfg["lang"], cfg["hints"]) == expected


def test_bench_rejects_unknown_engine():
    with pytest.raises(ValueError):
        bench.parse_config("whisper")


def test_bench_strips_qwen_language_prefix():
    assert bench._strip_language_prefix("language Korean<asr_text>안녕하세요 TCP") == "안녕하세요 TCP"
    assert bench._strip_language_prefix("language EnglishHello world") == "Hello world"
    assert bench._strip_language_prefix("그냥 텍스트") == "그냥 텍스트"


def test_bench_runs_configs_and_writes_summary(tmp_path, monkeypatch, capsys):
    audio = tmp_path / "rec.wav"
    audio.write_bytes(b"x")
    monkeypatch.setattr(tr, "_decode_from", lambda a, s: (np.zeros(20 * tr.SR, np.float32), 20.0))
    monkeypatch.setattr(tr, "gpu_backend", lambda gpu=None: "cpu")
    used = []

    def fake_transcribe(path, engine, lang=None, gpu=None, **kw):
        used.append((engine, lang, kw.get("hints")))
        tr.log("Qwen3-ASR 구간 재시도: 00:00:01 (자동 언어 감지)")
        return iter([(0.0, f"{engine} 결과")])
    monkeypatch.setattr(tr, "transcribe", fake_transcribe)
    monkeypatch.setattr(sys, "argv", ["bench.py", str(audio), "--start", "0", "--duration", "10",
                                      "--configs", "ko,qwen:ko,qwen-fast+hints", "--hints", "ARQ", "--repeat", "1"])
    bench.main()
    assert used == [("ko", None, None), ("qwen", "ko", None), ("qwen-fast", None, "ARQ")]
    summaries = list((tmp_path / "output").rglob("summary.md"))
    assert len(summaries) == 1
    text = summaries[0].read_text(encoding="utf-8")
    assert "| qwen-fast+hints |" in text and "| 1 |" in text   # 재시도 1회 집계
    assert (summaries[0].parent / "qwen-fast+hints.txt").read_text(encoding="utf-8").startswith("[00:00:00]")


# ---------- MCP: 슬라이드 용어를 변환 작업에 넘김 ----------
def test_prepare_lecture_note_sends_slide_terms_as_hints(tmp_path, monkeypatch):
    mcp_server = pytest.importorskip("transcribe_mcp")
    pdf = tmp_path / "datalink.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    (tmp_path / "datalink_rec.m4a").write_bytes(b"x")
    monkeypatch.setattr(mcp_server.lt, "pdf_text", lambda p, pages="": (40, "=== p.1 ===\n" + SLIDES))
    started = []
    monkeypatch.setattr(mcp_server, "start_transcription",
                        lambda path, **kw: started.append(kw) or "job_id: abc123\nstatus: queued")
    monkeypatch.setattr(mcp_server, "_duration", lambda p: 60.0)
    res = mcp_server.prepare_lecture_note(str(pdf), engine="qwen-fast", hints="Hamming distance")
    assert started[0]["engine"] == "qwen-fast"
    hints = started[0]["hints"].split(", ")
    assert hints[0] == "Hamming distance" and "Sliding Window" in hints and "HDLC" in hints
    assert "용어 힌트" in res
    saved = tr.work_dir(pdf) / "용어힌트.txt"
    assert saved.read_text(encoding="utf-8").splitlines() == hints[1:]

    started.clear()
    mcp_server.prepare_lecture_note(str(pdf), use_slide_terms=False)
    assert started[0]["hints"] is None


def test_start_transcription_accepts_qwen_fast_and_hints(tmp_path, monkeypatch):
    mcp_server = pytest.importorskip("transcribe_mcp")
    audio = tmp_path / "rec.m4a"
    audio.write_bytes(b"x")
    queued = []
    monkeypatch.setattr(mcp_server, "job_queue", SimpleNamespace(put=queued.append, queue=[]))
    monkeypatch.setattr(mcp_server, "_duration", lambda p: None)
    res = mcp_server.start_transcription(str(audio), engine="qwen-fast", hints="ARQ, HDLC")
    job = mcp_server.jobs[queued[0]]
    assert "status: queued" in res and job["engine"] == "qwen-fast" and job["hints"] == "ARQ, HDLC"


def test_bench_reports_device_from_first_run(tmp_path, monkeypatch):
    calls = []

    def fake_transcribe(path, engine, lang=None, gpu=None, **kw):
        if not calls:
            tr.log("모델 로드 중: qwen3-asr-1.7b-ov-int8 (Intel OpenVINO GPU)")
        calls.append(engine)
        return iter([(0.0, "문장")])
    monkeypatch.setattr(tr, "transcribe", fake_transcribe)
    r = bench.run_config(bench.parse_config("qwen"), tmp_path / "a.wav", None, 2)
    assert r["devices"] == ["Intel OpenVINO GPU"] and len(r["times"]) == 2
