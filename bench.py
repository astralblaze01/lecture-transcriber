"""
속도·정확도 비교 벤치마크 — 같은 녹음 구간을 여러 설정으로 변환해서 시간과 결과를 나란히 저장해요.

사용
  python bench.py 녹음.m4a                                  # 9분부터 3분, 기본 설정들
  python bench.py 녹음.m4a --start 0 --duration 300 --slides 강의.pdf
  python bench.py 녹음.m4a --configs "ko,qwen,qwen+hints,qwen-fast+hints"
  python bench.py 녹음.m4a --batch-test                     # 인텔 GPU 배칭(실험) 속도도 측정

설정 이름: <엔진>[:<언어>][+hints]
  qwen          Qwen3-ASR 1.7B, 언어 자동(인텔 GPU) / 한국어(그 외)
  qwen:ko       언어를 한국어로 고정
  qwen+hints    슬라이드 용어 힌트 사용 (--slides 또는 --hints 필요)
  qwen-fast     Qwen3-ASR 0.6B
  ko            BatiSay 한국어 Whisper

결과: <출력 폴더>/<녹음 이름>/벤치마크/<시각>/ 에 설정별 .txt와 summary.md
- 첫 실행 시간에는 모델 로딩·컴파일이 포함돼요. --repeat 2(기본)면 두 번째(모델 재사용) 시간도 재요.
- "재시도"는 반복 인식·빈 결과 때문에 구간을 다시 변환한 횟수예요. 많으면 그만큼 느려져요.
- "CPU 전환"이 보이면 GPU로 못 돌고 CPU로 넘어간 거예요 (속도 비교가 무의미해짐).
"""
import argparse
import re
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transcribe as tr  # noqa: E402

DEFAULT_CONFIGS = "ko,qwen,qwen:ko,qwen+hints,qwen-fast,qwen-fast+hints"


def parse_config(spec: str) -> dict:
    """'qwen:ko+hints' → {'engine': 'qwen', 'lang': 'ko', 'hints': True}"""
    m = re.fullmatch(r"([\w-]+?)(?::(\w+))?(\+hints)?", spec.strip())
    if not m or m.group(1) not in tr.ENGINES:
        raise ValueError(f"설정 이름을 이해하지 못했어요: {spec} (엔진: {', '.join(tr.ENGINES)})")
    return {"name": spec.strip(), "engine": m.group(1), "lang": m.group(2), "hints": bool(m.group(3))}


def write_wav(path: Path, samples) -> None:
    import numpy as np
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(tr.SR)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


class LogCapture:
    """transcribe.py의 진행 메시지를 가로채서 재시도·CPU 전환·장치를 셈."""

    def __init__(self):
        self.messages = []
        self._orig = tr.log

    def __enter__(self):
        def capture(*a):
            msg = " ".join(map(str, a))
            self.messages.append(msg)
            self._orig(*a)
        tr.log = capture
        return self

    def __exit__(self, *exc):
        tr.log = self._orig

    def count(self, *words):
        return sum(any(w in m for w in words) for m in self.messages)

    def devices(self):
        return sorted({m.split("(", 1)[1].rstrip(")") for m in self.messages
                       if m.startswith("모델 로드 중") and "(" in m})


def run_config(cfg, wav_path, hints, repeat):
    times, rows, capture, devices = [], [], None, set()
    for _ in range(max(1, repeat)):
        with LogCapture() as capture:
            start = time.perf_counter()
            rows = list(tr.transcribe(str(wav_path), cfg["engine"], cfg["lang"], None,
                                      hints=hints if cfg["hints"] else None))
            times.append(time.perf_counter() - start)
        devices.update(capture.devices())   # 모델 로드 메시지는 첫 실행에만 나옴
    markers = sum(1 for _, t in rows if t in (tr.LOOP_MARKER, tr.QWEN_EMPTY_MARKER))
    return {
        "times": times, "rows": rows, "markers": markers,
        "retries": capture.count("재시도"),
        "cpu_fallback": capture.count("CPU로"),
        "devices": sorted(devices),
    }


# ---------- 실험: 인텔 GPU에서 Qwen3-ASR 여러 조각 동시 처리 ----------
_LANG_PREFIX = None


def _strip_language_prefix(text: str) -> str:
    """연속 배칭 출력의 'language Korean<asr_text>…' 머리말 제거."""
    global _LANG_PREFIX
    if _LANG_PREFIX is None:
        try:
            from transformers.models.qwen3_asr.processing_qwen3_asr import LANGUAGE_CODE_TO_NAME
            names = sorted(set(LANGUAGE_CODE_TO_NAME.values()), key=len, reverse=True)
        except ImportError:
            names = ["Korean", "English", "Chinese", "Japanese"]
        _LANG_PREFIX = re.compile(r"^\s*language\s+(?:%s)\s*(?:<asr_text>)?" % "|".join(map(re.escape, names)))
    return _LANG_PREFIX.sub("", text.replace("<|im_end|>", "")).strip()


def batch_test(variant, wav, device):
    """같은 조각들을 (가) 지금처럼 하나씩, (나) ContinuousBatchingPipeline으로 한꺼번에 처리해 시간 비교.
    공식 예제는 CPU만 보여줘서 GPU에서 되는지부터가 실험이에요. 실패해도 다른 결과에는 영향 없음."""
    import numpy as np

    model_dir = tr._qwen_variant(variant)[0]
    if not model_dir.is_dir():
        return f"{variant}: OpenVINO 모델이 없어 건너뜀"
    spans = tr._speech_spans(wav, tr.SR)
    cuts = tr._cut_points(wav, tr.SR, target_s=tr.QWEN_PIECE_S, spans=spans)
    pieces = []
    for a, b in zip(cuts, cuts[1:]):
        clips = tr._clips_in(spans, a, b, join=tr.QWEN_PIECE_S) if spans is not None else [[0.0, b - a]]
        if clips:
            pieces.append(np.ascontiguousarray(wav[int((a + clips[0][0]) * tr.SR):int((a + clips[-1][1]) * tr.SR)]))
    if not pieces:
        return f"{variant}: 말소리 조각이 없음"

    lines = [f"{variant} · {device} · 조각 {len(pieces)}개"]
    run = tr._qwen_openvino(device, **({"variant": variant} if variant != "qwen" else {}))
    run(pieces[0], None)  # 컴파일·첫 실행은 시간에서 뺌
    start = time.perf_counter()
    sequential = [run(p, None)[0] for p in pieces]
    seq_time = time.perf_counter() - start
    lines.append(f"  하나씩(지금 방식): {seq_time:.1f}초")

    try:
        import openvino as ov
        import openvino_genai as genai

        pipe = genai.ContinuousBatchingPipeline(str(model_dir), genai.SchedulerConfig(), device)
        config = genai.GenerationConfig()
        config.max_new_tokens = tr.QWEN_MAX_TOKENS
        warm = pipe.add_request(10_000, "", images=[], videos=[], audios=[ov.Tensor(pieces[0])],
                                generation_config=config)
        while pipe.has_non_finished_requests():
            pipe.step()
        warm.read_all()
        start = time.perf_counter()
        handles = [pipe.add_request(i, "", images=[], videos=[], audios=[ov.Tensor(p)], generation_config=config)
                   for i, p in enumerate(pieces)]
        while pipe.has_non_finished_requests():
            pipe.step()
        tokenizer = pipe.get_tokenizer()
        batched = [_strip_language_prefix(tokenizer.decode(h.read_all()[0].generated_ids)) for h in handles]
        cb_time = time.perf_counter() - start
    except Exception as exc:  # noqa: BLE001
        lines.append(f"  한꺼번에(연속 배칭): 실패 — {type(exc).__name__}: {exc}")
        return "\n".join(lines)
    same = sum(a.strip() == b.strip() for a, b in zip(sequential, batched))
    lines.append(f"  한꺼번에(연속 배칭): {cb_time:.1f}초 → {seq_time / cb_time:.2f}배"
                 f" · 결과가 똑같은 조각 {same}/{len(pieces)}")
    return "\n".join(lines), sequential, batched


def main():
    p = argparse.ArgumentParser(description="엔진·모델·힌트 조합별 속도와 결과 비교")
    p.add_argument("audio")
    p.add_argument("--start", type=float, default=540.0, help="시작 초 (기본 540 = 9분)")
    p.add_argument("--duration", type=float, default=180.0, help="길이 초 (기본 180 = 3분)")
    p.add_argument("--configs", default=DEFAULT_CONFIGS, help=f"쉼표로 구분 (기본 {DEFAULT_CONFIGS})")
    p.add_argument("--slides", nargs="+", metavar="PDF", help="용어 힌트를 뽑을 슬라이드 PDF")
    p.add_argument("--hints", help="직접 주는 용어 힌트 (쉼표로 구분)")
    p.add_argument("--repeat", type=int, default=2, help="설정마다 몇 번 돌릴지 (기본 2: 첫 실행 + 모델 재사용)")
    p.add_argument("--batch-test", action="store_true", help="인텔 GPU 연속 배칭 실험도 실행")
    a = p.parse_args()

    configs = [parse_config(c) for c in a.configs.split(",") if c.strip()]
    hints = ", ".join(filter(None, [a.hints, tr.slide_hints(a.slides)])) or None
    if any(c["hints"] for c in configs) and not hints:
        print("+hints 설정은 --slides나 --hints가 없어서 건너뛰어요.")
        configs = [c for c in configs if not c["hints"]]

    wav, total = tr._decode_from(a.audio, 0.0)
    begin = min(a.start, max(0.0, total - 1))
    clip = wav[int(begin * tr.SR):int((begin + a.duration) * tr.SR)]
    seconds = len(clip) / tr.SR
    out_dir = tr.work_dir(a.audio, create=True) / "벤치마크" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / "sample.wav"
    write_wav(wav_path, clip)
    print(f"구간: {tr.fmt(begin)}부터 {seconds:.0f}초 · 장치 자동 선택: {tr.gpu_backend(None)}")
    if hints:
        (out_dir / "hints.txt").write_text(hints, encoding="utf-8")
        print(f"용어 힌트: {hints[:150]}{'…' if len(hints) > 150 else ''}")

    table = ["| 설정 | 첫 실행 | 재사용 | 2시간 환산 | 재시도 | 실패 표시 | CPU 전환 | 장치 |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for cfg in configs:
        print(f"\n=== {cfg['name']} ===")
        try:
            r = run_config(cfg, wav_path, hints, a.repeat)
        except Exception as exc:  # noqa: BLE001
            print(f"실패: {type(exc).__name__}: {exc}")
            table.append(f"| {cfg['name']} | 실패 | | | | | | {type(exc).__name__} |")
            continue
        text = "\n".join(tr.format_line(s, t) for s, t in r["rows"])
        safe = re.sub(r"[^\w.+-]", "_", cfg["name"])
        (out_dir / f"{safe}.txt").write_text(text + "\n", encoding="utf-8")
        warm = r["times"][-1]
        table.append(
            f"| {cfg['name']} | {r['times'][0]:.1f}초 | {warm:.1f}초 | 약 {warm / seconds * 7200 / 60:.0f}분 | "
            f"{r['retries']} | {r['markers']} | {r['cpu_fallback']} | {', '.join(r['devices']) or '-'} |")

    if a.batch_test:
        device = tr.ov_device()
        table.append("\n## 연속 배칭 실험 (인텔 GPU)")
        if not device:
            table.append("인텔 GPU(OpenVINO)가 없어 건너뜀")
        for variant in ("qwen", "qwen-fast") if device else ():
            print(f"\n=== 연속 배칭 실험: {variant} ===")
            try:
                res = batch_test(variant, clip, device)
            except Exception as exc:  # noqa: BLE001
                res = f"{variant}: 실패 — {type(exc).__name__}: {exc}"
            if isinstance(res, tuple):
                res, sequential, batched = res
                (out_dir / f"batch-{variant}.txt").write_text(
                    "\n".join(f"[하나씩] {s}\n[한꺼번에] {b}\n" for s, b in zip(sequential, batched)),
                    encoding="utf-8")
            table.append(res)

    summary = "\n".join(table)
    (out_dir / "summary.md").write_text(
        f"# 벤치마크\n\n- 녹음: {a.audio}\n- 구간: {tr.fmt(begin)}부터 {seconds:.0f}초\n\n{summary}\n", encoding="utf-8")
    print("\n" + summary)
    print(f"\n결과 폴더: {out_dir}\n설정별 .txt를 나란히 열어 영어 용어가 제대로 적혔는지 비교해 보세요.")


if __name__ == "__main__":
    main()
