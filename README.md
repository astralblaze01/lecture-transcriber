# lecture-transcriber

로컬에서 강의 녹음을 텍스트로 바꾸고, Claude 데스크톱 앱이 그 결과로 요약하거나 **강의 노트(삼성노트·PDF)를 책처럼 정리**할 수 있게 해주는 MCP 서버예요.

> Local speech-to-text MCP server for the Claude desktop app (Windows, macOS — MLX on Apple Silicon). Transcribes lecture recordings on your own machine and lets Claude turn Samsung Notes / PDF slides + recordings into a book-style study guide.

이 도구는 음성 인식을 PC에서 실행합니다. MCP를 사용하면 Claude에는 받아쓰기 텍스트와 요청한 자료가 전달되며, 녹음 파일은 로컬에서 처리됩니다.

## 모델 직접 선택

공통 실행 옵션 `--choose-model`을 사용하면 한국어 특화 BatiSay Turbo, Qwen3-ASR 1.7B, Qwen3-ASR 0.6B, Cohere Transcribe 중 하나를 번호로 고를 수 있습니다. 메뉴의 기본 언어는 한국어입니다. 결과는 엔진마다 `녹음.ko.txt`, `녹음.qwen.txt`, `녹음.qwen-fast.txt`처럼 따로 저장됩니다.

Claude에서는 “Qwen으로 변환해줘”, “빠르게 변환해줘”처럼 지정하세요. 일반 녹음과 삼성 노트 모두에서 선택할 수 있습니다. Qwen은 `engine="qwen"`, 0.6B는 `engine="qwen-fast"`로 전달됩니다.

## 기능

- **녹음 → 텍스트**: 한국어 파인튜닝 Whisper(기본), Qwen3-ASR, Cohere Transcribe 중 선택 ([변환 엔진](#변환-엔진) 참고)
- **긴 녹음 대응**: 백그라운드 작업 + 진행률 조회로 도구 호출 타임아웃 회피, 결과 캐시
- **이어하기**: 변환 중 한 줄씩 `.part`에 바로 저장해서, 중간에 꺼도 다음 실행 때 끊긴 지점부터 이어서 변환
- **삼성노트(.sdocx) 처리**: 압축을 풀고 파일 시그니처로 녹음·PDF를 골라냄
- **책 만들기**: 슬라이드 순서를 뼈대로 강의 설명을 풀어 쓴 문서를 `.html`(인쇄용 스타일)과 `.md`로 저장. 강조한 내용은 형광펜, 시험 포인트는 박스로 표시
- **GPU 가속** · Apple Silicon Mac은 MLX, NVIDIA는 CUDA, 인텔 GPU는 OpenVINO로 자동 실행합니다. 없으면 CPU.
- **슬라이드 용어 힌트** · 강의 PDF에서 영어 전문 용어(Sliding Window, Go-Back-N ARQ, HDLC 등)를 뽑아 음성 인식 모델에 미리 알려 줘요. 한국어 문장 사이에 영어 용어를 섞어 말하는 강의에서 용어가 한글 발음으로 적히는 것을 줄여요. ([속도·정확도 개선](#속도정확도-개선) 참고)
- **반복 인식 완화** · 같은 단어나 구절이 길게 반복되면(MLX, OpenVINO, faster-whisper 모두) 해당 구간만 다시 변환하고, 복구하지 못한 구간은 `[반복 인식 오류 · 재변환으로 복구하지 못함]`으로 표시합니다.

## 변환 엔진

`--engine`(명령줄) 또는 `engine`(MCP 도구 인자)으로 고를 수 있어요.

| 엔진 | 모델 | 실행기 | 노트북 CPU | 이럴 때 |
|---|---|---|---|---|
| `ko` (기본) | [batiai/batisay-ko-turbo](https://huggingface.co/batiai/batisay-ko-turbo) — Whisper large-v3-turbo를 한국어로 파인튜닝 | faster-whisper (int8) | 빠름 | 한국어 강의·회의 |
| `cohere` | [CohereLabs/cohere-transcribe-03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) — 공개 당시 Open ASR 리더보드 1위 | transformers | 매우 느림, GPU 권장 | GPU가 있고 정확도를 최대로 원할 때 |
| `qwen` | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) — 52개 언어·방언, 노래·배경음악 섞인 음성도 인식 | transformers (Apple Silicon은 mlx-audio) | 보통 (1.7B, float32) | 영어 등 다른 언어, 여러 언어가 섞인 녹음, `ko` 결과가 아쉬울 때 |
| `qwen-fast` | [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) — `qwen`과 같은 방식의 작은 모델 | `qwen`과 같음 | `qwen`보다 빠름 | 속도가 더 중요할 때. 정확도 차이는 [벤치마크](#벤치마크)로 직접 확인 |

**faster-whisper는 모델이 아니라 실행기**예요. Whisper 계열 모델을 CTranslate2 형식으로 바꿔서 CPU에서도 빠르게 돌려줘요. `ko` 엔진은 한국어 파인튜닝 모델을 `setup.bat`이 최초 1회 이 형식(int8)으로 변환해서 쓰기 때문에, 한국어 녹음에 맞춘 모델을 사용할 수 있어요.

### GPU 가속

| GPU | 방식 | 지원 엔진 | 설치 |
|---|---|---|---|
| Apple Silicon (M1 이상 Mac) | mlx-whisper (fp16, Metal), Qwen3-ASR은 mlx-audio (8bit) | `ko`, `qwen` | `install.py`(또는 `setup.sh`)가 자동으로 mlx-whisper·mlx-audio를 설치하고 한국어 모델을 MLX 형식으로 1회 변환. `qwen`은 [mlx-community](https://huggingface.co/mlx-community) 변환본을 받아 씀 |
| NVIDIA (GeForce RTX/GTX) | faster-whisper + CUDA (float16), `qwen`·`cohere`는 PyTorch | `ko`, `qwen`, `cohere` | `setup.bat`이 `nvidia-smi`를 찾으면 cuBLAS·cuDNN을 pip로 설치 (CUDA Toolkit 불필요) |
| 인텔 내장(Iris Xe, Arc 내장) · Arc 외장 | OpenVINO GenAI | `ko` FP16, `qwen`·`qwen-fast` INT8 | `setup.bat`이 인텔 그래픽을 찾으면 OpenVINO를 설치하고 한국어 모델을 OpenVINO 형식으로 1회 변환 (변환기는 별도 가상환경 `.venv-export`에 설치) |
| AMD Radeon 등 | 지원하지 않음 (CPU로 동작) | — | — |

자동 순서는 Apple Silicon(MLX) → NVIDIA → 인텔 GPU → CPU이고, GPU에서 시작이 안 되면 CPU로 넘어가요. `--cpu`로 CPU를 강제할 수 있어요. MLX·인텔 GPU 경로는 긴 녹음을 조용한 틈에서 약 5분씩 잘라 처리하고 타임스탬프를 이어 붙여요. MLX 경로는 무음 구간을 건너뛰어 무음에서 헛말이 나오지 않게 해요.

어떤 경로가 실제로 쓰이는지는 `python transcribe.py --doctor`(Claude에서는 `check_setup` 도구)로 확인하세요. 장치 감지, 준비된 모델, 결과 저장 폴더를 보여 주고 10초 시험 음성을 그 경로로 실제 변환해 봐요.

> **인텔 GPU 변환 환경** · 실행에 쓰는 `openvino-genai`는 transformers가 필요 없지만, 모델을 OpenVINO 형식으로 바꾸는 `optimum-intel`은 transformers 5.6 미만을 요구해요. 그래서 최초 1회 변환은 설치 폴더의 별도 가상환경 `.venv-export`(transformers 5.5 등)에서 하고, 메인 가상환경은 최신 transformers를 그대로 써요. 이 변환기는 아직 Python 3.14를 지원하지 않아서 `.venv-export`는 **Python 3.10~3.13**으로 만들어요. 메인 가상환경이 3.14여도 PATH(Windows는 `py` 런처)에서 3.13 이하를 찾아 쓰고, 없으면 CPU로 진행하면서 설치 안내를 보여 줘요. `.venv-export`는 첫 변환 때 자동으로 만들어지고, 변환이 끝난 뒤에는 지워도 돼요(다시 변환할 때 새로 만듦).

- 기존 결과를 다시 변환하려면 MCP에서 `force=true`, 명령줄에서는 `--force`를 지정하세요.
- `ko`는 문장마다 타임스탬프가 붙어요. `cohere`·`qwen`은 모델이 타임스탬프를 주지 않아서 녹음을 조용한 틈에서 잘라(`cohere` 약 20초, `qwen` 약 30초) 조각마다 변환하고, 조각 시작 시각을 붙여요. 덕분에 이어하기와 반복 복구가 돼요. `qwen`은 말소리가 없는 조각을 건너뛰어요.
- `qwen`은 Apple Silicon에서 mlx-community의 8bit 변환본(약 2.5GB), CPU/CUDA에서는 공식 transformers 변환본 `Qwen/Qwen3-ASR-1.7B-hf`(약 4.1GB)를 처음 쓸 때 내려받아요. 7분짜리 한국어 합성 음성 기준으로 MLX는 약 19초, 같은 Mac의 CPU는 약 77초 걸렸어요(Apple M5 · 24GB, 모델 로드 포함).
- `qwen`의 CPU/CUDA 경로는 기본 설치의 transformers 5.14 이상을 사용해요. Intel GPU에서는 아래의 모델 준비를 마친 뒤 OpenVINO GenAI로 실행해요.

### Qwen3-ASR 1.7B를 Intel GPU로 실행

Windows PowerShell에서 프로젝트 폴더를 열고 실행하세요.

```powershell
.\.venv\Scripts\python.exe install.py --intel-gpu --export-qwen --skip-models
.\.venv\Scripts\python.exe transcribe.py --doctor
.\.venv\Scripts\python.exe transcribe.py ".\sample.wav" --engine qwen --gpu
```

최초 준비 시 공식 Qwen 체크포인트를 다운로드해 INT8로 변환해요. 변환용 `qwen-asr`와 Optimum Intel은 `.venv-export-qwen`에 설치하고, 결과는 `models/qwen3-asr-1.7b-ov-int8`에 저장해요. 메인 환경에 예전 설치의 `optimum-intel`이 남아 의존성 충돌이 발생하면 `.\.venv\Scripts\python.exe -m pip uninstall optimum-intel`로 해당 패키지를 제거한 뒤 `pip check`를 실행하세요.

`--doctor`는 장치와 모델 폴더를 확인해요. 실제 전사는 짧은 음성 파일로 확인하세요. GPU 초기화나 추론이 실패하면 이유를 표시하고 해당 조각부터 CPU로 이어갑니다. `--cpu`를 사용하면 처음부터 CPU로 실행해요.

Intel GPU의 Qwen은 CLI와 MCP에서 언어를 생략하면 구간마다 자동 감지해요. 언어를 지정하려면 CLI에서 `--lang ko` 또는 MCP에서 `language: "ko"`를 사용하세요. 전사 중 반복이 감지되면 생성을 조기에 끊어요. 말소리가 있는데 결과가 비거나 반복 오류가 나면 같은 Qwen 모델로 해당 구간만 재시도해요. 이미 자동 감지한 구간은 같은 입력을 다시 실행하는 대신 짧게 나눠 재시도해요. 둘 중 긴 조각이 여전히 실패하면 해당 조각만 한 번 더 나누고, 복구하지 못한 한국어 구간은 준비된 BatiSay 모델로 한 번 더 시도해요.

[OpenVINO GenAI ASR 문서](https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/speech-recognition/)
- `cohere`는 언어 자동 감지가 없어 `--lang`/`language`를 맞게 줘야 하고, 추가 설치와 Hugging Face 약관 동의가 필요해요 (`transcribe.py` 맨 위 주석 참고).
- 정확도 차이는 녹음 상태에 따라 달라요. 결과는 엔진마다 따로 저장되니 같은 녹음을 여러 엔진으로 돌려 직접 비교해보세요: `녹음.ko.txt`, `녹음.qwen.txt`, `녹음.cohere.txt`.

### Qwen Intel GPU 구현 및 검증

- `qwen`은 Intel GPU가 선택되면 OpenVINO GenAI의 `ASRPipeline`을 사용해요. 기존 PyTorch 경로는 CUDA와 CPU를, MLX 경로는 Apple Silicon을 지원해요.
- 공식 `Qwen/Qwen3-ASR-1.7B`를 INT8 OpenVINO 형식으로 내보내 GPU에서 실행해요. Qwen 변환기는 Transformers 4.57.6을 요구하고 기존 Qwen CPU/CUDA 경로는 5.14 이상을 사용하므로, 변환 환경 `.venv-export-qwen`을 메인 환경과 BatiSay 변환 환경 `.venv-export`에서 분리했어요.
- 전사 엔진만 교체하고 기존 오디오 조각 처리와 타임스탬프, 진행률, 중단 이어하기를 공유해요. GPU가 실패하면 해당 조각부터 CPU로 이어가요. CLI와 MCP 모두 같은 엔진 선택을 사용해요.

Windows 11, Python 3.12.10, Intel Arc 140V, OpenVINO 2026.4.1 및 GenAI 2026.4.1.0에서 확인했어요. 아래 원본 노트의 녹음 두 개(총 61분 11초)를 한국어 설정으로 전사하는 데 약 **5분 14초** 걸렸어요. 작업 파일 시각으로 계산했으며 모델을 불러오는 시간은 포함하고, 모델의 최초 다운로드와 변환은 제외했어요. 두 녹음 모두 CPU 전환 없이 완료됐어요. 첫 번째 녹음 12분 55초에는 반복 인식으로 복구하지 못한 구간이 있어요. GPU 실패 전환과 이어하기를 포함해 테스트 46개가 통과했어요.

- [원본 삼성 노트](examples/data-link-control-protocols/lecture.sdocx)
- [녹음 1 전사본](examples/data-link-control-protocols/recording-1.qwen.txt)
- [녹음 2 전사본](examples/data-link-control-protocols/recording-2.qwen.txt)

이 예제를 직접 실행하려면 위의 모델 준비를 한 번 마치고, 프로젝트 폴더에서 PowerShell로 실행하세요.

```powershell
$python = '.\.venv\Scripts\python.exe'
$note = (Resolve-Path '.\examples\data-link-control-protocols\lecture.sdocx').Path
$recordings = & $python -c 'import sys; from pathlib import Path; from lecture_tools import extract_note; print(*extract_note(Path(sys.argv[1]))["audio"], sep=chr(10))' $note
if ($LASTEXITCODE -ne 0) { throw '녹음 추출에 실패했습니다.' }
foreach ($recording in $recordings) {
    & $python .\transcribe.py $recording --engine qwen --lang ko --gpu
    if ($LASTEXITCODE -ne 0) { throw "전사 실패: $recording" }
}
```

로그의 `(Intel OpenVINO GPU)`와 `저장 완료` 경로를 확인하세요. 일반 녹음 파일은 추출 없이 `transcribe.py`에 바로 전달할 수 있어요.

### 노트북 실측

삼성 노트북(시스템 모델 `960XHA`), Intel Core Ultra 7 258V(8코어), Intel Arc 140V, RAM 32GB, Windows 11에서 측정했습니다. 같은 한국어 강의의 9:00–12:00 구간으로 첫 실행과 모델 재사용을 각각 한 번 측정했고, 모델 다운로드와 최초 형식 변환은 제외했습니다.

| 모델 | 장치 | 3분 녹음 첫 실행 | 3분 녹음 모델 재사용 | 2시간 환산 |
|---|---|---:|---:|---:|
| BatiSay KO Turbo | Intel Arc · OpenVINO FP16 | 17.00초 | 5.87초 | 약 4분 |

2시간 환산은 모델을 불러둔 상태의 3분 측정값을 40배 한 값입니다. 녹음의 발화 밀도, 잡음, 재시도에 따라 실제 속도가 달라집니다. Cohere 엔진은 별도 모델 접근과 의존성이 필요해 측정하지 않았습니다.

## 속도·정확도 개선

### 슬라이드 용어 힌트

교수님이 한국어 문장 사이에 영어 용어를 섞어 말하면, 음성 인식이 용어를 한글 발음으로 적거나 엉뚱한 단어로 바꾸기 쉬워요. 예제 전사본의 `[00:26:23]` 줄이 그런 경우예요(“스톱 아웃 웨이트”, “베이스업 슬라이딩 윈도우”). 그래서 강의 PDF에서 영어 전문 용어를 뽑아 모델에 미리 알려 줘요.

- **MCP** · `prepare_lecture_note`가 노트의 PDF에서 용어를 자동으로 뽑아 넣고, 뽑은 목록을 `output/<노트>/용어힌트.txt`에 남겨요. 끄려면 `use_slide_terms=false`, 용어를 더하려면 `hints="Hamming distance, CRC-32"`를 쓰세요. `start_transcription`에도 `hints`를 줄 수 있어요.
- **명령줄** · `--slides 강의.pdf`(PDF에서 뽑기) 또는 `--hints "TCP, Sliding Window"`(직접 입력).
- **모델별 전달 방식** · Qwen3-ASR은 system 프롬프트(OpenVINO `context`, transformers `prompt`)로, Whisper 계열 `ko` 엔진은 이전 문맥(faster-whisper·OpenVINO `hotwords`, MLX `initial_prompt`)으로 넣어요. Whisper는 이전 문맥이 짧아서 앞쪽 용어 300자까지만 써요. 설치된 버전이 힌트를 받지 않으면 로그를 남기고 힌트 없이 변환해요.
- 이미 변환한 녹음은 결과를 재사용하니, 힌트를 넣어 다시 하려면 `force=true`(`--force`)를 쓰세요.
- 책을 쓸 때 Claude에게도 “한글 발음으로 적힌 영어 용어는 슬라이드 표기로 복원”하라고 지시해서, 인식 단계에서 남은 오류를 한 번 더 걸러요.

### `qwen-fast` (Qwen3-ASR 0.6B)

`qwen`과 처리 방식(조각 나누기, 반복 복구, 이어하기, CPU 전환)은 같고 모델만 작아요. Qwen 팀은 0.6B가 정확도 대비 효율이 가장 좋은 모델이라고 소개해요. 노트북 GPU처럼 메모리 대역폭이 병목인 환경에서 이득이 클 것으로 보지만, 실제 배속과 정확도 차이는 아래 벤치마크로 확인하세요.

```powershell
.\.venv\Scripts\python.exe install.py --intel-gpu --export-qwen-fast --skip-models
.\.venv\Scripts\python.exe transcribe.py ".\sample.wav" --engine qwen-fast --gpu
```

Apple Silicon은 `mlx-community/Qwen3-ASR-0.6B-8bit`, CPU·CUDA는 `Qwen/Qwen3-ASR-0.6B-hf`를 처음 쓸 때 내려받아요.

### OpenVINO 컴파일 캐시

인텔 GPU는 모델을 불러올 때 GPU 커널을 컴파일해요. 이제 그 결과를 `models/ov-cache`에 저장해서, Claude 데스크톱을 다시 켜 MCP 서버가 새로 떠도 두 번째부터는 컴파일 없이 바로 불러와요. 캐시를 끄려면 환경 변수 `TRANSCRIBE_NO_OV_CACHE=1`을 설정하세요. 캐시 폴더는 지워도 되고, 다음 실행 때 다시 만들어져요.

### 벤치마크

같은 녹음 구간을 여러 설정으로 변환해서 시간과 결과를 나란히 저장해요. 기본은 9분부터 3분이에요.

```powershell
.\.venv\Scripts\python.exe bench.py 녹음.m4a --slides 강의.pdf
.\.venv\Scripts\python.exe bench.py 녹음.m4a --configs "qwen,qwen+hints,qwen-fast+hints" --start 0 --duration 300
```

- 설정 이름은 `<엔진>[:<언어>][+hints]`예요. 기본 설정은 `ko, qwen, qwen:ko, qwen+hints, qwen-fast, qwen-fast+hints`예요. 언어를 섞어 쓰는 강의라면 자동 감지(`qwen`)와 한국어 고정(`qwen:ko`) 중 어느 쪽이 나은지도 여기서 비교할 수 있어요.
- 결과는 `output/<녹음>/벤치마크/<시각>/`에 설정별 `.txt`와 `summary.md`로 저장돼요. 표에는 첫 실행(모델 로딩 포함)·재사용 시간, 2시간 환산, 재시도 횟수, 실패 표시 수, CPU 전환 여부가 나와요. 재시도가 많으면 그만큼 느려지고, CPU 전환이 보이면 GPU로 돌지 않은 거예요.
- `--batch-test`를 주면 인텔 GPU에서 Qwen 조각들을 하나씩 처리할 때와 OpenVINO `ContinuousBatchingPipeline`으로 한꺼번에 처리할 때의 시간을 비교해요. **실험 기능**이에요. OpenVINO 문서의 예제는 CPU만 다루고, 이 방식에서는 언어 지정과 용어 힌트를 넘기는 방법이 문서에 없어서 실제 변환 경로에는 아직 넣지 않았어요. 속도 이득이 확인되면 본 경로에 넣을 수 있어요.

### NPU

노트북 NPU(인텔 AI Boost)는 아직 쓰지 않아요. OpenVINO에서 Qwen3-ASR을 NPU로 돌리는 기능은 아직 정식 릴리스에 들어오지 않았어요. 들어오면 배터리 절약용 선택지로 추가할 수 있어요.

## 설치와 실행

Python 3.10 이상이 필요합니다. Linux에서 가상환경을 만들 수 없다면 배포판의 Python venv 패키지를 설치하세요. Windows, macOS, Linux에서 저장소 폴더를 연 뒤 아래 명령으로 가상환경과 패키지를 설치합니다.

**Windows (PowerShell)**

```powershell
python install.py
.venv\Scripts\python.exe transcribe.py --choose-model
```

**macOS / Linux**

```bash
python3 install.py
.venv/bin/python transcribe.py --choose-model
```

녹음 파일 경로를 붙여넣고 모델 번호를 선택합니다. 파일 경로를 인자로 직접 넘길 수도 있습니다. Windows에서 기존 `setup.bat`과 `transcribe_menu.bat`도 사용할 수 있습니다.

- **Intel GPU** · x86-64 Windows/Linux에서 설치 명령에 `--intel-gpu`를 추가합니다. 호환 드라이버가 설치돼 있어야 하며, `ko` 엔진에서 사용합니다. 변환기는 별도 가상환경 `.venv-export`에 설치돼요.
- **AMD GPU** · 지원하지 않아요. AMD 그래픽만 있는 PC는 CPU로 동작해요.
- **NVIDIA GPU** · x86-64 Windows/Linux에서 설치 명령에 `--nvidia-gpu`를 추가하면 CTranslate2용 cuBLAS·cuDNN을 pip로 설치합니다(CUDA Toolkit 불필요, 최신 드라이버 필요). Windows의 기존 `setup.bat`은 `nvidia-smi`가 있으면 자동으로 설치합니다.
- **모델 미리 준비** · `install.py`는 한국어 모델을 설치 중에 미리 내려받아 변환합니다(`--intel-gpu`면 OpenVINO 형식까지). 첫 변환이 멈춘 것처럼 보이지 않게 하려는 것이고, 나중으로 미루려면 `--skip-models`를 붙이세요.
- **macOS** · Apple Silicon(M1 이상)이면 `install.py`가 mlx-whisper·mlx-audio를 자동으로 설치하고 한국어 모델을 MLX 형식으로 미리 변환해 GPU로 실행합니다. 인텔 Mac은 CPU 경로로 실행합니다. `./setup.sh`는 `install.py --register-claude`를 한 번에 실행하는 단축 스크립트예요.
- **Claude Desktop** · Windows/macOS에서 설치 명령에 `--register-claude`를 추가한 뒤 앱을 완전히 종료하고 다시 실행합니다.
- **Linux MCP 클라이언트** · stdio 서버로 등록합니다. 실행 명령에는 가상환경 Python의 절대 경로, 인자에는 `transcribe_mcp.py`의 절대 경로를 지정합니다.

## 결과 저장 위치

변환 결과, 삼성노트에서 꺼낸 파일, 정리본은 원본 옆이 아니라 **설치 폴더의 `output` 폴더** 한 곳에 녹음·노트별로 모여요. 원본이 있는 폴더(다운로드 등)에는 아무것도 만들지 않아요.

```
output/
├─ 운영체제 3주차/              ← 녹음 하나
│  ├─ source.txt               (원본 파일 경로)
│  ├─ 운영체제 3주차.ko.txt
│  └─ 운영체제 3주차.qwen.txt
└─ Lecture12_…/                ← 삼성노트 하나
   ├─ 추출/                     (노트에서 꺼낸 녹음·PDF와 각 녹음의 변환 결과)
   └─ 정리본/                   (책 .html / .md)
```

- 다른 곳에 두려면 설치 폴더에 `config.json`을 만들어 `{"output_dir": "D:/강의결과"}`처럼 적거나, 환경 변수 `TRANSCRIBE_OUTPUT_DIR`을 설정하세요. `config.json`은 `.gitignore`에 들어 있어 개인 경로가 저장소에 올라가지 않아요.
- 이름이 같은 녹음이 다른 폴더에 있으면 `강의_1a2b3c`처럼 구분해서 겹치지 않아요.
- 예전 버전이 원본 옆에 만든 결과(`녹음.ko.txt`)가 있으면 새 위치로 복사해서 다시 변환하지 않고 그대로 써요.

## 사용 예 (Claude 데스크톱 앱)

- "다운로드 폴더에 있는 최근 녹음 요약해줘"
- "운영체제 3주차.m4a 텍스트로 바꿔서 시험 범위 위주로 정리해줘"
- "다운로드에 있는 Lecture12 노트, 녹음 바탕으로 책처럼 정리해줘"

## 도구

| 도구 | 하는 일 |
|---|---|
| `find_recordings` | 다운로드·바탕화면·문서 등에서 최근 녹음/영상/노트 찾기 |
| `start_transcription` / `get_transcription` | 변환 작업 시작 / 진행률·결과 조회 (긴 텍스트는 offset으로 나눠 받음). `hints`로 용어 힌트 전달 |
| `prepare_lecture_note` | .sdocx를 풀거나 PDF 옆의 녹음을 찾아 변환까지 시작. 슬라이드 용어를 자동으로 힌트로 넣음 |
| `read_pdf_text` | PDF 페이지별 텍스트 |
| `save_book` | 원고를 `.md` + `.html`로 `output/<노트>/정리본`에 저장 (출력 폴더 밖에는 쓰지 않음) |
| `check_setup` | 설치·GPU 상태 점검과 10초 시험 변환 |

## 명령줄로 쓰기

Windows 예시입니다. macOS와 Linux에서는 Python 경로를 `.venv/bin/python`으로 바꿉니다.

```
.venv\Scripts\python transcribe.py 녹음.m4a
.venv\Scripts\python transcribe.py lecture.mp4 --engine qwen --lang en
.venv\Scripts\python transcribe.py 녹음.m4a --engine qwen --slides 강의.pdf
.venv\Scripts\python bench.py 녹음.m4a --slides 강의.pdf
```

## 테스트

모델 없이 핵심 동작(결과 저장 위치, 반복 인식 복구, 이어하기, Cohere 조각 타임스탬프, GPU 선택과 CPU 전환, 녹음 자르기, 삼성노트 풀기, 책 HTML, 자가 진단, 슬라이드 용어 힌트, qwen-fast, OpenVINO 캐시, 벤치마크)을 확인합니다. GitHub에 push하면 Ubuntu·Windows에서 자동으로 돌아요.

```bash
pip install pytest
python -m pytest -q tests
```

## 구조

```
Claude (클라우드) ⇄ Claude 데스크톱 앱 ⇄ transcribe_mcp.py (stdio) → 변환 엔진(MLX·CUDA·OpenVINO·CPU) → output/<녹음>/녹음.ko.txt
```

- `transcribe.py`: 변환 엔진 (CLI 겸용)
- `transcribe_mcp.py`: MCP 서버
- `lecture_tools.py`: 노트 풀기, PDF 텍스트, 슬라이드 용어 뽑기, 책 HTML 생성
- `bench.py`: 엔진·모델·힌트 조합별 속도와 결과 비교
- `register_claude.py`: `claude_desktop_config.json`에 서버 등록 (기존 설정은 `.bak`으로 백업)

## 모델 라이선스

코드는 MIT지만, 내려받는 모델은 각자의 라이선스를 따라요.

- `batiai/batisay-ko-turbo` (기본 한국어 엔진): BatiAI Community 라이선스. 개인·연구용은 무료, 일정 규모 이상 상업적 이용은 별도 계약 필요
- faster-whisper, mlx-whisper (ko 엔진 실행기): MIT
- `CohereLabs/cohere-transcribe-03-2026`: Apache 2.0, Hugging Face 약관 동의 필요(게이트 모델)
- `Qwen/Qwen3-ASR-1.7B`, `Qwen/Qwen3-ASR-0.6B` (및 `-hf`·mlx-community 변환본): Apache 2.0

## 한계

- 실제 삼성노트 파일 구조는 버전마다 다를 수 있어요. 녹음/PDF를 못 찾으면 앱에서 직접 내보내서 쓰세요.
- 그림 위주 슬라이드는 PDF에서 텍스트가 거의 안 나와서, 녹취 위주로 정리돼요.
