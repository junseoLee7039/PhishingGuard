# PhishingGuard (피싱가드)

> **KcBERT 기반 보이스피싱 및 스미싱 통합 탐지 & XAI 시각화 엔진**

`PhishingGuard`는 한국어 구어체 및 신조어에 특화된 **KcBERT** 모델을 파인튜닝하여, SMS 문맥 및 음성 인식(STT) 텍스트 데이터에서 피싱 위험도를 실시간으로 분석하는 오픈소스 AI 탐지 엔진입니다[cite: 30, 31]. 

단순 위험도 출력을 넘어, **어텐션 가중치 기반 XAI(설명 가능한 AI)** 기법으로 피싱 판단의 이유가 된 핵심 의심 키워드를 시각적으로 하이라이팅하며[cite: 30], **규칙 기반 가드레일**을 병행하여 일상 대화 및 무의미 단문에 대한 오탐률을 최소화했습니다[cite: 30, 31]. 또한, **사용자 제보(Active Learning) 파인튜닝 파이프라인**을 구비하여 신종 사기 패턴에 유연하게 대응합니다[cite: 30, 31].

---

## 주요 기능 (Key Features)

* **KcBERT 기반 문맥 분석**: 한국어 구어체와 변형 단어에 강한 `beomi/kcbert-base` 모델을 파인튜닝하여 0~100% 위험도 정밀 측정[cite: 30, 31].
* **XAI (Explainable AI) 하이라이팅**: 어텐션 가중치를 분석해 피싱 판별에 직접적인 영향을 미친 위험 키워드를 추출 및 웹 UI 상에 시각화[cite: 29, 30].
* **오탐 방지 가드레일 (Guardrails)**:
  * 무의미 초성/단문(`ㅋㅋ`, `ㅇㅇ` 등)의 경우 오탐 방지를 위한 0% 위험도 예외 처리[cite: 30, 31].
  * URL 및 주요 사기 키워드 조합 탐지 시 룰 기반 위험도 보정[cite: 30].
* **Active Learning 파인튜닝 파이프라인**: 사용자 제보 데이터를 `custom_dataset.csv`에 축적하고 `train.py`를 통해 지속 재학습 지원[cite: 30, 31].
* **FastAPI & Web UI 제공**: RESTful API 엔드포인트와 직관적인 브라우저 테스트 환경 제공[cite: 29, 30].

---

## 시스템 아키텍처 및 폴더 구조
PhishingGuard/
├── saved_model/              # 학습 완료된 KcBERT 모델 및 토크나이저 가중치
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer_config.json
│   └── tokenizer.json
├── custom_dataset.csv        # 사용자 제보 기반 지속 학습용 데이터셋
├── index.html                # 탐지 및 데이터 제보 테스트용 웹 UI
├── main.py                   # FastAPI REST API 서버 및 XAI/가드레일 추론 로직
└── train.py                  # KcBERT 파인튜닝 및 지속 학습 스크립트


---

## 🛠️ 기술 스택 (Tech Stack)

* **Language**: Python 3.10+
* **Frameworks**: PyTorch 2.1, Hugging Face Transformers 4.35, FastAPI 0.104
* **NLP Tools**: kiwipiepy / KoNLPy (명사 추출 및 XAI 키워드 필터링)
* **Frontend**: HTML5, CSS3, JavaScript (Fetch API)

---

## 빠른 시작

### 1. 환경 설정 및 패키지 설치

```bash
git clone [https://github.com/사용자계정/PhishingGuard.git](https://github.com/사용자계정/PhishingGuard.git)
cd PhishingGuard

pip install torch transformers datasets fastapi uvicorn kiwipiepy pandas



## 2. 모델 학습 (Fine-Tuning)
기본 피싱/정상 데이터셋과 예외 패턴을 바탕으로 KcBERT 모델을 학습시킵니다. (학습 완료 시 saved_model/ 디렉토리에 모델 가중치가 저장됩니다.)

python train.py


## 3. API 서버 실행
FastAPI 백엔드 서버를 구동합니다.
uvicorn main:app --reload --host 127.0.0.1 --port 8000



4. 웹 UI 실행
index.html 파일을 브라우저로 열어 피싱 탐지 및 오탐/미탐 제보 기능을 테스트할 수 있습니다.

🔌 API 명세 (API Endpoints)
1. 피싱 탐지 API
POST /api/v1/detect

Request Body:

JSON
{
  "text": "[Web발신] 고객님은 정부지원 저금리 특례 대출 대상자입니다. [http://fake-url.com](http://fake-url.com)",
  "source_type": "sms"
}
Response Body:

JSON
{
  "status": "success",
  "data": {
    "source_type": "sms",
    "original_text": "[Web발신] ...",
    "is_phishing": true,
    "risk_score": 98.0,
    "highlight_flag": true,
    "highlighted_words": ["정부지원", "특례", "대출"],
    "message": "고위험 피싱 패턴이 감지되었습니다."
  }
}
2. 데이터 제보 (Active Learning) API
POST /api/v1/feedback

Request Body:

JSON
{
  "text": "사용자 제보 문장",
  "correct_label": 0
}
Response Body:

JSON
{
  "status": "success",
  "message": "새로운 데이터가 제보되어 저장되었습니다."
}
📄 라이선스 (License)
본 프로젝트는 MIT License를 따릅니다.

기반 모델: beomi/kcbert-base (Apache License 2.0)
