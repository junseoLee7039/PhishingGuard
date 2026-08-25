# PhishingGuard

**PhishingGuard**는 KcBERT 기반의 보이스피싱 및 스미싱 정밀 감정 AI 시스템입니다. 
사용자가 입력한 문자 메시지(SMS)나 음성 인식(STT) 텍스트를 실시간으로 분석하여 피싱 여부와 위험도 점수를 시각적으로 제공합니다.

## 주요 기능

* **고성능 피싱 탐지**: `beomi/kcbert-base` 한국어 언어 모델을 파인튜닝하여 정상 메시지와 피싱 메시지를 정밀하게 분류합니다.
* **XAI 기반 위험 단어 하이라이팅**: 모델의 Attention 가중치와 형태소 분석기(Kiwi/Okt)를 연동하여 위험 단어(명사)를 추출하고 하이라이팅합니다.
* **안전 가드레일(Rule-based)**: 단순 자음/모음 반복 입력이나 특정 키워드가 없는 짧은 단문 입력 시 오탐을 방지하는 로직이 적용되어 있습니다[cite: 7].
* **사용자 피드백 루프**: AI 감정 결과에 대한 사용자 제보(피드백)를 수집하여 재학습 데이터(`custom_dataset.csv`)로 자동 저장합니다[cite: 7].
* **커스텀 데이터 확장성**: 데이터 불균형 해소(Data Balancing) 로직이 포함되어 있으며, 필요에 따라 `custom_dataset_2.csv`와 같은 별도의 사용자 정의 데이터셋을 추가하여 모델을 유연하게 업데이트할 수 있습니다.

## 기술 스택

* **Frontend**: HTML5, CSS3, Vanilla JavaScript[cite: 6]
* **Backend**: Python, FastAPI, Uvicorn[cite: 7]
* **AI / ML**: PyTorch, Hugging Face Transformers[cite: 7, 8]
* **NLP**: Kiwipiepy, KoNLPy (Okt)[cite: 7]
* **Data Processing**: Pandas, Hugging Face Datasets[cite: 8]

## 시작하기

### 1. 저장소 복제 및 의존성 설치
```bash
git clone [https://github.com/본인계정/PhishingGuard.git](https://github.com/본인계정/PhishingGuard.git)
cd PhishingGuard
pip install torch transformers fastapi uvicorn pandas datasets kiwipiepy



### 2. AI 모델 학습 (파인튜닝)

Hugging Face의 공개 데이터셋과 자체 구축한 일상/택배 정상 데이터, 사용자 제보 데이터를 병합하여 모델을 학습합니다.

```bash
python train.py

훈련이 완료되면 모델 가중치와 토크나이저 파일이 ./saved_model 디렉토리에 저장됩니다.

### 3. API 백엔드 서버 구동
FastAPI 기반의 실시간 추론 서버를 실행합니다.

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload

서버는 기본적으로 http://127.0.0.1:8000에서 동작하며, /api/v1/detect 엔드포인트를 통해 텍스트 감정을 수행합니다[cite: 6, 7].

### 4. 웹 서비스 실행
별도의 웹 서버 설치 없이 브라우저에서 index.html 파일을 열어 즉시 AI 감정 시스템을 사용할 수 있습니다[cite: 6].

### Lisense
이 프로젝트의 소스 코드는 MIT License에 따라 공개되며, 누구나 자유롭게 활용 및 수정할 수 있습니다.
