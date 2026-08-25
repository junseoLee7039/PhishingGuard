import os
import csv
import re
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

try:
    from kiwipiepy import Kiwi
    kiwi = Kiwi()
    USE_KIWI = True
except ImportError:
    try:
        from konlpy.tag import Okt
        okt = Okt()
        USE_KIWI = False
    except ImportError:
        kiwi = None
        okt = None
        USE_KIWI = False

app = FastAPI(
    title="피싱가드(Phishing Guard) API", 
    description="KcBERT 기반 보이스피싱 및 스미싱 탐지 엔진"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_NAME = "./saved_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, 
    num_labels=2, 
    attn_implementation="eager"
).to(device)

model.eval()

class DetectionRequest(BaseModel):
    text: str
    source_type: str

class FeedbackRequest(BaseModel):
    text: str
    correct_label: int

STOPWORDS = {
    "되었습니다", "되었", "습니다", "되어", "입니다", "하고", "해서", "하여",
    "겠습니까", "있는", "있습니다", "확인", "고객", "안내", "드립니다"
}

def extract_valid_nouns(text: str) -> set:
    valid_words = set()
    if kiwi is not None:
        tokens = kiwi.tokenize(text)
        for token in tokens:
            if token.tag in ["NNG", "NNP", "SL"] and len(token.form) > 1:
                valid_words.add(token.form)
    elif okt is not None:
        nouns = okt.nouns(text)
        for noun in nouns:
            if len(noun) > 1:
                valid_words.add(noun)
    return valid_words

@app.post("/api/v1/detect")
async def detect_phishing(request: DetectionRequest):
    clean_text = request.text.strip()

    # 가드레일 1: 단순 자음/모음 반복 (ㅇㅇ, ㅋㅋ, ㅎㅎ 등) 또는 3자 이하 무의미 단문
    is_consonant_only = bool(re.match(r'^[ㄱ-ㅎㅏ-ㅣ\s\d\.\!\?\~]+$', clean_text))
    
    inputs = tokenizer(
        clean_text, 
        return_tensors="pt", 
        truncation=True, 
        max_length=300,  
        padding="max_length"
    ).to(device)  
    
    valid_nouns = extract_valid_nouns(clean_text)
    
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=1)
        phishing_prob = probabilities[0][1].item() 
        
        phishing_keywords = ["대출", "저금리", "정부지원", "특례", "즉시 입금", "신청", "승인", "지원금", "수사관", "검찰", "명의", "통장", "상품권"]
        has_url = "http://" in clean_text or "https://" in clean_text or "http" in clean_text
        matched_keywords = [kw for kw in phishing_keywords if kw in clean_text]

        # Rule 기반 가중치 조정
        if has_url and len(matched_keywords) >= 1:
            phishing_prob = max(phishing_prob, 0.98)
        elif len(matched_keywords) >= 3:
            phishing_prob = max(phishing_prob, 0.85)

        # 예외 처리: 자음/모음 전용 입력이거나 키워드 없는 2자 이하 단문의 경우 오탐 방지
        if is_consonant_only or (len(clean_text) <= 2 and len(matched_keywords) == 0):
            phishing_prob = 0.0

        highlighted_words = []
        if phishing_prob > 0.4 and outputs.attentions:
            attentions = outputs.attentions
            last_layer_attention = attentions[-1] 
            cls_attention = last_layer_attention[0, :, 0, :].mean(dim=0) 
            
            input_ids = inputs['input_ids'][0]
            tokens = tokenizer.convert_ids_to_tokens(input_ids)
            
            word_scores = []
            for token, score in zip(tokens, cls_attention):
                clean_token = token.replace("##", "").strip()
                
                is_noun = False
                if valid_nouns:
                    is_noun = any(noun in clean_token or clean_token in noun for noun in valid_nouns)
                else:
                    is_noun = len(clean_token) > 1

                if (
                    clean_token not in ["[CLS]", "[SEP]", "[PAD]"] 
                    and is_noun
                    and clean_token not in STOPWORDS
                ):
                    word_scores.append((clean_token, score.item()))
            
            word_scores.sort(key=lambda x: x[1], reverse=True)
            
            seen = set()
            for word, score in word_scores:
                if word not in seen:
                    seen.add(word)
                    highlighted_words.append(word)
                if len(highlighted_words) >= 5:
                    break

    is_phishing = phishing_prob > 0.8

    return {
        "status": "success",
        "data": {
            "source_type": request.source_type,
            "original_text": request.text,
            "is_phishing": is_phishing,
            "risk_score": round(phishing_prob * 100, 2),
            "highlight_flag": is_phishing,
            "highlighted_words": highlighted_words if is_phishing else [],
            "message": "고위험 피싱 패턴이 감지되었습니다." if is_phishing else "정상적인 대화/메시지로 분류됩니다."
        }
    }

@app.post("/api/v1/feedback")
async def collect_feedback(feedback: FeedbackRequest):
    csv_file = "custom_dataset.csv"
    file_exists = os.path.isfile(csv_file)
    
    with open(csv_file, mode="a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["text", "label"])
        writer.writerow([feedback.text, feedback.correct_label])
        
    return {"status": "success", "message": "새로운 데이터가 제보되어 저장되었습니다."}