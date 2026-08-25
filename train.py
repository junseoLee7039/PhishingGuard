import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True' 

import torch
import pandas as pd
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)

print("1. 데이터셋 로딩 중...")
dataset = load_dataset("meal-bbang/Korean_message")
df = dataset["train"].to_pandas()

label_col = "class" if "class" in df.columns else "label"
text_col = "content" if "content" in df.columns else "text"

df[label_col] = pd.to_numeric(df[label_col], errors='coerce')
df = df.dropna(subset=[label_col])
df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
df["label"] = df["label"].astype(int)

custom_csv_path = "custom_dataset.csv"
if os.path.exists(custom_csv_path):
    print("사용자 제보 데이터(custom_dataset.csv)를 감지하여 추가 학습 데이터로 통합합니다...")
    custom_df = pd.read_csv(custom_csv_path)
    df = pd.concat([df, custom_df], ignore_index=True)

normal_delivery_and_daily_texts = [
    "[CJ대한통운] 고객님의 택배가 오늘 14시~16시 사이에 배송될 예정입니다. 문의: 1588-1255",
    "[CJ대한통운] 고객님의 상품이 문 앞에 배송 완료되었습니다. 이용해주셔서 감사합니다.",
    "[우체국택배] 등기소화물이 문 앞에 보관 완료되었습니다. 즐거운 하루 되세요.",
    "[쿠팡] 주문하신 상품이 문 앞 보관 장소로 배송되었습니다. 사진을 확인해 주세요.",
    "[롯데택배] 상품 배송 준비 중입니다. 담당 택배기사: 홍길동 (010-1234-5678)",
    "[한진택배] 고객님의 택배가 배송 출발하였습니다. 잠시 후 방문할 예정입니다.",
    "[GS25] 편의점 반값택배가 점포에 도착하였습니다. QR코드를 제시하고 수령하세요.",
    "택배 문 앞에 두고 가주세요. 감사합니다!",
    "오늘 회의 자료 메일로 송부드렸으니 확인 부탁드립니다.",
    "네 확인했습니다. 감사드립니다.",
    "엄마 나 지금 퇴근하는 길인데 필요한 거 있어?",
    "주말에 영화 보러 갈래? 재미있는 거 개봉했대.",
    "오늘 저녁 7시에 삼겹살 집에 약속 있는 거 안 잊었지?",
    "[KB국민카드] 10/25 14:30 15,000원 승인 (주)스타벅스 누적 450,000원",
    "[신한은행] 고객님의 입출금 내역: 입금 50,000원 (잔액 1,250,000원)",
    "ㅇㅇ", "ㅋㅋ", "ㅎㅎ", "네", "응", "아니", "오케이", "ㅇㅋ"
]

extra_normal_df = pd.DataFrame({"text": normal_delivery_and_daily_texts, "label": 0})
df = pd.concat([df, extra_normal_df], ignore_index=True)

extra_phishing_texts = [
    "[Web발신] 고객님은 정부지원 저금리 특례 대출 대상자입니다. 아래 링크를 클릭하여 빠르게 신청 바랍니다. http://fake-url.com",
    "[Web발신] (광고) KB국민 지원 대출 안내. 금리 연 2.3% 즉시 대출 가능. 신청: http://bit.ly/xxxx",
    "[Web발신] 버팀목 전세자금 대출 신청 안내. 당일 입금 가능. 클릭해서 확인: http://test.com"
]
extra_phishing_df = pd.DataFrame({"text": extra_phishing_texts, "label": 1})
df = pd.concat([df, extra_phishing_df], ignore_index=True)

df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

normal_df = df[df["label"] == 0]
phishing_df = df[df["label"] == 1]

if len(normal_df) < len(phishing_df):
    shortage = len(phishing_df) - len(normal_df)
    repeat_count = (shortage // len(normal_delivery_and_daily_texts)) + 1
    expanded_normal = (normal_delivery_and_daily_texts * repeat_count)[:shortage]
    
    extra_df = pd.DataFrame({"text": expanded_normal, "label": 0})
    normal_df = pd.concat([normal_df, extra_df], ignore_index=True)

min_count = min(len(normal_df), len(phishing_df))
balanced_df = pd.concat([
    normal_df.sample(n=min_count, random_state=42),
    phishing_df.sample(n=min_count, random_state=42)
]).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"최종 파인튜닝 데이터 - 정상: {len(balanced_df[balanced_df['label'] == 0])}개, 피싱: {len(balanced_df[balanced_df['label'] == 1])}개\n")

tokenizer = AutoTokenizer.from_pretrained("beomi/kcbert-base")

def preprocess_function(examples):
    return tokenizer(
        [str(t) for t in examples["text"]], 
        truncation=True, 
        max_length=300, 
        padding="max_length"
    )

tokenized_dataset = Dataset.from_pandas(balanced_df).map(preprocess_function, batched=True)
split_dataset = tokenized_dataset.train_test_split(test_size=0.2, seed=42)

model = AutoModelForSequenceClassification.from_pretrained("beomi/kcbert-base", num_labels=2)

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    save_total_limit=1,
    load_best_model_at_end=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=split_dataset["train"],
    eval_dataset=split_dataset["test"],
)

print("모델 지속 학습 시작...")
trainer.train()

model.save_pretrained("./saved_model")
tokenizer.save_pretrained("./saved_model")
print("업데이트된 모델이 성공적으로 저장되었습니다! ('./saved_model')")