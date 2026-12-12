# -*- coding: utf-8 -*-
"""
(참고용) 원본 데이터로 data/ 폴더의 train / test / sample_submission 파일을 만든 코드

- main.py 실행에는 필요 없습니다. data/ 폴더에 결과 파일이 이미 들어 있습니다.
- 원본: UCI Beijing Multi-Site Air Quality (https://archive.ics.uci.edu/dataset/501)
  압축을 풀어 나온 PRSA_Data_<관측소>_20130301-20170228.csv 12개를 raw/ 폴더에 넣고 실행하면
  data/ 폴더의 파일과 같은 결과가 만들어집니다. (원본은 용량 때문에 저장소에 포함하지 않음)
"""
import glob
import os

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "raw")
DATA_DIR = os.path.join(BASE_DIR, "data")
TARGET = "PM2.5"
SPLIT_DATE = "2016-03-01"  # 이 날짜 이전은 train, 이후는 test (시간순 분할)

files = sorted(glob.glob(os.path.join(RAW_DIR, "*PRSA_Data_*.csv")))
assert len(files) == 12, f"raw/ 폴더에서 원본 CSV 12개를 찾지 못했습니다. (찾은 개수: {len(files)})"

# 관측소 12곳을 하나로 합침
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])

# 같은 시각의 다른 오염물질은 PM2.5와 거의 같이 움직여 사실상 정답을 알려주므로 제외
df = df.drop(columns=["No", "PM10", "SO2", "NO2", "CO", "O3"])

# 정답(PM2.5)이 비어 있는 행은 학습·평가에 쓸 수 없으므로 제거
df = df.dropna(subset=[TARGET])

df = df.sort_values(["datetime", "station"]).reset_index(drop=True)
df.insert(0, "id", np.arange(len(df)))

split = pd.Timestamp(SPLIT_DATE)
train = df[df["datetime"] < split].drop(columns="datetime")
test = df[df["datetime"] >= split].drop(columns=["datetime", TARGET])
sample_submission = pd.DataFrame({"id": test["id"], TARGET: round(train[TARGET].mean(), 1)})

os.makedirs(DATA_DIR, exist_ok=True)
train.to_csv(os.path.join(DATA_DIR, "train.csv.gz"), index=False, compression="gzip")
test.to_csv(os.path.join(DATA_DIR, "test.csv.gz"), index=False, compression="gzip")
sample_submission.to_csv(os.path.join(DATA_DIR, "sample_submission.csv.gz"), index=False, compression="gzip")
print("train:", train.shape, " test:", test.shape, " sample_submission:", sample_submission.shape)
