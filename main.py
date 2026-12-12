# -*- coding: utf-8 -*-
"""
베이징 시간별 초미세먼지(PM2.5) 농도 예측

[문제 정의]
- 베이징 관측소 12곳의 시간별 '기상 정보 + 시간 정보'로 그 시각의 PM2.5 농도(㎍/㎥)를 예측하는 회귀 문제
- 원본: UCI Beijing Multi-Site Air Quality (관측소별 CSV 12개)
  -> 직접 합치고 시간순으로 나눠 train / test / sample_submission 형식으로 구성 (data_preparation.py 참고)
- 평가 지표: RMSE (보조: MAE, R²)
- 검증: train의 마지막 1년(2015.03 ~ 2016.02)을 시간순으로 떼어 검증용으로 사용

[실행 결과]
- 화면: 각 단계별 검증 점수
- outputs/ 폴더: 그래프(png), 검증 점수표(validation_scores.csv), 제출 파일(submission.csv)
"""

# 라이브러리 불러오기
import os        # 폴더 경로를 다루기 위한 모듈
import warnings  # 불필요한 경고 메시지를 숨기기 위한 모듈

import matplotlib
# 화면이 없는 환경(Colab에서 !python 으로 실행하는 경우 등)에서도 그래프를 파일로 저장할 수 있게 설정
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # 그래프 그리기
import numpy as np               # 수치 계산
import pandas as pd              # 표 형태 데이터 처리
import lightgbm as lgb           # 최종 모델로 사용할 그래디언트 부스팅 모델
from sklearn.linear_model import LinearRegression  # 비교 기준(베이스라인) 모델
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # 평가 지표

warnings.filterwarnings("ignore")

# [핵심 1] 경로 설정: 실행 위치와 상관없이 이 파일(main.py)이 있는 폴더를 기준으로 data/, outputs/ 를 찾는다.
#          그래서 Colab에서 저장소를 clone한 뒤 바로 실행해도 경로를 고칠 필요가 없다.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")     # 입력 데이터 폴더
OUT_DIR = os.path.join(BASE_DIR, "outputs")   # 결과(그래프, 점수표, 제출 파일) 저장 폴더
os.makedirs(OUT_DIR, exist_ok=True)           # outputs 폴더가 없으면 새로 만든다

TARGET = "PM2.5"                                       # 예측할 값(정답)
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]     # 숫자형 기상 변수: 기온, 기압, 이슬점, 강수량, 풍속


def save_fig(name):
    """현재 그래프를 outputs/ 폴더에 png 파일로 저장하고 닫는다."""
    plt.tight_layout()                                     # 제목·축 글자가 겹치지 않게 정리
    plt.savefig(os.path.join(OUT_DIR, name), dpi=120)
    plt.close()                                            # 메모리 절약을 위해 저장 후 닫기


# 1. 데이터 불러오기

# 용량을 줄이려고 gzip(.gz)으로 압축해 두었다. pandas는 .gz 파일을 압축을 풀지 않고 바로 읽는다.
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv.gz"))                  # 학습용(정답 포함)
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv.gz"))                    # 예측용(정답 없음)
submission = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv.gz")) # 제출 양식
print("train:", train.shape, " test:", test.shape, " sample_submission:", submission.shape)

# 연/월/일/시 4개 열을 하나의 날짜·시간(datetime) 값으로 합친다. 시간 순서 계산에 사용
train["datetime"] = pd.to_datetime(train[["year", "month", "day", "hour"]])
test["datetime"] = pd.to_datetime(test[["year", "month", "day", "hour"]])


# 2. EDA (탐색적 데이터 분석)

# 열마다 비어 있는 값이 몇 개인지 확인 (기상 변수에 소량 존재)
print("\n[결측치 개수]")
print(pd.DataFrame({"train": train.isna().sum(), "test": test.isna().sum()}))

# [핵심 2] 보이지 않는 결측 확인: 원본에서 PM2.5가 비어 있던 행을 제거했기 때문에
#          관측소마다 '시간 자체가 빠진' 구간이 있다. 행만 보면 결측이 없어 보이지만 시간 순서에 구멍이 있다.
#          시계열 피처(지난 24시간 평균 등)를 만들 때 반드시 고려해야 한다.
full_hours = len(pd.date_range("2013-03-01", "2016-02-29 23:00", freq="h"))   # train 기간의 전체 시간 수
missing_hours = full_hours - train.groupby("station")["datetime"].nunique()  # 관측소별 실제로 있는 시간 수를 뺀 값
print("\n[관측소별 train 기간에 빠진 시간 수]")
print(missing_hours.sort_values())

# PM2.5 분포 확인: 오른쪽으로 크게 치우쳐 있다(대부분 낮고 가끔 매우 높음). 그래서 log 변환을 검토한다.
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
train[TARGET].hist(bins=100, ax=ax[0]); ax[0].set_title("PM2.5")
np.log1p(train[TARGET]).hist(bins=100, ax=ax[1]); ax[1].set_title("log1p(PM2.5)")  # log1p = log(1 + x)
save_fig("01_target_distribution.png")

# 이상치 확인: 700 이상은 대부분 설날·정월대보름 새벽(불꽃놀이)에 여러 관측소에서 동시에 나타난다.
#             센서 오류라면 한 관측소에서만 튀었을 것이므로, 실제로 일어난 고농도로 판단했다.
print("\n[PM2.5 700 이상인 시점]")
print(train.loc[train[TARGET] >= 700, ["datetime", "station", TARGET]].sort_values("datetime").to_string())

# 시간대·월·풍향별 평균: 밤에 높고, 겨울(난방철)에 높고, 남풍일 때 높고 북풍일 때 낮다.
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
train.groupby("hour")[TARGET].mean().plot(ax=ax[0], title="Mean PM2.5 by hour")
train.groupby("month")[TARGET].mean().plot(kind="bar", ax=ax[1], title="Mean PM2.5 by month")
train.groupby("wd")[TARGET].mean().sort_values().plot(kind="bar", ax=ax[2], title="Mean PM2.5 by wind direction")
save_fig("02_time_wind_pattern.png")

# 지금 풍속 vs 지난 24시간 평균 풍속: 미세먼지는 며칠에 걸쳐 쌓이므로 과거 기상이 더 중요한지 확인한다.
# (여기서는 시간 구멍을 무시한 대략적인 확인이고, 실제 피처는 아래에서 구멍을 메운 뒤 만든다.)
tmp = train.sort_values(["station", "datetime"]).copy()
tmp["WSPM_24h"] = tmp.groupby("station")["WSPM"].transform(lambda s: s.rolling(24, min_periods=1).mean())
print("\n지금 풍속과의 상관계수       :", round(tmp[[TARGET, "WSPM"]].corr().iloc[0, 1], 3))
print("지난 24시간 평균 풍속과의 상관:", round(tmp[[TARGET, "WSPM_24h"]].corr().iloc[0, 1], 3))
# -> 지난 24시간 평균 쪽의 상관이 더 강하다. 이것이 과거 기상 피처를 만드는 근거가 된다.


# 3. 전처리

# [핵심 3] train과 test를 이어 붙인다.
#   - test 첫 시각(2016-03-01 00시)의 '지난 24시간'은 train 마지막 구간에 있기 때문에 따로 계산하면 값이 비어 버린다.
#   - 피처는 기상 변수로만 만들고 PM2.5(정답)는 쓰지 않으므로 합쳐도 정답이 새어 나가지 않는다.
#   - is_train 열로 나중에 다시 train/test를 구분한다.
all_df = pd.concat([train.assign(is_train=1), test.assign(is_train=0)], ignore_index=True)

# [핵심 4] 관측소별로 2013-03-01 00시 ~ 2017-02-28 23시의 '모든 시간'을 가진 표를 만든다.
#          (관측소 12곳 x 전체 시간) 조합을 만든 뒤 원래 데이터를 맞춰 넣으면, 빠진 시간은 빈 행으로 생긴다.
#          이렇게 해야 rolling(24)가 정확히 '24시간'을 의미한다. (구멍이 있으면 24행 전이 실제로는 며칠 전일 수 있음)
grid = pd.MultiIndex.from_product(
    [all_df["station"].unique(), pd.date_range("2013-03-01", "2017-02-28 23:00", freq="h")],
    names=["station", "datetime"])
full = all_df.set_index(["station", "datetime"]).reindex(grid).reset_index()
full = full.sort_values(["station", "datetime"]).reset_index(drop=True)  # 관측소별 시간순 정렬
print("\n원래 행 수:", len(all_df), " 빈 시간까지 채운 행 수:", len(full))

# [핵심 5] 결측치는 변수의 성질에 맞게 다르게 채운다. (관측소별로 따로 처리해 다른 관측소 값이 섞이지 않게 함)
#   - 기온·기압·이슬점·풍속: 한 시간 사이에 급변하지 않으므로 앞뒤 시간 값으로 선형 보간
#   - 강수량: 비는 갑자기 오고 그치므로 보간하면 없던 비가 생길 수 있다 -> 0으로 채움 (대부분의 시간은 비가 안 옴)
#   - 풍향(문자): 평균을 낼 수 없으므로 직전 값으로 채움 (맨 앞이라 직전 값이 없으면 다음 값)
for col in ["TEMP", "PRES", "DEWP", "WSPM"]:
    full[col] = full.groupby("station")[col].transform(lambda s: s.interpolate(limit_direction="both"))
full["RAIN"] = full["RAIN"].fillna(0)
full["wd"] = full.groupby("station")["wd"].transform(lambda s: s.ffill().bfill())


# 4. 피처 엔지니어링

dt = full["datetime"]  # 아래에서 반복해서 쓰므로 짧은 이름으로 저장

# [핵심 6] 시간 피처. 'year'는 넣지 않는다.
#   트리 모델은 학습 범위 밖의 값을 외삽하지 못해 test(2016~2017년)를 train 마지막 연도처럼 취급하기 때문.
full["hour"] = dt.dt.hour            # 시각(0~23): 밤낮 패턴
full["month"] = dt.dt.month          # 월: 계절 패턴
full["dayofweek"] = dt.dt.dayofweek  # 요일(0=월요일): 평일/주말 교통량 차이
full["dayofyear"] = dt.dt.dayofyear  # 1년 중 몇 번째 날: 월보다 세밀한 계절 정보
# heating: 베이징 난방 기간(11/15 ~ 3/15) 여부. 석탄 난방이 겨울 고농도의 주요 원인이다.
full["heating"] = (((full["month"] == 11) & (dt.dt.day >= 15)) | full["month"].isin([12, 1, 2]) |
                   ((full["month"] == 3) & (dt.dt.day <= 15))).astype(int)

# [핵심 7] 이상치를 지우는 대신 원인을 피처로 만든다(불꽃놀이 시간대).
#   날씨만으로는 불꽃놀이를 설명할 수 없으므로 모델에 '이 시간은 특별하다'는 정보를 직접 준다.
#   설날 전날 18시 ~ 설날 12시, 정월대보름 18시 ~ 다음 날 06시를 1로 표시
lunar_new_year = ["2014-01-31", "2015-02-19", "2016-02-08", "2017-01-28"]  # 음력 설날 (양력 날짜)
lantern = ["2014-02-14", "2015-03-05", "2016-02-22", "2017-02-11"]         # 정월대보름 (설날 + 14일)
full["fireworks"] = 0
for d in map(pd.Timestamp, lunar_new_year):
    full.loc[(dt >= d - pd.Timedelta(hours=6)) & (dt < d + pd.Timedelta(hours=12)), "fireworks"] = 1
for d in map(pd.Timestamp, lantern):
    full.loc[(dt >= d + pd.Timedelta(hours=18)) & (dt < d + pd.Timedelta(hours=30)), "fireworks"] = 1
print("\n[불꽃놀이 시간대 여부별 PM2.5 평균]")
print(full.groupby("fireworks")[TARGET].mean())  # 불꽃놀이 시간대 평균이 평소의 약 2.5배

# [핵심 8] 풍향(16방위 문자)을 바람 벡터로 변환한다.
#   원-핫 인코딩은 N과 NNW가 가까운 방향이라는 정보를 잃는다.
#   각도 x 풍속으로 동서 성분(u), 남북 성분(v)을 만들면 '북풍이 얼마나 강한가'를 숫자 하나로 표현할 수 있다.
#   (기상 관례상 풍향은 바람이 불어오는 방향 -> v > 0 이면 북풍, 북풍은 깨끗한 공기를 몰고 와 농도를 낮춤)
directions = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
              "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
angle = np.deg2rad(full["wd"].map({d: i * 22.5 for i, d in enumerate(directions)}))  # 16방위 -> 각도(22.5도 간격) -> 라디안
full["wind_u"] = full["WSPM"] * np.sin(angle)  # 동서 성분 (양수 = 동쪽에서 불어옴)
full["wind_v"] = full["WSPM"] * np.cos(angle)  # 남북 성분 (양수 = 북쪽에서 불어옴)

# [핵심 9] 기온과 이슬점으로 상대습도를 계산한다(Magnus 공식). 습할수록 미세먼지가 잘 생성되고 쌓인다.
a, b = 17.625, 243.04  # Magnus 공식의 상수
full["RH"] = 100 * np.exp(a * full["DEWP"] / (b + full["DEWP"]) - a * full["TEMP"] / (b + full["TEMP"]))
full["dew_gap"] = full["TEMP"] - full["DEWP"]  # 기온과 이슬점의 차이: 작을수록 공기가 포화 상태(안개 등)에 가깝다

# [핵심 10] 과거 기상 시계열 피처 (성능 향상에 가장 크게 기여).
#   관측소별로 '현재와 과거' 값만 사용한다(미래 값을 쓰면 실제 상황에서는 알 수 없는 정보를 쓰는 셈).
#   - 지난 6/24/72시간 평균: 풍속, 바람 성분, 습도, 이슬점 -> 대기가 정체됐는지, 어느 쪽 바람이 이어졌는지
#   - 지난 24/72시간 누적 강수량 -> 비가 먼지를 씻어냄
#   - 지난 24/72시간 중 바람이 약했던(1 m/s 미만) 시간 수 -> 대기 정체 시간
#   - 24시간 전 대비 기압·이슬점·기온 변화 -> 차고 건조한 북쪽 공기가 들어오면 먼지가 걷힘
g = full.groupby("station")  # 관측소별로 계산해야 다른 관측소의 값이 섞이지 않는다


def roll(col, w, how="mean"):
    """관측소별로 현재 포함 지난 w시간 동안의 평균(mean) 또는 합계(sum)를 계산한다."""
    return g[col].transform(lambda s: getattr(s.rolling(w, min_periods=1), how)())


for w in [6, 24, 72]:                                       # 6시간, 1일, 3일
    for col in ["WSPM", "wind_v", "wind_u", "RH", "DEWP"]:
        full[f"{col}_mean{w}"] = roll(col, w)               # 예: WSPM_mean24 = 지난 24시간 평균 풍속
for w in [24, 72]:
    full[f"RAIN_sum{w}"] = roll("RAIN", w, "sum")           # 예: RAIN_sum24 = 지난 24시간 누적 강수량

full["calm"] = (full["WSPM"] < 1).astype(int)               # 바람이 거의 없는 시간이면 1
for w in [24, 72]:
    full[f"calm_hours{w}"] = roll("calm", w, "sum")         # 예: calm_hours24 = 지난 24시간 중 바람이 약했던 시간 수

for col in ["PRES", "DEWP", "TEMP"]:
    full[f"{col}_diff24"] = full[col] - g[col].shift(24)    # 예: PRES_diff24 = 지금 기압 - 24시간 전 기압

full["station"] = full["station"].astype("category")  # LightGBM이 관측소를 숫자가 아닌 범주로 처리하도록 지정

# [핵심 11] 피처 계산이 끝났으면 빈 시간을 채우려고 추가했던 행은 버리고 원래 train/test 행만 남긴다.
#           (추가했던 행은 id가 비어 있으므로 id가 있는 행만 고르면 된다)
# 모델 입력에서 제외할 열: 식별용(id, datetime, is_train), 정답(PM2.5), 쓰지 않기로 한 열(year, day),
#                         다른 형태로 바꾼 열(wd -> wind_u/v, calm -> calm_hours)
FEATURES = [c for c in full.columns
            if c not in ["id", "datetime", TARGET, "is_train", "year", "day", "wd", "calm"]]
print("\n피처 개수:", len(FEATURES))

data = full[full["id"].notna()].copy()
data["id"] = data["id"].astype(int)
tr = data[data["is_train"] == 1].sort_values("id").reset_index(drop=True)  # 피처가 추가된 train
te = data[data["is_train"] == 0].sort_values("id").reset_index(drop=True)  # 피처가 추가된 test


# 5. 모델링

# [핵심 12] 검증 데이터는 시간순으로 나눈다.
#   무작위로 섞으면 미래 정보가 학습에 섞여 점수가 실제보다 좋게 나온다.
#   실제 상황(과거로 학습 -> 미래를 예측)과 같게 2015-03-01 이전은 학습, 이후 1년은 검증에 사용한다.
valid_mask = tr["datetime"] >= "2015-03-01"
X_tr, y_tr = tr.loc[~valid_mask, FEATURES], tr.loc[~valid_mask, TARGET]  # 학습용 입력, 정답
X_va, y_va = tr.loc[valid_mask, FEATURES], tr.loc[valid_mask, TARGET]    # 검증용 입력, 정답
print("학습:", X_tr.shape, " 검증:", X_va.shape)

results = {}  # 모델별 검증 점수를 모아 두는 곳


def evaluate(name, pred):
    """검증 정답과 예측값을 비교해 RMSE, MAE, R²를 계산하고 저장한다."""
    results[name] = {"RMSE": mean_squared_error(y_va, pred) ** 0.5,  # 큰 오차에 민감 (주 지표)
                     "MAE": mean_absolute_error(y_va, pred),         # 평균적으로 몇 만큼 틀리는지
                     "R2": r2_score(y_va, pred)}                     # 1에 가까울수록 좋음, 0이면 평균으로 찍는 수준
    print(f"{name:<40}", {k: round(v, 3) for k, v in results[name].items()})


print("\n[검증 점수]")
# 가장 단순한 기준: 학습 데이터 평균으로 모두 찍었을 때. 모든 모델은 최소한 이보다 좋아야 한다.
evaluate("Mean only", np.full(len(y_va), y_tr.mean()))

# 베이스라인: 현재 기상만 쓴 선형회귀
BASIC = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "hour", "month"]
lr = LinearRegression().fit(X_tr[BASIC], y_tr)
evaluate("Linear regression (current weather)", lr.predict(X_va[BASIC]))

# LightGBM 설정
params = dict(objective="regression",   # 회귀 문제
              learning_rate=0.05,       # 한 번에 조금씩 학습 (작을수록 안정적, 대신 반복 횟수 증가)
              num_leaves=63,            # 트리 하나의 최대 잎 수 (클수록 복잡한 패턴 학습)
              min_child_samples=50,     # 잎 하나에 들어가야 하는 최소 데이터 수 (과적합 방지)
              subsample=0.8, subsample_freq=1,  # 매 반복마다 데이터의 80%만 사용 (과적합 방지)
              colsample_bytree=0.8,     # 트리마다 피처의 80%만 사용 (과적합 방지)
              n_estimators=3000,        # 최대 반복 횟수 (early stopping으로 그 전에 멈춤)
              verbose=-1, random_state=42)  # 로그 숨김, 결과 재현을 위한 시드 고정


def fit_lgb(cols, log_target=False):
    """LightGBM 학습. 검증 점수가 100회 연속 나아지지 않으면 멈춘다(early stopping, 과적합 방지)."""
    yt = np.log1p(y_tr) if log_target else y_tr   # log 타깃이면 정답을 log1p로 변환해서 학습
    yv = np.log1p(y_va) if log_target else y_va
    m = lgb.LGBMRegressor(**params)
    m.fit(X_tr[cols], yt, eval_set=[(X_va[cols], yv)],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    pred = m.predict(X_va[cols])
    return m, (np.expm1(pred) if log_target else pred)  # log로 학습했으면 expm1으로 원래 단위로 되돌림


# [핵심 13] 같은 모델에 피처를 단계적으로 추가하며 어떤 피처가 얼마나 도움이 되는지 비교한다.
CURRENT = BASIC + ["station", "dayofweek", "dayofyear", "heating",
                   "wind_u", "wind_v", "RH", "dew_gap", "fireworks"]   # 현재 시각의 정보만 쓴 피처
m1, p1 = fit_lgb(BASIC + ["station"]); evaluate("LGBM current weather", p1)                   # 1단계: 기본 기상
m2, p2 = fit_lgb(CURRENT);             evaluate("LGBM + wind vector/RH/time/fireworks", p2)   # 2단계: 현재 시각 파생 피처 추가
m3, p3 = fit_lgb(FEATURES);            evaluate("LGBM + past-weather features", p3)          # 3단계: 과거 기상 피처 추가

# [핵심 14] log 변환 비교: 999 같은 극단값의 영향을 줄여 학습을 안정시키는지 확인하고,
#           원래 타깃 / log 타깃 / 두 예측의 평균 중 검증 점수가 가장 좋은 것을 최종으로 선택한다.
m4, p4 = fit_lgb(FEATURES, True);      evaluate("LGBM + past-weather + log target", p4)       # 4단계: log 타깃
evaluate("LGBM raw + log average", (p3 + p4) / 2)                                             # 3단계와 4단계 평균

scores = pd.DataFrame(results).T.round(3)                       # 모든 모델 점수를 표로 정리
scores.to_csv(os.path.join(OUT_DIR, "validation_scores.csv"))   # 점수표 저장

# 피처 중요도: 모델이 예측할 때 어떤 피처를 많이 활용했는지 (gain = 해당 피처로 줄인 오차의 합)
imp = pd.Series(m4.booster_.feature_importance("gain"), index=FEATURES).sort_values()
imp.tail(20).plot(kind="barh", figsize=(8, 7), title="LightGBM feature importance (gain, top 20)")
save_fig("03_feature_importance.png")

# 오차 분석: 언제 크게 틀리는지 확인 (일평균 실제값 vs 예측값, 월별 평균 오차)
va = tr.loc[valid_mask, ["datetime", "station", TARGET]].copy()
va["pred"] = p4  # 최종 모델(log 타깃)의 검증 예측값
daily = va.groupby(va["datetime"].dt.date)[[TARGET, "pred"]].mean()
daily.plot(figsize=(16, 4), title="Validation daily mean: actual vs predicted")
save_fig("04_validation_actual_vs_pred.png")
(va["pred"] - va[TARGET]).abs().groupby(va["datetime"].dt.month).mean() \
    .plot(kind="bar", title="Validation MAE by month")
save_fig("05_validation_mae_by_month.png")  # 겨울(고농도 시기)에 오차가 크다


# 6. 최종 학습과 제출 파일 생성

# [핵심 15] train 전체(검증 기간 포함)로 다시 학습한다. 가장 최근 1년의 데이터까지 학습에 활용하기 위함이다.
#           데이터가 늘어난 만큼 검증에서 찾은 최적 반복 횟수를 비례해서 늘린다.
#           검증 결과 log 타깃 단독 모델이 가장 좋았으므로 그것을 사용한다.
n_iter = int(m4.best_iteration_ * len(tr) / len(X_tr))
final_model = lgb.LGBMRegressor(**{**params, "n_estimators": n_iter})
final_model.fit(tr[FEATURES], np.log1p(tr[TARGET]))
final_pred = np.clip(np.expm1(final_model.predict(te[FEATURES])), 0, None)  # 원래 단위로 되돌리고, 농도는 음수가 될 수 없으므로 0 미만은 0으로

# sample_submission의 id 순서에 맞춰 예측값을 채운다
submission = submission[["id"]].merge(pd.DataFrame({"id": te["id"], TARGET: final_pred}), on="id", how="left")
assert submission[TARGET].notna().all(), "예측이 비어 있는 id가 있습니다."  # 모든 id에 예측값이 있는지 확인
submission.to_csv(os.path.join(OUT_DIR, "submission.csv"), index=False)

print("\n[최종 검증 점수표]")
print(scores)
print("\n완료! 결과 파일 위치:", OUT_DIR)
print(sorted(os.listdir(OUT_DIR)))
