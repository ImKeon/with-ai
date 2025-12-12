from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import joblib
import pandas as pd
import numpy as np
import os

app = FastAPI(title="Golf Player Clustering API")

# 모델 파일이 저장된 디렉토리
MODEL_DIR = './saved_models_v1'


# ==========================================
# 1. 입력 데이터 스키마 정의 (Pydantic)
# ==========================================
class PlayerInput(BaseModel):
    # 기본 정보
    name: str = Field(..., example="Tiger Woods")
    age: float = Field(..., ge=5, le=100, example=15)
    gender: str = Field(..., pattern="^(남|여)$", example="남")

    # 피지컬 데이터
    height: float = Field(..., gt=0, description="키 (cm)", example=175.0)
    weight: float = Field(..., gt=0, description="체중 (kg)", example=72.0)
    skeletal_muscle_mass: Optional[float] = Field(None, description="골격근량 (kg)", example=35.0)
    sergeant_jump: Optional[float] = Field(None, description="서전트 점프 (cm)", example=50.0)
    medicine_ball: Optional[float] = Field(None, description="메디신볼 던지기 (m)", example=10.0)

    # 샷 데이터 (Trackman data)
    club_speed: float = Field(..., example=102.0)
    smash_factor: float = Field(..., example=1.45)
    attack_angle: float = Field(..., example=2.0)
    launch_angle: float = Field(..., example=14.0)
    spin_rate: float = Field(..., example=2500.0)
    max_height: float = Field(..., description="Max Height (m)", example=30.0)
    carry_distance: float = Field(..., description="Length Y (yds/m)", example=230.0)


# ==========================================
# 2. 내부 로직 함수
# ==========================================
def get_age_group(age: float) -> str:
    if age <= 12:
        return "12세 이하"
    elif age <= 17:
        return "13-17세"
    else:
        return "18세 이상"


def load_model(age_group: str, gender: str):
    """
    나이와 성별에 맞는 모델 파일(.pkl)을 로드합니다.
    """
    filename = f"model_{age_group}_{gender}.pkl".replace(" ", "")
    filepath = os.path.join(MODEL_DIR, filename)

    if not os.path.exists(filepath):
        return None

    try:
        return joblib.load(filepath)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


# ==========================================
# 3. API 엔드포인트
# ==========================================
@app.get("/")
async def root():
    return {"message": "Golf AI Clustering API is Running ⛳️"}


@app.post("/predict")
async def predict_cluster(data: PlayerInput):
    """
    선수 데이터를 받아 AI 분석 후 등급(Cluster)을 반환합니다.
    """

    # 1. 그룹 판별
    age_group = get_age_group(data.age)

    # 2. 모델 로드
    model_pack = load_model(age_group, data.gender)

    if model_pack is None:
        raise HTTPException(
            status_code=404,
            detail=f"해당 그룹({age_group}, {data.gender})에 대한 학습 모델이 존재하지 않습니다. 데이터가 부족할 수 있습니다."
        )

    # 3. 데이터 매핑 (API 입력(영어) -> 모델 학습 컬럼(한글/특정명칭))
    # [중요] 학습할 때 사용한 컬럼명과 정확히 일치해야 합니다.
    input_dict = {
        "키": data.height,
        "체중(kg)": data.weight,
        "골격근량(kg)": data.skeletal_muscle_mass,
        "서전트_1차": data.sergeant_jump,
        "메디신볼_1차": data.medicine_ball,
        "Club Speed": data.club_speed,
        "Smash Factor": data.smash_factor,
        "Attack Angle": data.attack_angle,
        "Launch Angle": data.launch_angle,
        "Spin Rate": data.spin_rate,
        "Max Height M": data.max_height,
        "Length Y": data.carry_distance
    }

    # DataFrame 변환
    df_input = pd.DataFrame([input_dict])

    # 4. 전처리 (Preprocessing)
    # 4-1. BMI 계산 (학습 때와 동일한 로직)
    df_input["BMI"] = df_input["체중(kg)"] / ((df_input["키"] / 100) ** 2)

    # 4-2. 필요한 변수만 추출 및 결측치 채우기
    # (사용자가 골격근량 등을 입력 안 했을 경우, 학습 데이터의 평균값으로 채움)
    required_features = model_pack['features']
    fill_values = model_pack['fill_values']

    # 모델에 필요한 컬럼 중 입력 데이터에 없는 게 있다면 NaN 처리 후 fillna
    for col in required_features:
        if col not in df_input.columns:
            df_input[col] = np.nan

    df_final = df_input[required_features].fillna(fill_values)

    # 5. 예측 (Transform -> Predict)
    try:
        # A. Scaler 적용
        scaler = model_pack['scaler']
        X_scaled = scaler.transform(df_final)

        # B. PCA 적용
        pca = model_pack['pca']
        X_pca = pca.transform(X_scaled)

        # C. K-Means 예측 (Raw Label)
        kmeans = model_pack['kmeans']
        raw_label = kmeans.predict(X_pca)[0]

        # D. Label Mapping (0~3등급 정렬된 값으로 변환)
        # label_map이 {0: 1, 1: 0 ...} 형태이므로 key로 접근
        label_map = model_pack['label_map']
        final_grade = int(label_map[raw_label])

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction Error: {str(e)}")

    # 6. 결과 반환
    # 등급별 멘트 예시 (서비스에 맞게 수정 가능)
    grade_descriptions = {
        0: "Beginner / Developing (기초 체력 및 기술 향상 필요)",
        1: "Intermediate (평균적인 수행 능력)",
        2: "Advanced (우수한 잠재력 보유)",
        3: "Elite (최상위 그룹)"
    }

    return {
        "player_name": data.name,
        "group_info": {
            "age_group": age_group,
            "gender": data.gender
        },
        "analysis_result": {
            "cluster_id": final_grade,
            "cluster_name": grade_descriptions.get(final_grade, "Unknown"),
            "total_clusters": 4
        },
        "input_summary": {
            "bmi": round(df_input["BMI"].iloc[0], 2),
            "club_speed": data.club_speed,
            "carry_distance": data.carry_distance
        }
    }

# 실행 명령 (터미널에서):
# uvicorn main:app --reload