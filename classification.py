import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib  # 모델 저장용
import os
import platform
import warnings

# ==========================================
# 0. 환경 설정
# ==========================================
warnings.filterwarnings("ignore", category=UserWarning)

# 폰트 설정
if platform.system() == 'Darwin':
    plt.rcParams['font.family'] = 'AppleGothic'
elif platform.system() == 'Windows':
    plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 출력 옵션 (특성표를 잘 보기 위함)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', '{:.2f}'.format)

# ==========================================
# 1. 설정 (Configuration)
# ==========================================
FILE_PATH = './data_master.xlsx'  # 데이터 경로
SAVE_DIR = './saved_models_v1'  # 모델 저장 경로
MIN_SAMPLES = 7  # 최소 데이터 수
N_CLUSTERS = 4  # 군집 개수 (0, 1, 2, 3 등급)
N_PCA_COMPONENTS = 3  # PCA 차원 수

# [분석 변수 정의]
# 샷 데이터 (비거리, 탄도 포함)
SHOT_FEATURES = [
    "Club Speed", "Smash Factor", "Attack Angle", "Launch Angle", "Spin Rate",
    "Max Height M", "Length Y"
]

# 피지컬 원본 데이터 (BMI 계산용)
PHYSICAL_FEATURES_RAW = ["키", "체중(kg)", "골격근량(kg)", "서전트_1차", "메디신볼_1차"]

# 최종 모델에 들어갈 변수 (체중 대신 BMI 사용)
MODEL_FEATURES = ["키", "BMI", "골격근량(kg)", "서전트_1차", "메디신볼_1차"] + SHOT_FEATURES


# ==========================================
# 2. 데이터 로드 및 전처리
# ==========================================
def load_and_preprocess(path):
    try:
        df = pd.read_excel(path)
        print(f"✅ 파일 로드 성공: {len(df)}행")
    except Exception as e:
        print(f"❌ 파일 로드 실패: {e}")
        return None

    df.columns = df.columns.str.strip()

    # 1. 숫자형 변환 (오타 방지)
    all_check_cols = list(set(PHYSICAL_FEATURES_RAW + SHOT_FEATURES))
    for col in all_check_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # 2. BMI 생성
    if "키" in df.columns and "체중(kg)" in df.columns:
        # 키가 0이거나 NaN인 경우 제외하고 계산
        df["BMI"] = df["체중(kg)"] / ((df["키"] / 100) ** 2)
        df.loc[df["키"] == 0, "BMI"] = np.nan

    # 3. 성별/나이 그룹핑
    if "성별" in df.columns:
        df["성별"] = df["성별"].replace("님", "남")

    if "나이(만)" in df.columns:
        conditions = [
            df["나이(만)"] <= 12,
            (df["나이(만)"] > 12) & (df["나이(만)"] <= 17),
            df["나이(만)"] > 17
        ]
        choices = ["12세 이하", "13-17세", "18세 이상"]
        df["age_group"] = np.select(conditions, choices, default="Unknown")
    else:
        df["age_group"] = "Unknown"

    return df


def remove_duplicates(df):
    """중복 데이터를 제거하고 평균값 사용"""
    id_cols = ['Player', '성별', 'age_group']
    valid_id_cols = [c for c in id_cols if c in df.columns]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    df_clean = df.groupby(valid_id_cols)[numeric_cols].mean().reset_index()
    print(f"📊 중복 제거 완료: {len(df_clean)}명 (고유 인원)")
    return df_clean


# ==========================================
# 3. 분석, 특성 확인 및 모델 저장 (핵심)
# ==========================================
def run_analysis_and_save(df):
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)

    results = df.copy()
    valid_features = [c for c in MODEL_FEATURES if c in results.columns]
    print(f"\n📌 최종 분석 변수: {valid_features}")

    # 결과 저장을 위한 컬럼 초기화
    results['cluster_label'] = -1

    age_groups = ["12세 이하", "13-17세", "18세 이상"]
    genders = ["남", "여"]

    for age in age_groups:
        for gender in genders:
            # 1. 그룹 필터링
            target_idx = results[(results["age_group"] == age) & (results["성별"] == gender)].index
            group_df = results.loc[target_idx]
            n = len(group_df)

            if n < MIN_SAMPLES:
                print(f"\n⚠️ [Skip] {age}/{gender} (n={n}) - 데이터 부족")
                continue

            print(f"\n" + "=" * 60)
            print(f" 🚀 분석 시작: {age} / {gender} (n={n})")
            print(f"=" * 60)

            # 2. 결측치 처리 (평균 대치) & 데이터 준비
            X = group_df[valid_features].copy()
            # 결측치 채우기용 평균값 (나중에 서버에서 쓰기 위해 저장)
            fill_values = X.mean()
            X = X.fillna(fill_values)

            # 3. 모델링 파이프라인 (Scaler -> PCA -> KMeans)
            # A. Scaler
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # B. PCA
            actual_n_comp = min(N_PCA_COMPONENTS, X.shape[1], n - 1)
            pca = PCA(n_components=actual_n_comp)
            X_pca = pca.fit_transform(X_scaled)

            # C. K-Means
            kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
            raw_labels = kmeans.fit_predict(X_pca)

            # 4. 라벨 정렬 (매우 중요!)
            # 0번이 '비거리 짧음', 3번이 '비거리 김'이 되도록 정렬
            sort_col = "Length Y" if "Length Y" in X.columns else "Club Speed"

            # 각 클러스터의 평균 비거리 계산
            temp_df = pd.DataFrame({'label': raw_labels, 'score': X[sort_col].values})
            rank_map = temp_df.groupby('label')['score'].mean().sort_values().index
            # 매핑 생성 (Old -> New)
            label_map = {old: new for new, old in enumerate(rank_map)}
            # 라벨 변환
            final_labels = np.array([label_map[l] for l in raw_labels])

            # 정렬된 라벨로 kmeans cluster centers도 재정렬 (나중에 predict시 필요하진 않지만 정합성 위해)
            # (주의: scikit-learn kmeans 객체 내부를 수정하는 건 복잡하므로,
            #  실무에선 predict 후 label_map을 통과시키는 방식을 씁니다.)

            # 결과 DataFrame에 저장
            results.loc[target_idx, 'cluster_label'] = final_labels

            # 5. 성능 평가
            sil_score = silhouette_score(X_pca, final_labels)
            print(f" -> Silhouette Score: {sil_score:.3f} (건전성)")

            # 6. [중요] 그룹별 특성(성적표) 출력
            print(f"\n📊 [그룹별 특성 요약 - {age} {gender}]")
            summary_df = X.copy()
            summary_df['Cluster'] = final_labels
            # 주요 지표만 뽑아서 평균 보기
            display_cols = ['Length Y', 'Club Speed', 'Smash Factor', '키', 'BMI', '골격근량(kg)']
            display_cols = [c for c in display_cols if c in summary_df.columns]

            cluster_summary = summary_df.groupby('Cluster')[display_cols].mean()
            print(cluster_summary)
            print("-" * 60)

            # 7. 모델 파일 저장 (.pkl)
            # 서버에서 "새로운 데이터"가 들어왔을 때 필요한 모든 것을 저장
            model_pack = {
                'description': f"{age} {gender} Clustering Model",
                'features': valid_features,  # 어떤 컬럼을 썼는지
                'fill_values': fill_values,  # 결측치는 뭘로 채울지
                'scaler': scaler,  # 스케일러 객체
                'pca': pca,  # PCA 객체
                'kmeans': kmeans,  # KMeans 객체
                'label_map': label_map  # 0,1,2,3 정렬 매핑 테이블
            }

            filename = f"model_{age}_{gender}.pkl".replace(" ", "")
            save_path = os.path.join(SAVE_DIR, filename)
            joblib.dump(model_pack, save_path)
            print(f"💾 모델 저장 완료: {save_path}")

    return results


# ==========================================
# 실행 (Main)
# ==========================================
if __name__ == "__main__":
    # 1. 데이터 로드
    df_raw = load_and_preprocess(FILE_PATH)

    if df_raw is not None:
        # 2. 중복 제거
        df_unique = remove_duplicates(df_raw)

        # 3. 분석 실행 및 저장
        df_final = run_analysis_and_save(df_unique)

        print("\n✅ 모든 과정이 완료되었습니다. 'saved_models_v1' 폴더를 확인하세요.")