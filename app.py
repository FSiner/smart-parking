import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import base64
import time

# 1. 화면 기본 설정
st.set_page_config(page_title="AI 스마트 주차장", layout="wide")

# 2. 새로고침(F5) 방어 전역 시스템 상태
class PersistentParkingState:
    def __init__(self):
        self.b_spaces = 15
        self.c_spaces = 15
        self.parking_active = False
        self.parked_zone = None
        self.start_time = None
        self.vehicle_type = None

@st.cache_resource
def get_global_state():
    return PersistentParkingState()

state = get_global_state()

# 로컬 이미지 변환 함수
@st.cache_data
def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        return base64.b64encode(f.read()).decode()

try:
    img_base64 = get_base64_of_bin_file('image_792c25.jpg')
    bg_style = f"""
        background-image: 
            linear-gradient(to bottom, rgba(11, 12, 16, 0.5) 0%, rgba(11, 12, 16, 1) 80%), 
            url('data:image/jpeg;base64,{img_base64}');
    """
except FileNotFoundError:
    bg_style = "background-color: #0b0c10;"

# 3. 커스텀 CSS (📱 모바일 반응형 UI 추가)
st.markdown(f"""
    <style>
    .stApp {{
        {bg_style}
        background-size: 100% auto;
        background-repeat: no-repeat;
        background-position: top;
    }}
    
    /* 기본 PC 화면용 디자인 */
    .block-container {{
        background-color: rgba(20, 24, 33, 0.88);
        backdrop-filter: blur(12px);
        padding: 3rem;
        border-radius: 20px;
        box-shadow: 0 8px 32px 0 rgba(102, 252, 241, 0.2);
        border: 1px solid rgba(102, 252, 241, 0.25);
        margin-top: 4vh;
    }}

    h1, h2, h3, p, span, div {{ color: #e0e6ed !important; }}
    
    .main-title {{ 
        color: #66fcf1 !important; 
        text-align: center; 
        font-weight: 900;
        text-shadow: 0 0 15px rgba(102, 252, 241, 0.6); 
        margin-bottom: 5px;
    }}
    
    .zone-info-box {{
        background-color: rgba(69, 162, 158, 0.15);
        border: 1px dashed #66fcf1;
        padding: 12px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 1.1rem;
        margin-bottom: 10px;
    }}
    
    [data-testid="stMetricValue"] {{
        color: #66fcf1 !important;
        font-size: 2.3rem !important;
        font-weight: bold;
    }}

    /* 📱 모바일 환경 최적화 (화면 너비 768px 이하일 때 자동 적용) */
    @media (max-width: 768px) {{
        .block-container {{
            padding: 1.2rem; /* 여백을 줄여서 모바일 화면을 넓게 씁니다 */
            margin-top: 1vh;
            border-radius: 10px;
        }}
        .main-title {{
            font-size: 1.8rem !important; /* 모바일에서 제목 크기 축소 */
        }}
        .zone-info-box {{
            font-size: 0.9rem; /* 안내 문구 크기 조절 */
            padding: 8px;
        }}
        [data-testid="stMetricValue"] {{
            font-size: 1.8rem !important; /* 대시보드 숫자 크기 축소 */
        }}
    }}
    </style>
""", unsafe_allow_html=True)

# 4. AI 모델 설정
class_names = ['sedan', 'suv']  

@st.cache_resource
def load_model():
    model = models.mobilenet_v2(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(class_names))
    model.load_state_dict(torch.load('parking_model.pth', map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 5. 헤더 타이틀 및 구역 정보
st.markdown("<h1 class='main-title'>🚗 AI 스마트 주차 관제 시스템</h1>", unsafe_allow_html=True)
st.write("")

intro_col1, intro_col2 = st.columns(2)
with intro_col1:
    st.markdown("<div class='zone-info-box' style='border-color: #0ff;'>🟦 Sector B : 세단(Sedan) 전용</div>", unsafe_allow_html=True)
with intro_col2:
    st.markdown("<div class='zone-info-box' style='border-color: #f0f;'>🟩 Sector C : SUV 광폭 전용</div>", unsafe_allow_html=True)

st.write("---")

# 6. 실시간 대시보드
m1, m2, m3 = st.columns(3)
total_spaces = state.b_spaces + state.c_spaces
with m1:
    st.metric(label="📊 전체 잔여 주차면", value=f"{total_spaces} 면")
with m2:
    st.metric(label="🚗 Sector B (세단)", value=f"{state.b_spaces} / 15 면")
with m3:
    st.metric(label="🚙 Sector C (SUV)", value=f"{state.c_spaces} / 15 면")

st.write("---")

# 7. UI 분기 및 로직 처리
if state.parking_active:
    st.markdown("## 🛑 실시간 차량 주차 관리 단말기")
    
    panel_col1, panel_col2 = st.columns(2)
    with panel_col1:
        st.success(f"✅ 차량 관제 승인: **{state.vehicle_type.upper()}**")
        st.info(f"🅿️ 배정 구역 입차 완료: **Sector {state.parked_zone}**")
        
        elapsed_seconds = int(time.time() - state.start_time)
        mins, secs = divmod(elapsed_seconds, 60)
        
        st.metric(label="⏱️ 주차 경과 시간", value=f"{mins:02d}분 {secs:02d}초")

    with panel_col2:
        st.markdown("### 🛠️ 출차 및 시스템 제어")
        st.write("차량이 구역을 점유 중입니다. 출차 시 아래 버튼을 눌러 공간을 복구하세요.")
        
        if st.button("🚨 주차 종료 (출차)", type="primary", use_container_width=True):
            if state.parked_zone == 'B':
                state.b_spaces = min(15, state.b_spaces + 1)
            elif state.parked_zone == 'C':
                state.c_spaces = min(15, state.c_spaces + 1)
            
            state.parking_active = False
            state.parked_zone = None
            state.start_time = None
            state.vehicle_type = None
            st.rerun()

    time.sleep(1)
    st.rerun()

else:
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📸 차량 입차 스캐너")
        tab1, tab2 = st.tabs(["📁 파일 업로드 (모바일 권장)", "📷 실시간 카메라 촬영"])
        
        active_file = None
        with tab1:
            st.info("💡 모바일 접속 시, 아래 버튼을 누르면 카메라가 켜집니다.")
            file_data = st.file_uploader("차량 사진을 업로드하거나 촬영하세요", type=["jpg", "png", "jpeg"], key="file_upload")
        with tab2:
            camera_data = st.camera_input("카메라 권한 승인 후 촬영을 진행하세요", key="camera_scan")
            
        if file_data is not None:
            active_file = file_data
        elif camera_data is not None:
            active_file = camera_data

    with col2:
        st.markdown("### 🔍 입차 분석 터미널")
        if active_file is not None:
            image = Image.open(active_file).convert('RGB')
            st.image(image, caption='[ SYSTEM ] 분석 진입 이미지', use_container_width=True)
            
            with st.spinner('인공지능 알고리즘 연산 중...'):
                img_tensor = transform(image).unsqueeze(0)
                with torch.no_grad():
                    outputs = model(img_tensor)
                    probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                    confidence, predicted_idx = torch.max(probabilities, 0)
                
                predicted_class = class_names[predicted_idx.item()]
                
                can_park = False
                target_zone = None
                
                if predicted_class == 'sedan':
                    target_zone = 'B'
                    if state.b_spaces > 0:
                        state.b_spaces -= 1
                        can_park = True
                elif predicted_class == 'suv':
                    target_zone = 'C'
                    if state.c_spaces > 0:
                        state.c_spaces -= 1
                        can_park = True

                if can_park:
                    state.parking_active = True
                    state.parked_zone = target_zone
                    state.vehicle_type = predicted_class
                    state.start_time = time.time()
                    st.rerun()
                else:
                    st.error(f"❌ 진입 불가능: Sector {target_zone}의 주차 공간이 만차 상태입니다.")
        else:
            st.write("차량 데이터가 감지되지 않았습니다. 좌측 스캐너에 차량을 인식시켜 주십시오.")