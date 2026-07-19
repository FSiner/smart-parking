import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import base64
import time
import threading
import streamlit.components.v1 as components

# 1. 화면 기본 설정
st.set_page_config(page_title="AI 스마트 주차장", layout="wide")

# 2. [공유 메모리] 동시성 제어(Lock)가 적용된 주차장 객체
class ParkingLot:
    def __init__(self):
        self.b_spaces = 15
        self.c_spaces = 15
        self.lock = threading.Lock()

    def park(self, zone):
        with self.lock:
            if zone == 'B' and self.b_spaces > 0:
                self.b_spaces -= 1
                return True
            elif zone == 'C' and self.c_spaces > 0:
                self.c_spaces -= 1
                return True
            return False

    def leave(self, zone):
        with self.lock:
            if zone == 'B':
                self.b_spaces = min(15, self.b_spaces + 1)
            elif zone == 'C':
                self.c_spaces = min(15, self.c_spaces + 1)

@st.cache_resource
def get_parking_lot():
    return ParkingLot()

lot = get_parking_lot()

# 3. [개별 메모리] URL 쿼리 파라미터를 이용한 새로고침 방어 로직 🌟
if 'parking_active' not in st.session_state:
    # 주소창(URL)에 주차 기록이 남아있는지 확인
    if 'parked_zone' in st.query_params:
        st.session_state.parking_active = True
        st.session_state.parked_zone = st.query_params['parked_zone']
        st.session_state.start_time = float(st.query_params['start_time'])
        st.session_state.vehicle_type = st.query_params['vehicle_type']
    else:
        st.session_state.parking_active = False
        st.session_state.parked_zone = None
        st.session_state.start_time = None
        st.session_state.vehicle_type = None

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

# 4. 커스텀 CSS
st.markdown(f"""
    <style>
    .stApp {{
        {bg_style}
        background-size: 100% auto;
        background-repeat: no-repeat;
        background-position: top;
    }}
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
    @media (max-width: 768px) {{
        .block-container {{ padding: 1.2rem; margin-top: 1vh; border-radius: 10px; }}
        .main-title {{ font-size: 1.8rem !important; }}
        .zone-info-box {{ font-size: 0.9rem; padding: 8px; }}
        [data-testid="stMetricValue"] {{ font-size: 1.8rem !important; }}
    }}
    </style>
""", unsafe_allow_html=True)

# 5. AI 모델 설정
class_names = ['sedan', 'suv']  

# 5-1. 차량 여부 검증용 범용 모델 (ImageNet)
@st.cache_resource
def load_validator_model():
    weights = models.MobileNet_V2_Weights.DEFAULT
    validator = models.mobilenet_v2(weights=weights)
    validator.eval()
    return validator

# 5-2. 세단/SUV 분류 커스텀 모델
@st.cache_resource
def load_custom_model():
    model = models.mobilenet_v2(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(class_names))
    try:
        model.load_state_dict(torch.load('parking_model.pth', map_location=torch.device('cpu')))
    except FileNotFoundError:
        pass # Streamlit Cloud 환경에서 에러 방지를 위해 pass 처리
    model.eval()
    return model

validator_model = load_validator_model()
custom_model = load_custom_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

CAR_CLASSES = {436, 468, 511, 575, 609, 627, 656, 675, 705, 717, 734, 751, 817, 864}

def is_valid_car(tensor_img):
    with torch.no_grad():
        out = validator_model(tensor_img)
        prob = torch.nn.functional.softmax(out[0], dim=0)
        top_prob, top_catid = torch.topk(prob, 3)
        for catid in top_catid:
            if catid.item() in CAR_CLASSES:
                return True
    return False

# 6. 헤더 타이틀 및 구역 정보
st.markdown("<h1 class='main-title'>🚗 AI 스마트 주차 관제 시스템</h1>", unsafe_allow_html=True)
st.write("")

intro_col1, intro_col2 = st.columns(2)
with intro_col1:
    st.markdown("<div class='zone-info-box' style='border-color: #0ff;'>🟦 Sector B : 세단(Sedan) 전용</div>", unsafe_allow_html=True)
with intro_col2:
    st.markdown("<div class='zone-info-box' style='border-color: #f0f;'>🟩 Sector C : SUV 광폭 전용</div>", unsafe_allow_html=True)

st.write("---")

# 7. 실시간 대시보드
m1, m2, m3 = st.columns(3)
total_spaces = lot.b_spaces + lot.c_spaces
with m1:
    st.metric(label="📊 전체 잔여 주차면", value=f"{total_spaces} 면")
with m2:
    st.metric(label="🚗 Sector B (세단)", value=f"{lot.b_spaces} / 15 면")
with m3:
    st.metric(label="🚙 Sector C (SUV)", value=f"{lot.c_spaces} / 15 면")

st.write("---")

# 8. 개별 접속자 화면 분기
if st.session_state.parking_active:
    st.markdown("## 🛑 실시간 차량 주차 관리 단말기")
    
    panel_col1, panel_col2 = st.columns(2)
    with panel_col1:
        st.success(f"✅ 차량 관제 승인: **{st.session_state.vehicle_type.upper()}**")
        st.info(f"🅿️ 배정 구역 입차 완료: **Sector {st.session_state.parked_zone}**")
        
        js_timer = f"""
        <div style="font-family: sans-serif;">
            <div style="font-size: 14px; color: #e0e6ed; margin-bottom: 4px;">⏱️ 주차 경과 시간</div>
            <div id="timer" style="font-size: 2.3rem; font-weight: bold; color: #66fcf1;">계산 중...</div>
        </div>
        <script>
            var startTime = {st.session_state.start_time} * 1000;
            setInterval(function() {{
                var now = new Date().getTime();
                var distance = Math.floor((now - startTime) / 1000);
                var mins = Math.floor(distance / 60);
                var secs = distance % 60;
                document.getElementById("timer").innerHTML = 
                    (mins < 10 ? "0" : "") + mins + "분 " + 
                    (secs < 10 ? "0" : "") + secs + "초";
            }}, 1000);
        </script>
        """
        components.html(js_timer, height=80)

    with panel_col2:
        st.markdown("### 🛠️ 출차 및 시스템 제어")
        st.write("차량이 구역을 점유 중입니다. 출차 시 아래 버튼을 눌러 공간을 복구하세요.")
        
        if st.button("🚨 주차 종료 (출차)", type="primary", use_container_width=True):
            # 출차 시 글로벌 공간 복구
            lot.leave(st.session_state.parked_zone)
            
            # 내 폰의 세션 초기화
            st.session_state.parking_active = False
            st.session_state.parked_zone = None
            st.session_state.start_time = None
            st.session_state.vehicle_type = None
            
            # URL 기록 지우기 🌟
            st.query_params.clear()
            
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
                
                if not is_valid_car(img_tensor):
                    st.error("🚨 오류: 자동차가 아닙니다! 올바른 차량 사진을 업로드해주세요.")
                else:
                    with torch.no_grad():
                        outputs = custom_model(img_tensor)
                        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                        confidence, predicted_idx = torch.max(probabilities, 0)
                    
                    predicted_class = class_names[predicted_idx.item()]
                    target_zone = 'B' if predicted_class == 'sedan' else 'C'
                    
                    if lot.park(target_zone):
                        current_t = time.time()
                        
                        # 내 폰 세션 기록
                        st.session_state.parking_active = True
                        st.session_state.parked_zone = target_zone
                        st.session_state.vehicle_type = predicted_class
                        st.session_state.start_time = current_t
                        
                        # 새로고침 방지를 위해 URL 주소창에 내 상태 기록 🌟
                        st.query_params["parked_zone"] = target_zone
                        st.query_params["start_time"] = str(current_t)
                        st.query_params["vehicle_type"] = predicted_class
                        
                        del img_tensor, outputs 
                        st.rerun()
                    else:
                        st.error(f"❌ 진입 불가능: Sector {target_zone}의 주차 공간이 만차 상태입니다.")
                        del img_tensor
        else:
            st.write("차량 데이터가 감지되지 않았습니다. 좌측 스캐너에 차량을 인식시켜 주십시오.")
