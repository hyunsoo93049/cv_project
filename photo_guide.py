import cv2
import numpy as np

# ----------------------------------------------------
# 0. 색상 및 상수 정의
# ----------------------------------------------------
COLOR_WHITE = (255, 255, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_BLUE_PERSON = (255, 100, 0) # BGR: 파란색 계열
COLOR_RED_TARGET = (0, 0, 255)
COLOR_GREEN_ARROW = (0, 255, 0)

# 구도 타입 정의 (나중에 EfficientNet의 출력과 일치해야 함)
CROP_TYPE_FULL = 1  # 전신
CROP_TYPE_BUST = 2  # 상반신

# ----------------------------------------------------
# 1. 시각화 및 가이드 함수
# ----------------------------------------------------

def draw_composition_guides(frame):
    """
    프레임에 기본적인 구도 가이드라인(삼분할)을 그립니다.
    """
    height, width, _ = frame.shape
    
    # 삼분할 선 위치 계산
    third_w1, third_w2 = width // 3, (width // 3) * 2
    third_h1, third_h2 = height // 3, (height // 3) * 2
    
    # 가로선 그리기
    cv2.line(frame, (0, third_h1), (width, third_h1), COLOR_WHITE, 1)
    cv2.line(frame, (0, third_h2), (width, third_h2), COLOR_WHITE, 1)
    
    # 세로선 그리기
    cv2.line(frame, (third_w1, 0), (third_w1, height), COLOR_WHITE, 1)
    cv2.line(frame, (third_w2, 0), (third_w2, height), COLOR_WHITE, 1)
    
    # 교차점 (황금점)에 작은 원 그리기
    radius = 5
    cv2.circle(frame, (third_w1, third_h1), radius, COLOR_YELLOW, -1)
    cv2.circle(frame, (third_w2, third_h1), radius, COLOR_YELLOW, -1)
    cv2.circle(frame, (third_w1, third_h2), radius, COLOR_YELLOW, -1)
    cv2.circle(frame, (third_w2, third_h2), radius, COLOR_YELLOW, -1)
    
    return frame

def draw_person_box(frame, person_box):
    """
    가상의 사람 경계 상자를 화면에 그립니다. (YOLO 감지 시뮬레이션)
    """
    if person_box:
        # person_box = [x1, y1, x2, y2]
        cv2.rectangle(frame, (person_box[0], person_box[1]), (person_box[2], person_box[3]), COLOR_BLUE_PERSON, 2) 
    return frame

def draw_crop_guide(frame, crop_type, person_box):
    """
    추천 크롭 타입에 따라 화면에 안내 가이드라인을 그립니다.
    """
    height, width, _ = frame.shape
    
    # 가상의 사람 중심을 기준으로 크롭 영역을 계산
    if not person_box:
        return frame
        
    p_center_x = (person_box[0] + person_box[2]) // 2
    p_center_y = (person_box[1] + person_box[3]) // 2
    
    if crop_type == CROP_TYPE_BUST:
        # 상반신 크롭 가이드 (가상의 상반신 영역)
        crop_box_w = int(width * 0.4)
        crop_box_h = int(height * 0.7)
        
        # 중심 기반으로 크롭 박스 계산
        x1 = p_center_x - crop_box_w // 2
        y1 = p_center_y - crop_box_h // 2
        x2 = p_center_x + crop_box_w // 2
        y2 = p_center_y + crop_box_h // 2
        
        # 안내 메시지
        text = "Recommended: BUST SHOT"
        color = COLOR_YELLOW
        
        # 크롭 박스 그리기 (점선 효과를 위해 여러 선을 사용하거나 두께를 다르게 할 수 있음)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
    elif crop_type == CROP_TYPE_FULL:
        # 전신 크롭 가이드 (현재는 큰 사각형으로만 표시)
        text = "Recommended: FULL SHOT"
        color = COLOR_GREEN_ARROW
        # 이 경우, 현재 person_box가 전신이 맞는지 검증하는 로직이 필요
        cv2.rectangle(frame, (person_box[0] - 10, person_box[1] - 10), (person_box[2] + 10, person_box[3] + 10), color, 1)

    else: # 기타 타입 또는 클로즈업
        return frame
        
    # 화면 하단에 추천 타입 텍스트 표시
    cv2.putText(frame, text, (width // 2 - 100, height - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
    return frame


def draw_ai_guidance(frame, target_x, target_y, score):
    """
    AI가 제시하는 최적 각도/위치와 점수를 시각적으로 안내합니다.
    """
    height, width, _ = frame.shape
    center_x, center_y = width // 2, height // 2
    
    # --- AI 목표 지점 시각화 (빨간색 타겟) ---
    cv2.circle(frame, (target_x, target_y), 15, COLOR_RED_TARGET, 3) 
    cv2.circle(frame, (target_x, target_y), 5, COLOR_RED_TARGET, -1) 
    
    # --- 화살표 및 텍스트 안내 ---
    distance = np.sqrt((target_x - center_x)**2 + (target_y - center_y)**2)
    
    if distance > 40: 
        cv2.arrowedLine(
            frame, 
            (center_x, center_y), 
            (target_x, target_y), 
            COLOR_GREEN_ARROW,
            3, 
            tipLength=0.3
        )
        cv2.putText(frame, "MOVE CAMERA!", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_GREEN_ARROW, 2)
    else:
        cv2.putText(frame, "PERFECT ANGLE!", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_RED_TARGET, 2)
    
    # --- 구도 점수 표시 ---
    score_text = f"Score: {score:.2f}"
    cv2.putText(frame, score_text, (width - 150, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_YELLOW, 2)
        
    return frame

# ----------------------------------------------------
# 2. AI 모델 통합 스켈레톤 (더미 값 반환)
# ----------------------------------------------------

def get_ai_prediction(frame, width, height, person_box):
    """
    (더미 로직) 가상의 사람 위치를 기반으로 최적 구도 위치와 점수, 추천 크롭 타입을 반환합니다.
    """
    if not person_box:
        # 사람이 인식되지 않으면 화면 중앙을 목표로 설정하고, 상반신 타입 추천
        return width // 2, height // 2, 2.0, CROP_TYPE_BUST # 🚨 이제 크롭 타입도 반환

    person_center_x = (person_box[0] + person_box[2]) // 2
    person_center_y = (person_box[1] + person_box[3]) // 2
    
    # -------------------------------------------------------------------
    # 🚨 시뮬레이션 로직: 가상의 AI가 '전신 구도'와 '상반신 구도'를 번갈아 추천
    # 사람이 화면의 절반 이상을 차지하면 상반신을 추천한다고 가정
    person_height = person_box[3] - person_box[1]
    screen_height = height
    
    if person_height / screen_height > 0.6: # 인물이 화면의 60% 이상 차지
        recommended_crop = CROP_TYPE_BUST
        # 상반신 추천 시, 사람이 화면 중앙에 오도록 유도 (안정적 구도)
        optimal_x = width // 2
        optimal_y = height // 2
    else:
        recommended_crop = CROP_TYPE_FULL
        # 전신 추천 시, 우측 상단 황금점(W*2/3, H/3)을 목표로 유도
        optimal_x = (width * 2) // 3
        optimal_y = height // 3
    # -------------------------------------------------------------------

    # 최적 목표 지점을 '사람의 현재 위치'와 '이상적인 구도점' 사이의 중간점으로 설정
    target_x = int((person_center_x * 0.5) + (optimal_x * 0.5))
    target_y = int((person_center_y * 0.5) + (optimal_y * 0.5))
    
    # 구도 점수 계산
    distance = np.sqrt((target_x - person_center_x)**2 + (target_y - person_center_y)**2)
    score = np.clip(4.9 - distance / 200, 3.0, 4.9)

    return target_x, target_y, score, recommended_crop

# ----------------------------------------------------
# 3. 메인 실행 함수
# ----------------------------------------------------

def run_photo_guide():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("에러: 카메라를 열 수 없습니다. 카메라 인덱스를 확인해 보세요.")
        return

    print("--- AI Photo Guide 프로그램 시작: 'q'를 눌러 종료하세요. ---")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    np.random.seed(42)
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("프레임을 읽을 수 없습니다. 루프를 종료합니다.")
            break
            
        # --- 0. 가상의 사람 위치 생성 (YOLO 시뮬레이션) ---
        center_offset_x = np.random.randint(-20, 20)
        center_offset_y = np.random.randint(-15, 15)
        
        person_box = [
            width // 2 - 100 + center_offset_x,
            height // 2 - 150 + center_offset_y,
            width // 2 + 100 + center_offset_x,
            height // 2 + 150 + center_offset_y
        ]
        
        # 1. AI 추론 단계: 이제 크롭 타입도 함께 예측
        target_x, target_y, score, recommended_crop = get_ai_prediction(frame, width, height, person_box)
        
        # 2. 구도 가이드라인 그리기 (정적인 요소)
        frame = draw_composition_guides(frame)
        
        # 3. 가상의 사람 경계 상자 그리기 
        frame = draw_person_box(frame, person_box)
        
        # 4. 추천 크롭 가이드 그리기 (상반신/전신 안내)
        frame = draw_crop_guide(frame, recommended_crop, person_box)
        
        # 5. AI 가이드 피드백 표시
        frame = draw_ai_guidance(frame, target_x, target_y, score)
        
        # 화면에 결과 표시
        cv2.imshow('AI Composition Guide (Press Q to quit)', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("--- 프로그램 종료 ---")

if __name__ == "__main__":
    run_photo_guide()