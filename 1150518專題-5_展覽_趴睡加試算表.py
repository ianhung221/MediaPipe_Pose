import cv2
import mediapipe as mp
import time
import numpy as np
import threading
import winsound
import math
import gspread
from oauth2client.service_account import ServiceAccountCredentials
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Google 試算表設定 ---
def upload_to_google_sheets(summary_data):
    try:
        scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
        creds = ServiceAccountCredentials.from_json_keyfile_name("credentials.json", scope)
        client = gspread.authorize(creds)
        sheet = client.open("Posture_Data").sheet1
        
        if not sheet.get_all_values():
            sheet.append_row(["紀錄時間", "總使用時間(秒)", "良好時間(秒)", "低頭次數", "手撐頭次數", "趴下次數"])
            
        sheet.append_row(summary_data)
        print("📊 [雲端成功] 數據已成功上傳至 Google 試算表！")
    except Exception as e:
        print(f"❌ [雲端失敗] 無法上傳資料: {e}")

# --- 設定區 ---
model_path = 'pose_landmarker_heavy.task' 
THRESHOLD_RATIO = 0.45    
WARNING_SEC = 3.0         
bad_start_time = None     
last_sound_time = 0       

# --- 專題統計變數 ---
start_system_time = time.time()  
total_good_duration = 0          
count_low_head = 0               
count_hand_on_face = 0           
count_slumping = 0               

# --- 狀態記憶與平滑緩衝區 ---
has_counted_this_event = False
last_good_time_stamp = time.time()
last_stable_event_type = "GOOD"  # 記錄上一次「穩定公佈」的狀態

# 【優化】核心時序平滑防抖佇列：緩衝最近 15 幀的判定，進行多數決投票
event_history = deque(maxlen=15) 

# --- 消失軌跡演算法變數 ---
last_known_y = 0.5        
missing_start_time = None 

# --- 座標平滑化變數 ---
is_calibrating = False    
calibration_data = []     
CALIBRATION_LIMIT = 45    

tracked_points = [0, 7, 8, 11, 12, 15, 16]
pos_history = {i: deque(maxlen=20) for i in tracked_points}

def play_warning_sound():
    winsound.Beep(1000, 300)

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.PoseLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

with vision.PoseLandmarker.create_from_options(options) as detector:
    print("✅ 終極防抖與狀態鏈優化版啟動！按 's' 校正，按 'q' 結束並上傳。")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp = int(time.time() * 1000)

        result = detector.detect_for_video(mp_image, timestamp)

        # 這一幀的臨時判定結果
        raw_frame_event = "GOOD" 

        # ==========================================================
        # 情況 A：鏡頭看得到人
        # ==========================================================
        if result.pose_landmarks:
            missing_start_time = None 
            landmarks = result.pose_landmarks[0]
            
            smoothed_pts = {}
            for i in tracked_points:
                pos_history[i].append((landmarks[i].x, landmarks[i].y))
                avg_x = sum(p[0] for p in pos_history[i]) / len(pos_history[i])
                avg_y = sum(p[1] for p in pos_history[i]) / len(pos_history[i])
                smoothed_pts[i] = (avg_x, avg_y)

            last_known_y = (smoothed_pts[0][1] + smoothed_pts[11][1] + smoothed_pts[12][1]) / 3

            ear_y = (smoothed_pts[7][1] + smoothed_pts[8][1]) / 2
            shoul_y = (smoothed_pts[11][1] + smoothed_pts[12][1]) / 2
            dist_v = shoul_y - ear_y
            s11, s12 = smoothed_pts[11], smoothed_pts[12]
            shoulder_w = math.sqrt((s11[0]-s12[0])**2 + (s11[1]-s12[1])**2)
            current_ratio = dist_v / shoulder_w if shoulder_w != 0 else 0
            
            dist_l_hand_ear = math.sqrt((smoothed_pts[15][0]-smoothed_pts[7][0])**2 + (smoothed_pts[15][1]-smoothed_pts[7][1])**2)
            dist_r_hand_ear = math.sqrt((smoothed_pts[16][0]-smoothed_pts[8][0])**2 + (smoothed_pts[16][1]-smoothed_pts[8][1])**2)
            ear_diff_y = abs(smoothed_pts[7][1] - smoothed_pts[8][1])
            head_tilt_ratio = ear_diff_y / shoulder_w if shoulder_w != 0 else 0
            face_visible_avg = (landmarks[0].visibility + landmarks[7].visibility + landmarks[8].visibility) / 3

            if is_calibrating:
                calibration_data.append(current_ratio)
                raw_frame_event = "CALIBRATING"
                if len(calibration_data) >= CALIBRATION_LIMIT:
                    THRESHOLD_RATIO = (sum(calibration_data) / len(calibration_data)) * 0.90 
                    is_calibrating = False
            else:
                # 🛠️【優化邏輯門閾與優先級】破解手撐頭被誤判成趴著的問題
                is_face_occluded = (face_visible_avg < 0.45)
                is_hand_on_face = (dist_l_hand_ear < shoulder_w * 0.32 or dist_r_hand_ear < shoulder_w * 0.32) or (head_tilt_ratio > 0.12)
                is_ratio_collapsed = (current_ratio < THRESHOLD_RATIO * 0.52)

                if is_face_occluded:
                    raw_frame_event = "SLUMPING"
                elif is_hand_on_face:
                    # 關鍵：即使耳肩比降低，只要頭部大歪斜且點看得到，優先歸類為手撐頭！
                    raw_frame_event = "HAND_ON_FACE"
                elif is_ratio_collapsed:
                    raw_frame_event = "SLUMPING"
                elif current_ratio < THRESHOLD_RATIO:
                    raw_frame_event = "LOW_HEAD"
                else:
                    raw_frame_event = "GOOD"

            for i in tracked_points:
                px, py = int(smoothed_pts[i][0] * w), int(smoothed_pts[i][1] * h)
                cv2.circle(frame, (px, py), 6, (0, 255, 0), -1)
            cv2.line(frame, (int(s11[0]*w), int(s11[1]*h)), (int(s12[0]*w), int(s12[1]*h)), (255, 0, 0), 2)

        # ==========================================================
        # 情況 B：鏡頭完全看不到人 (人移到外面去了)
        # ==========================================================
        else:
            if missing_start_time is None:
                missing_start_time = time.time()
            
            # 如果消失前人的位置偏低 (往下沉)，臨時判定為趴下，否則判定為離席
            if last_known_y > 0.62:
                raw_frame_event = "SLUMPING"
            else:
                raw_frame_event = "LEFT_SEAT"

        # ==========================================================
        # ⚖️ 時序平滑核心：多數決投票 (解決跳來跳去的問題)
        # ==========================================================
        event_history.append(raw_frame_event)
        # 找出過去 15 幀內出現次數最多的狀態作為「穩定當前狀態」
        current_event_type = max(set(event_history), key=event_history.count)

        # ==========================================================
        # ⏱️ 跨狀態鏈計數核心 (解決壞姿勢切換漏算的問題)
        # ==========================================================
        state_msg = "Posture: Good"
        state_color = (0, 255, 0)
        is_bad_posture = current_event_type in ["LOW_HEAD", "HAND_ON_FACE", "SLUMPING"]

        if current_event_type == "CALIBRATING":
            state_msg = f"CALIBRATING: {len(calibration_data)}/{CALIBRATION_LIMIT}"
            state_color = (0, 255, 255)
        elif current_event_type == "LEFT_SEAT":
            state_msg = "Status: User Left Seat"
            state_color = (128, 128, 128)

        if is_bad_posture:
            if current_event_type == "LOW_HEAD": state_msg, state_color = "WARNING: LOW HEAD!", (0, 165, 255)
            elif current_event_type == "HAND_ON_FACE": state_msg, state_color = "WARNING: HAND ON FACE!", (0, 165, 255)
            elif current_event_type == "SLUMPING": state_msg, state_color = "WARNING: SLUMPING!", (0, 0, 255)

            # 🛠️【核心修正】如果從「錯誤姿勢 A」切換到「錯誤姿勢 B」
            if current_event_type != last_stable_event_type and last_stable_event_type in ["LOW_HEAD", "HAND_ON_FACE", "SLUMPING", "GOOD", "LEFT_SEAT"]:
                bad_start_time = time.time()       # 替新姿勢重新開始計時 3 秒
                has_counted_this_event = False     # 解開計數鎖，讓新姿勢可以被記錄

            if bad_start_time is None:
                bad_start_time = time.time()
            elapsed_bad = time.time() - bad_start_time
            
            if elapsed_bad > WARNING_SEC:
                if not has_counted_this_event:
                    if current_event_type == "LOW_HEAD": count_low_head += 1
                    elif current_event_type == "HAND_ON_FACE": count_hand_on_face += 1
                    elif current_event_type == "SLUMPING": count_slumping += 1
                    has_counted_this_event = True 
                
                current_time = time.time()
                if current_time - last_sound_time > 2.0:
                    threading.Thread(target=play_warning_sound, daemon=True).start()
                    last_sound_time = current_time
            else:
                state_msg = f"{state_msg} ({elapsed_bad:.1f}s)"
        else:
            # 回到良好或離席狀態
            bad_start_time = None
            has_counted_this_event = False
            if current_event_type == "GOOD":
                now = time.time()
                total_good_duration += (now - last_good_time_stamp)
                last_good_time_stamp = now
            else:
                last_good_time_stamp = time.time()

        # 更新歷史狀態紀錄
        last_stable_event_type = current_event_type

        # UI 呈現
        cv2.putText(frame, state_msg, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, state_color, 2)
        cv2.putText(frame, f"Good Time: {int(total_good_duration)}s | Low: {count_low_head} | Hand: {count_hand_on_face} | Slump: {count_slumping}", 
                    (30, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Posture AI Intelligence System', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            is_calibrating = True
            calibration_data = []

cap.release()
cv2.destroyAllWindows()

# ==========================================================
# 📊 程式結束：一次性打包上傳雲端
# ==========================================================
total_session_time = int(time.time() - start_system_time)
current_date_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

final_report = [
    current_date_str,
    total_session_time,
    int(total_good_duration),
    count_low_head,
    count_hand_on_face,
    count_slumping
]

print("\n=== 📄 本次坐姿檢測總結報告 ===")
print(f"🛑 累積低頭次數: {final_report[3]} 次")
print(f"🛑 累積手撐頭次數: {final_report[4]} 次")
print(f"🛑 累積趴下總次數: {final_report[5]} 次")
print("================================\n")

print("正在將報告同步至雲端...")
upload_to_google_sheets(final_report)