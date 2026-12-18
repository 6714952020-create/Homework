import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

# โหลดโมเดลจำแนกเมนูอาหาร (101 เมนู)
MODEL_NAME = "nateraw/food"
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)

# ฐานข้อมูลแคลอรี่คร่าว ๆ ต่อ 1 จาน/เสิร์ฟ (kcal)
CALORIE_DB = {
    "pizza": 285,
    "hamburger": 354,
    "sushi": 300,
    "ramen": 436,
    "pad_thai": 375,
    "fried_rice": 333,
    "steak": 679,
    "french_fries": 312,
    "ice_cream": 207,
    "donut": 253,
    "spaghetti_bolognese": 350,
    "spaghetti_carbonara": 420,
    "caesar_salad": 180,
    "cheesecake": 321,
    "chocolate_cake": 371,
    "chicken_wings": 290,
    "tacos": 226,
    "pancakes": 227,
    "waffles": 291,
    "hot_dog": 290,
    "bibimbap": 490,
    "gyoza": 220,
    "miso_soup": 40,
    "omelette": 154,
    "lasagna": 336,
}

# รายชื่อไฟล์รูปภาพที่ต้องการทดสอบ
image_files = ["Food.jpg", "Food1.jpg"]

for image_path in image_files:
    frame = cv2.imread(image_path)

    if frame is None:
        print(f"ไม่พบไฟล์รูปภาพ '{image_path}' ข้ามไปรูปถัดไป...")
        continue

    # แปลงรูปภาพจาก OpenCV (BGR) เป็น RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # เตรียม input และทำการพยากรณ์
    inputs = processor(images=rgb_frame, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    # คำนวณความน่าจะเป็น (Softmax) และหาค่าที่สูงสุด
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
    top_prob, top_idx = torch.max(probs, dim=0)

    label_name = model.config.id2label[top_idx.item()]
    confidence = top_prob.item() * 100

    # ดึงข้อมูลแคลอรี่จาก dictionary
    calories = CALORIE_DB.get(label_name, "N/A")
    food_title = label_name.replace("_", " ").title()

    # สร้างข้อความสำหรับแสดงผลบนภาพ
    text_food = f"Food: {food_title} ({confidence:.1f}%)"
    if isinstance(calories, int):
        text_cal = f"Est. Calories: ~{calories} kcal / serving"
    else:
        text_cal = "Est. Calories: Not in database"

    # วาดพื้นหลังสีดำโปร่งแสงด้านบนเพื่อให้ข้อความอ่านง่าย
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # เขียนข้อความลงบนภาพ
    cv2.putText(frame, text_food, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, text_cal, (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)

    # แสดงผลใน Terminal และหน้าต่างรูปภาพ
    print(f"[{image_path}] -> {text_food} | {text_cal}")
    cv2.imshow(f"Food & Calorie Estimator - {image_path}", frame)

print("กดปุ่มใดก็ได้บนหน้าต่างรูปภาพเพื่อปิดโปรแกรม")
cv2.waitKey(0)
cv2.destroyAllWindows()