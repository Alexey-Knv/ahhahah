import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from PIL import Image
import gradio as gr

WASTE_INFO = {
    "cardboard": {
        "name": "Картон",
        "bin": "🟡 Бак для бумаги/картона",
        "tips": [
            "Расправьте и сложите коробки, чтобы сэкономить место",
            "Уберите скотч, плёнку и пенопласт",
            "Намокший или жирный картон в переработку не идёт",
        ],
    },
    "glass": {
        "name": "Стекло",
        "bin": "🟢 Бак для стекла",
        "tips": [
            "Сполосните банку или бутылку от остатков",
            "Снимите крышки и металлические кольца",
            "Не выбрасывайте битое стекло и зеркала в общий стеклобак",
        ],
    },
    "metal": {
        "name": "Металл",
        "bin": "⚪ Бак для металла",
        "tips": [
            "Сполосните консервные и алюминиевые банки",
            "Сомните банку, чтобы уменьшить объём",
            "Аэрозольные баллончики сдавайте пустыми",
        ],
    },
    "paper": {
        "name": "Бумага",
        "bin": "🟡 Бак для бумаги/картона",
        "tips": [
            "Уберите скрепки, файлы и пластиковые обложки",
            "Грязная и ламинированная бумага не перерабатывается",
            "Чеки (термобумага) идут в общий мусор",
        ],
    },
    "plastic": {
        "name": "Пластик",
        "bin": "🔵 Бак для пластика",
        "tips": [
            "Проверьте маркировку (1 PET, 2 HDPE — берут чаще всего)",
            "Сполосните и сомните бутылку, крышку закрутите обратно",
            "Пакеты и плёнку сдавайте отдельно в спецбоксы",
        ],
    },
    "trash": {
        "name": "Прочий (несортируемый) мусор",
        "bin": "⚫ Бак для смешанных отходов",
        "tips": [
            "Этот тип отходов не подлежит переработке",
            "Выбрасывайте в общий контейнер",
            "Подумайте, можно ли заменить такие вещи многоразовыми",
        ],
    },
}

try:
    model = tf.keras.models.load_model("garbage_model.keras", compile=False)
    with open("class_names.txt", "r", encoding="utf-8") as f:
        CLASS_NAMES = [line.strip() for line in f if line.strip()]
    print(f"Модель загружена. Классов: {len(CLASS_NAMES)}")
except Exception as e:
    model = None
    CLASS_NAMES = []
    print(f"Ошибка загрузки модели: {e}")


def classify(image):
    if model is None:
        return {}, "❌ Модель не загружена. Сначала запустите обучение: `python tray.py`"
    if image is None:
        return {}, "Загрузите изображение и нажмите «Определить тип»."

    img = image.convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(img) / 255.0, axis=0)
    preds = model.predict(arr)[0]

    confidences = {}
    for i, p in enumerate(preds):
        raw = CLASS_NAMES[i]
        ru = WASTE_INFO.get(raw.lower(), {}).get("name", raw)
        confidences[ru] = float(p)

    top = int(np.argmax(preds))
    raw_top = CLASS_NAMES[top]
    conf = float(preds[top]) * 100
    info = WASTE_INFO.get(raw_top.lower())

    if info:
        name, bin_text, tips = info["name"], info["bin"], info["tips"]
    else:
        name, bin_text, tips = raw_top.replace("_", " "), "Уточните по местным правилам", []

    sign = "✅ Высокая уверенность" if conf >= 70 else "⚠️ Низкая уверенность — попробуйте другое фото"
    md = (
        f"## ♻️ {name}\n"
        f"**Куда выбросить:** {bin_text}\n\n"
        f"**Уверенность:** {conf:.2f}%  \n{sign}\n\n"
        "**Рекомендации:**\n"
    )
    for tip in tips:
        md += f"- {tip}\n"
    return confidences, md


with gr.Blocks(title="Сортировка мусора") as demo:
    gr.Markdown(
        "# ♻️ Экспертная система сортировки мусора\n"
        "Загрузите фотографию отхода — нейросеть определит его тип, "
        "нужный бак и даст рекомендации по переработке."
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Фото отхода")
            btn = gr.Button("🔍 Определить тип", variant="primary")
        with gr.Column():
            out_label = gr.Label(num_top_classes=3, label="Вероятные типы")
            out_md = gr.Markdown()

    btn.click(classify, inputs=inp, outputs=[out_label, out_md])

if __name__ == "__main__":
    demo.launch(inbrowser=True)
