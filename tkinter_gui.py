import tkinter as tk
from tkinter import filedialog
from tkinter import ttk
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

WASTE_INFO = {
    "cardboard": {
        "name": "Картон",
        "bin": "Бак для бумаги/картона",
        "tips": [
            "Расправьте и сложите коробки, чтобы сэкономить место",
            "Уберите скотч, плёнку и пенопласт",
            "Намокший или жирный картон в переработку не идёт",
        ],
    },
    "glass": {
        "name": "Стекло",
        "bin": "Бак для стекла",
        "tips": [
            "Сполосните банку или бутылку от остатков",
            "Снимите крышки и металлические кольца",
            "Не выбрасывайте битое стекло и зеркала в общий стеклобак",
        ],
    },
    "metal": {
        "name": "Металл",
        "bin": "Бак для металла",
        "tips": [
            "Сполосните консервные и алюминиевые банки",
            "Сомните банку, чтобы уменьшить объём",
            "Аэрозольные баллончики сдавайте пустыми",
        ],
    },
    "paper": {
        "name": "Бумага",
        "bin": "Бак для бумаги/картона",
        "tips": [
            "Уберите скрепки, файлы и пластиковые обложки",
            "Грязная и ламинированная бумага не перерабатывается",
            "Чеки (термобумага) идут в общий мусор",
        ],
    },
    "plastic": {
        "name": "Пластик",
        "bin": "Бак для пластика",
        "tips": [
            "Проверьте маркировку (1 PET, 2 HDPE — берут чаще всего)",
            "Сполосните и сомните бутылку, крышку закрутите обратно",
            "Пакеты и плёнку сдавайте отдельно в спецбоксы",
        ],
    },
    "trash": {
        "name": "Прочий (несортируемый) мусор",
        "bin": "Бак для смешанных отходов",
        "tips": [
            "Этот тип отходов не подлежит переработке",
            "Выбрасывайте в общий контейнер",
            "Подумайте, можно ли заменить такие вещи многоразовыми",
        ],
    },
}


class GarbageSortApp:
    def __init__(self, root):
        self.root = root
        root.title("♻ Экспертная система сортировки мусора")
        root.geometry("760x720")
        root.minsize(640, 560)
        root.resizable(True, True)

        self.current_path = None
        self.photo = None

        self.load_model()
        self.setup_ui()

    def load_model(self):
        try:
            self.model = tf.keras.models.load_model("garbage_model.keras", compile=False)
            with open("class_names.txt", "r", encoding="utf-8") as f:
                self.class_names = [line.strip() for line in f if line.strip()]
            self.model_loaded = True
            self.num_classes = len(self.class_names)
            print(f"Модель загружена. Классов: {self.num_classes}")
        except Exception as e:
            self.model = None
            self.class_names = []
            self.model_loaded = False
            print(f"Ошибка загрузки модели: {e}")

    def setup_ui(self):
        main = ttk.Frame(self.root, padding=15)
        main.pack(fill=tk.BOTH, expand=True)

        title = ttk.Label(main, text="♻ Экспертная система сортировки мусора",
                          font=("Helvetica", 18, "bold"))
        title.pack(pady=(0, 4))

        subtitle = ttk.Label(main, text="Загрузите фотографию отхода для определения типа и бака",
                             font=("Helvetica", 11))
        subtitle.pack(pady=(0, 4))

        if self.model_loaded:
            status_text = f"✅ Модель загружена | {self.num_classes} классов"
        else:
            status_text = "❌ Модель не загружена. Запустите: python tray.py"
        self.status_label = ttk.Label(main, text=status_text, font=("Helvetica", 10))
        self.status_label.pack(pady=(0, 10))

        btn_frame = ttk.Frame(main)
        btn_frame.pack(pady=(0, 10))

        self.btn_load = ttk.Button(btn_frame, text="📁 Загрузить изображение",
                                   command=self.load_image)
        self.btn_load.pack(side=tk.LEFT, padx=5)

        self.btn_diagnose = ttk.Button(btn_frame, text="🔍 Определить тип",
                                       command=self.classify, state=tk.DISABLED)
        self.btn_diagnose.pack(side=tk.LEFT, padx=5)

        self.btn_clear = ttk.Button(btn_frame, text="🗑 Очистить",
                                    command=self.clear_image, state=tk.DISABLED)
        self.btn_clear.pack(side=tk.LEFT, padx=5)

        image_frame = ttk.LabelFrame(main, text=" Загруженное изображение ", padding=10)
        image_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        self.image_label = ttk.Label(image_frame, text="🖼 Изображение не выбрано",
                                     anchor="center", font=("Helvetica", 13))
        self.image_label.pack(fill=tk.BOTH, expand=True)

        result_frame = ttk.LabelFrame(main, text=" Результат классификации ", padding=10)
        result_frame.pack(fill=tk.BOTH, expand=True)

        text_frame = ttk.Frame(result_frame)
        text_frame.pack(fill=tk.BOTH, expand=True)

        self.result_text = tk.Text(text_frame, font=("Menlo", 11), wrap=tk.WORD,
                                   height=9, bg="#ffffff", fg="#222222",
                                   relief=tk.SUNKEN, borderwidth=1,
                                   highlightthickness=0)
        self.result_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(text_frame, command=self.result_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_text.config(yscrollcommand=scrollbar.set)

        self.progress = ttk.Progressbar(main, mode="indeterminate", length=400)

        self.result_text.insert(tk.END,
                                "Добро пожаловать!\n\n"
                                "1. Нажмите 'Загрузить изображение'\n"
                                "2. Выберите фото отхода\n"
                                "3. Нажмите 'Определить тип'")

    def load_image(self):
        path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return
        try:
            self.current_path = path
            img = Image.open(path).convert("RGB")
            img_display = img.copy()
            img_display.thumbnail((280, 280), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(img_display)
            self.image_label.config(image=self.photo, text="")

            self.btn_diagnose.config(state=tk.NORMAL)
            self.btn_clear.config(state=tk.NORMAL)

            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, "✅ Изображение загружено!\n\nНажмите 'Определить тип' для анализа.")
        except Exception as e:
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, f"❌ Не удалось открыть изображение:\n\n{e}")

    def clear_image(self):
        self.current_path = None
        self.photo = None
        self.image_label.config(image="", text="🖼 Изображение не выбрано")
        self.btn_diagnose.config(state=tk.DISABLED)
        self.btn_clear.config(state=tk.DISABLED)
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "Ожидание загрузки изображения...")

    def classify(self):
        if not self.model_loaded:
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, "❌ Модель не загружена.\n\nСначала запустите обучение:\npython tray.py")
            return
        if not self.current_path:
            return
        try:
            self.progress.pack(pady=10)
            self.progress.start()
            self.root.update()

            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, "🔬 Анализ изображения...\n")
            self.root.update()

            img = Image.open(self.current_path).convert("RGB").resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            predictions = self.model.predict(img_array)
            predicted_class = int(np.argmax(predictions[0]))
            confidence = float(predictions[0][predicted_class]) * 100

            raw_name = self.class_names[predicted_class]
            info = WASTE_INFO.get(raw_name.lower())
            if info:
                waste_name = info["name"]
                bin_text = info["bin"]
                tips = info["tips"]
            else:
                waste_name = raw_name.replace("_", " ")
                bin_text = "Уточните по местным правилам сортировки"
                tips = ["Сверьтесь с правилами раздельного сбора в вашем городе"]

            self.progress.stop()
            self.progress.pack_forget()

            conf_line = ("⚠ Низкая уверенность — попробуйте другое фото"
                         if confidence < 70 else "✅ Высокая уверенность")

            result = (
                "===== РЕЗУЛЬТАТ КЛАССИФИКАЦИИ =====\n\n"
                f"♻ Тип отхода:   {waste_name}\n"
                f"🗑 Куда выбросить:   {bin_text}\n"
                f"📊 Уверенность:   {confidence:.2f}%\n"
                f"   {conf_line}\n\n"
                "Рекомендации:\n"
            )
            for tip in tips:
                result += f"  • {tip}\n"

            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, result)

            top_idx = np.argsort(predictions[0])[::-1][:3]
            self.result_text.insert(tk.END, "\nВероятности (топ-3):\n")
            for i in top_idx:
                name_i = self.class_names[i]
                info_i = WASTE_INFO.get(name_i.lower())
                disp = info_i["name"] if info_i else name_i
                self.result_text.insert(tk.END, f"  {disp}: {predictions[0][i] * 100:.1f}%\n")

        except Exception as e:
            self.progress.stop()
            self.progress.pack_forget()
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, f"❌ Ошибка:\n\n{e}")


def _force_redraw(root):
    root.update_idletasks()
    w, h = root.winfo_width(), root.winfo_height()
    root.geometry(f"{w + 1}x{h + 1}")
    root.geometry(f"{w}x{h}")
    root.update()


def main():
    print(">>> Запуск GUI (ttk-версия, светлая тема) <<<")
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass
    app = GarbageSortApp(root)
    root.lift()
    root.after(100, lambda: _force_redraw(root))
    root.mainloop()


if __name__ == "__main__":
    main()
