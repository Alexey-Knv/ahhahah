import os
import shutil
import kagglehub

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Garbage")


def find_class_root(base):
    for root, dirs, _ in os.walk(base):
        low = [d.lower() for d in dirs]
        if all(c in low for c in CLASSES):
            return root
    return None


def main():
    print("📥 Скачивание датасета с Kaggle...")
    path = kagglehub.dataset_download("asdasdasasdas/garbage-classification")
    print("✅ Скачано в кэш:", path)

    src_root = find_class_root(path)
    if src_root is None:
        print("❌ Не нашёл папки с классами. Структура архива:")
        for root, dirs, _ in os.walk(path):
            print("  ", root, "->", dirs)
        return

    print("📂 Найдены классы в:", src_root)
    os.makedirs(TARGET, exist_ok=True)

    for d in os.listdir(src_root):
        full = os.path.join(src_root, d)
        if os.path.isdir(full) and d.lower() in CLASSES:
            dst = os.path.join(TARGET, d.lower())
            if os.path.exists(dst):
                shutil.rmtree(dst)
            print(f"   копирую {d} ...")
            shutil.copytree(full, dst)

    print("\n✅ Готово! Данные лежат в:", TARGET)
    print("Теперь запусти: python tray.py")


if __name__ == "__main__":
    main()
