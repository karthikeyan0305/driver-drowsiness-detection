from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Fixed order everywhere (training, app, notebook). Do not change after training.
CLASS_NAMES = ["Closed", "Open", "no_yawn", "yawn"]
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
DRIVE_FILE_ID = "1Rj0EYgDy0sy7jc7-KXvQiHwpqA0Dzj__"
DRIVE_URL = f"https://drive.google.com/file/d/{DRIVE_FILE_ID}/view?usp=sharing"

FATIGUE_LEVELS = {
    0: "Alert",
    1: "Mild Fatigue",
    2: "Severe Fatigue",
}
