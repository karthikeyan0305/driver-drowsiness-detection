# Data

Exact dataset from the project document:
https://drive.google.com/file/d/1Rj0EYgDy0sy7jc7-KXvQiHwpqA0Dzj__/view?usp=sharing

Download `archive (2).zip` (161 MB) and extract so the layout is:

```
data/raw/archive.zip
data/raw/extracted/train/Closed/*.jpg    (726)
data/raw/extracted/train/Open/*.jpg      (726)
data/raw/extracted/train/no_yawn/*.jpg   (725)
data/raw/extracted/train/yawn/*.jpg      (723)
```

The Colab notebook downloads and extracts this automatically with gdown.
Raw images are excluded from the project zip because of size.
`data/processed/split_manifest.csv` lists the exact stratified
70/15/15 train/validation/test assignment (seed 42) used in the reported run,
with the training split balanced to 506 images per class.
If no real dataset is present, the code generates a clearly labelled
synthetic pattern set under `data/synthetic/` for smoke-testing only.
