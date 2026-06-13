"""Garment segmentation: DeepLabV3-ResNet50 + GrabCut refinement → mask PNG."""
from __future__ import annotations
from pathlib import Path
import cv2, numpy as np, torch
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"
MASKS = ROOT / "masks"

class GarmentSegmenter:
    PERSON_CLASS = 15  # COCO 'person' index in DeepLabV3 voc head
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = DeepLabV3_ResNet50_Weights.DEFAULT
        self.model = deeplabv3_resnet50(weights=weights).to(self.device).eval()
        self.tf = weights.transforms()

    @torch.inference_mode()
    def person_mask(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = self.tf(torch.from_numpy(rgb).permute(2,0,1)).unsqueeze(0).to(self.device)
        out = self.model(x)["out"][0]
        pred = out.argmax(0).byte().cpu().numpy()
        return (pred == self.PERSON_CLASS).astype(np.uint8) * 255

    def refine_grabcut(self, bgr: np.ndarray, coarse: np.ndarray) -> np.ndarray:
        coarse = cv2.resize(coarse, (bgr.shape[1], bgr.shape[0]))
        gc = np.where(coarse > 127, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("uint8")
        bgd, fgd = np.zeros((1,65), np.float64), np.zeros((1,65), np.float64)
        try:
            cv2.grabCut(bgr, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
            mask = np.where((gc==cv2.GC_FGD)|(gc==cv2.GC_PR_FGD), 255, 0).astype("uint8")
        except cv2.error:
            mask = coarse
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def segment(self, image_path: Path) -> np.ndarray:
        bgr = cv2.imread(str(image_path))
        coarse = self.person_mask(bgr)
        return self.refine_grabcut(bgr, coarse)

    def remove_background(self, image_path: Path) -> np.ndarray:
        bgr = cv2.imread(str(image_path))
        mask = self.segment(image_path)
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        bgra[:,:,3] = mask
        return bgra

def main():
    MASKS.mkdir(exist_ok=True)
    seg = GarmentSegmenter()
    for cat in DATA.iterdir():
        if not cat.is_dir() or cat.name == "metadata": continue
        for img in cat.glob("*.jpg"):
            m = seg.segment(img)
            cv2.imwrite(str(MASKS / f"{img.stem}_mask.png"), m)
            print("mask:", img.name)

if __name__ == "__main__":
    main()
