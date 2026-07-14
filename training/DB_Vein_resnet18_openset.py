# ============================================================
# DB_Vein_resnet18_openset.py
# NIR 단일 모달 ResNet18 — Open-set (Subject-disjoint) 평가
#
# [기존 대비 변경사항]
# - 분할: 세션 단위(7:2:1) → 사람 단위(Subject-disjoint)
#   test  : 전체 person의 15% 완전 분리 (학습에 없던 미등록자)
#   train : 나머지 person의 이미지 85%
#   val   : 나머지 person의 이미지 15% (같은 사람, 다른 이미지)
# - identity: person_plus_hand 유지 (196클래스)
# - 모델·학습·평가 코드는 기존과 동일
# ============================================================

# %% 셀 1: 패키지
# pip install scikit-learn matplotlib pandas pillow tqdm torch torchvision

# %% 셀 2: Import + 설정
from pathlib import Path
import os, re, json, random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.metrics import accuracy_score, roc_curve, auc

# ============================================================
# [수정 필요] 경로
# ============================================================
ROOT = Path(os.environ.get("DESIGN_DATA_ROOT", "./data/22615042"))
# ============================================================

EXP_NAME   = "DB_Vein_resnet18_openset"
IMG_SIZE   = 160
BATCH_SIZE = 32
LR         = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS     = 500
PATIENCE   = 50
USE_IMAGENET = False
NUM_WORKERS = 0

# ── Open-set 분할 비율 ──
TEST_PERSON_RATIO = 0.15   # 전체 person의 15% → test 완전 분리
VAL_IMAGE_RATIO   = 0.15   # 나머지 person 이미지의 15% → val

# identity 정의: person + hand (VL/VR) → 196 클래스
IDENTITY_MODE = "person_plus_hand"

RANDOM_SEED = 42

EXP_ROOT  = ROOT / EXP_NAME
CKPT_DIR  = EXP_ROOT / "checkpoints"
FIG_DIR   = EXP_ROOT / "figures"
EMB_DIR   = EXP_ROOT / "embeddings"
for d in [CKPT_DIR, FIG_DIR, EMB_DIR]: d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", DEVICE)
print("EXP_ROOT:", EXP_ROOT)

# %% 셀 3: 재현성
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(RANDOM_SEED)

# %% 셀 4: 데이터 로딩 + Open-set 분할
EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
# 파일명 예시: 001O_VL09_roi.png
FNAME_RE = re.compile(
    r"^(?P<person>\d+[Oo0])_(?P<hand>V[LR])(?P<sess>\d{2})_roi$",
    re.IGNORECASE
)

def list_images(root: Path):
    return sorted([p for p in root.rglob("*") if p.suffix.lower() in EXTS])

def resolve_final_dir(root: Path) -> Path:
    candidates = []
    for p in root.rglob("final"):
        if p.is_dir():
            n = len(list_images(p))
            if n > 0:
                candidates.append((p, n))
    if not candidates:
        raise FileNotFoundError("이미지가 있는 final 폴더를 찾지 못했습니다.")
    candidates.sort(key=lambda x: x[1], reverse=True)
    print("사용 final 폴더:", candidates[0][0], f"({candidates[0][1]}장)")
    return candidates[0][0]

def parse_meta(path: Path):
    stem = path.stem
    m    = FNAME_RE.match(stem)
    if not m:
        return {"path": str(path), "valid": False,
                "person_id": None, "hand_id": None, "identity": None}

    person = m.group("person").upper().replace("0", "O") \
             if m.group("person")[-1] in "0O" else m.group("person").upper()
    hand   = m.group("hand").upper()
    identity = f"{person}_{hand}" if IDENTITY_MODE == "person_plus_hand" else person

    return {
        "path":      str(path),
        "filename":  path.name,
        "stem":      stem,
        "person_id": person,          # ← 사람 ID (split에 사용)
        "hand_id":   hand,
        "identity":  identity,        # ← 클래스 레이블
        "valid":     True,
    }

FINAL_DIR = resolve_final_dir(ROOT)
files     = list_images(FINAL_DIR)
print("총 이미지 수:", len(files))

rows = [parse_meta(p) for p in files]
df   = pd.DataFrame(rows)
df   = df[df["valid"] == True].copy().reset_index(drop=True)

# ──────────────────────────────────────────────────────────
# Open-set 분할 (사람 단위)
# ──────────────────────────────────────────────────────────
all_persons = sorted(df["person_id"].unique())
rng         = random.Random(RANDOM_SEED)
persons_shuffled = all_persons[:]
rng.shuffle(persons_shuffled)

n_test      = max(1, int(len(persons_shuffled) * TEST_PERSON_RATIO))
test_persons  = set(persons_shuffled[:n_test])
tv_persons    = set(persons_shuffled[n_test:])

print(f"\n전체 person 수 : {len(all_persons)}")
print(f"test person   : {n_test}명 (완전 분리)")
print(f"train+val     : {len(tv_persons)}명")

# test: test_persons의 모든 이미지
test_df  = df[df["person_id"].isin(test_persons)].copy()

# train+val: tv_persons 이미지를 이미지 단위로 섞어서 85/15 분리
tv_df    = df[df["person_id"].isin(tv_persons)].copy()
tv_idx   = tv_df.index.tolist()
rng2     = random.Random(RANDOM_SEED + 1)
rng2.shuffle(tv_idx)

n_val    = int(len(tv_idx) * VAL_IMAGE_RATIO)
val_idx  = tv_idx[:n_val]
train_idx = tv_idx[n_val:]

val_df   = df.loc[val_idx].copy().reset_index(drop=True)
train_df = df.loc[train_idx].copy().reset_index(drop=True)
test_df  = test_df.reset_index(drop=True)

# ── 클래스 매핑 (train+val persons만 → ArcFace/CE 학습용) ──
id_list  = sorted(tv_df["identity"].unique())
id2label = {k: i for i, k in enumerate(id_list)}
label2id = {i: k for k, i in id2label.items()}
num_classes = len(id_list)

train_df["label"] = train_df["identity"].map(id2label)
val_df["label"]   = val_df["identity"].map(id2label)
# test_df는 label 없음 (cosine similarity로 평가)

print(f"\nTrain : {len(train_df):5d}장 / {len(tv_persons)}명")
print(f"Val   : {len(val_df):5d}장 / {len(tv_persons)}명 (같은 사람, 다른 이미지)")
print(f"Test  : {len(test_df):5d}장 / {n_test}명 (학습에 없던 미등록자)")
print(f"ArcFace/CE 클래스 수: {num_classes}")

# ── val이 train과 같은 사람인지 검증 ──
assert not set(train_df["person_id"]) & test_persons, "train에 test person 존재!"
assert not set(val_df["person_id"])   & test_persons, "val에 test person 존재!"
print("\n분할 검증 통과: test person이 train/val에 없음")

# %% 셀 5: Dataset + DataLoader
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.97, 1.03)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

class VeinDataset(Dataset):
    def __init__(self, frame, transform=None, has_label=True):
        self.frame     = frame.reset_index(drop=True)
        self.transform = transform
        self.has_label = has_label

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row   = self.frame.iloc[idx]
        img   = Image.open(row["path"]).convert("L")
        if self.transform:
            img = self.transform(img)
        label = int(row["label"]) if self.has_label else -1
        return img, label, row["path"]

train_ds = VeinDataset(train_df, train_tf, has_label=True)
val_ds   = VeinDataset(val_df,   eval_tf,  has_label=True)
# test는 identity 기준 label로 만들어 Rank-k/EER 계산에 사용
test_id_list   = sorted(test_df["identity"].unique())
test_id2label  = {k: i for i, k in enumerate(test_id_list)}
test_df["test_label"] = test_df["identity"].map(test_id2label)
test_ds  = VeinDataset(
    test_df.rename(columns={"test_label": "label"}),
    eval_tf, has_label=True
)

train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)
val_loader   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
print(f"Train batches: {len(train_loader)} | Val: {len(val_loader)} | Test: {len(test_loader)}")

# %% 셀 6: 모델 정의
class ResNet18Gray(nn.Module):
    def __init__(self, num_classes, use_imagenet=False):
        super().__init__()
        if use_imagenet:
            try:
                base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                old_w = base.conv1.weight.data
                base.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
                base.conv1.weight.data = old_w.mean(dim=1, keepdim=True)
            except:
                base = models.resnet18(weights=None)
                base.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        else:
            base = models.resnet18(weights=None)
            base.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)

        base.fc = nn.Identity()
        self.backbone   = base
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.classifier(self.backbone(x))

    def get_embedding(self, x):
        return self.backbone(x)


model     = ResNet18Gray(num_classes, use_imagenet=USE_IMAGENET).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor=0.5, patience=2)
print("num_classes:", num_classes)

# %% 셀 7: 학습 함수
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    loss_sum, y_true, y_pred = 0.0, [], []
    for imgs, labels, _ in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward(); optimizer.step()
        loss_sum += loss.item() * imgs.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())
    n = max(1, len(loader.dataset))
    return loss_sum / n, accuracy_score(y_true, y_pred)

@torch.no_grad()
def evaluate_cls(model, loader, criterion):
    model.eval()
    loss_sum, y_true, y_pred = 0.0, [], []
    for imgs, labels, _ in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss_sum += loss.item() * imgs.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())
    n = max(1, len(loader.dataset))
    return loss_sum / n, accuracy_score(y_true, y_pred)

# %% 셀 8: 학습
history   = {"train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[]}
best_val_acc, best_val_loss, best_epoch = -1.0, 1e18, -1
best_path = CKPT_DIR / "best_resnet18_openset.pt"
pat_cnt   = 0

print("=" * 60)
print("학습 시작  [Open-set / Subject-disjoint]")
print("=" * 60)

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
    va_loss, va_acc = evaluate_cls(model, val_loader, criterion)
    scheduler.step(va_loss)

    history["train_loss"].append(tr_loss); history["train_acc"].append(tr_acc)
    history["val_loss"].append(va_loss);   history["val_acc"].append(va_acc)

    improved = (va_acc > best_val_acc) or (va_acc == best_val_acc and va_loss < best_val_loss)
    tag = ""
    if improved:
        best_val_acc, best_val_loss, best_epoch = va_acc, va_loss, epoch
        torch.save({"model_state_dict": model.state_dict(),
                    "id2label": label2id, "label2id": id2label,
                    "history": history}, best_path)
        pat_cnt = 0; tag = " ← Best"
    else:
        pat_cnt += 1
        if pat_cnt >= PATIENCE:
            print(f"Early stopping (epoch {epoch})"); break

    print(f"[{epoch:03d}/{EPOCHS}] "
          f"train {tr_loss:.4f}/{tr_acc:.4f} | "
          f"val {va_loss:.4f}/{va_acc:.4f}{tag}")

print(f"\nBest epoch: {best_epoch} / val_acc: {best_val_acc:.4f}")

# %% 셀 9: 임베딩 추출
ckpt = torch.load(best_path, map_location=DEVICE)
model.load_state_dict(ckpt["model_state_dict"])

@torch.no_grad()
def extract_embeddings(model, loader):
    model.eval()
    feats, labs = [], []
    for imgs, labels, _ in tqdm(loader, desc="Embedding", leave=False):
        f = model.get_embedding(imgs.to(DEVICE)).cpu()
        feats.append(f); labs.extend(labels.tolist())
    return torch.cat(feats).numpy(), np.array(labs)

def l2_norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

train_emb, train_lab = extract_embeddings(model, train_loader)
val_emb,   val_lab   = extract_embeddings(model, val_loader)
test_emb,  test_lab  = extract_embeddings(model, test_loader)

print(f"train_emb: {train_emb.shape} | val_emb: {val_emb.shape} | test_emb: {test_emb.shape}")

# %% 셀 10: EER / AUC 계산 (Open-set: test 사람은 학습 때 없던 사람)
def compute_eer_auc_all_pairs(emb, labs):
    """
    test set 내 모든 페어 cosine similarity → EER/AUC
    (train gallery 불필요 — test person은 학습에 없던 사람)
    """
    emb  = l2_norm(emb)
    n    = len(emb)
    labs = np.array(labs)
    sc, pl = [], []
    for i in range(n):
        for j in range(i+1, n):
            sc.append(float(emb[i] @ emb[j]))
            pl.append(1 if labs[i] == labs[j] else 0)
    sc, pl = np.array(sc), np.array(pl)
    fpr, tpr, _ = roc_curve(pl, sc)
    fnr = 1 - tpr
    idx = np.argmin(np.abs(fpr - fnr))
    eer = float((fpr[idx] + fnr[idx]) / 2)
    return eer, float(auc(fpr, tpr)), fpr, tpr

# Rank-k 계산
def compute_rank_k(emb, labs, k_list=(1, 3, 5)):
    emb  = l2_norm(emb)
    labs = np.array(labs)
    uniq = np.unique(labs)
    g_emb, g_lab, p_emb, p_lab = [], [], [], []
    for l in uniq:
        idx = np.where(labs == l)[0]
        g_emb.append(emb[idx[0]]); g_lab.append(l)
        for i in idx[1:]: p_emb.append(emb[i]); p_lab.append(l)
    G  = np.stack(g_emb); P = np.stack(p_emb)
    gl = np.array(g_lab);  pl = np.array(p_lab)
    sim = P @ G.T
    res = {}
    for k in k_list:
        top = np.argsort(-sim, axis=1)[:, :k]
        res[f"Rank-{k}"] = float(np.any(gl[top] == pl[:,None], axis=1).mean())
    return res

print("EER/AUC 계산 중...")
eer, auc_v, fpr, tpr = compute_eer_auc_all_pairs(test_emb, test_lab)
rank_res              = compute_rank_k(test_emb, test_lab)

print("\n" + "=" * 45)
print("  최종 테스트 성능 (Open-set / Subject-disjoint)")
print("=" * 45)
print(f"  EER    : {eer*100:.4f}%")
print(f"  AUC    : {auc_v:.5f}")
for k, v in rank_res.items():
    print(f"  {k}  : {v:.4f}")
print("=" * 45)

# %% 셀 11: 시각화 + 저장
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
ran = range(1, len(history["train_loss"])+1)

axes[0].plot(ran, history["train_loss"], label="Train")
axes[0].plot(ran, history["val_loss"],   label="Val")
axes[0].set_title("Loss Curve"); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(ran, [v*100 for v in history["train_acc"]], label="Train")
axes[1].plot(ran, [v*100 for v in history["val_acc"]],   label="Val")
axes[1].set_title("Accuracy (%)"); axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(fpr, tpr, label=f"AUC={auc_v:.5f}")
axes[2].plot([0,1],[0,1],"k--",alpha=0.4)
axes[2].set_title("Test ROC Curve (Open-set)"); axes[2].legend(); axes[2].grid(alpha=0.3)

plt.suptitle(f"NIR Open-set | EER={eer*100:.4f}% | AUC={auc_v:.5f}")
plt.tight_layout()
plt.savefig(FIG_DIR / "results_openset.png", dpi=150)
plt.show()

import json
results = {"EER(%)": f"{eer*100:.4f}", "AUC": f"{auc_v:.5f}"}
results.update({k: f"{v:.4f}" for k,v in rank_res.items()})
results["분할방식"] = "Subject-disjoint Open-set"
results["test_persons"] = n_test
results["total_persons"] = len(all_persons)
with open(EXP_ROOT/"results_openset.json","w",encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n결과 저장 → {EXP_ROOT}")
