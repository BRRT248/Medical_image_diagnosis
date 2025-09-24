
import argparse, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, auc, precision_recall_curve

def main(artifacts, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    y = np.load(Path(artifacts)/"y_true.npy")
    p = np.load(Path(artifacts)/"y_prob.npy")
    fpr,tpr,_ = roc_curve(y,p); roc_auc = auc(fpr,tpr)
    pr, rc, _ = precision_recall_curve(y,p)
    ap = auc(rc, pr)

    plt.figure(); plt.plot(fpr,tpr,label=f"ROC AUC={roc_auc:.3f}"); plt.plot([0,1],[0,1],'--')
    plt.title("ROC"); plt.legend(); plt.tight_layout(); plt.savefig(outdir/"roc.png"); plt.close()
    plt.figure(); plt.plot(rc,pr,label=f"AP={ap:.3f}")
    plt.title("Precision-Recall"); plt.legend(); plt.tight_layout(); plt.savefig(outdir/"pr.png"); plt.close()

    sal = np.load(Path(artifacts)/"saliency.npy")
    plt.figure()
    for i in range(min(16, sal.shape[0])):
        ax = plt.subplot(4,4,i+1)
        ax.imshow(sal[i], cmap="hot"); ax.axis("off")
    plt.suptitle("Saliency (example test set)")
    plt.tight_layout(); plt.savefig(outdir/"saliency_grid.png"); plt.close()

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--artifacts", type=str, default="artifacts")
    p.add_argument("--outdir", type=str, default="figures")
    a=p.parse_args()
    main(a.artifacts, a.outdir)
