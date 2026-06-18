import torch
import torch.nn as nn
import torchvision.models as models
import pytorch_lightning as pl
from torchmetrics.classification import MultilabelAUROC, MultilabelPrecision, MultilabelRecall
import geoopt
from torchmetrics.classification import MultilabelAccuracy

class HyperbolicChestNet(pl.LightningModule):
    def __init__(self, lr=5e-5, pos_weights=None):
        super().__init__()

        self.save_hyperparameters(ignore=['pos_weights'])

        # -------------------------------
        # 1. Backbone (Euclidean part)
        # -------------------------------
        backbone = models.densenet121(weights='IMAGENET1K_V1')
        self.feature_extractor = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        feature_dim = backbone.classifier.in_features  # 1024

        # -------------------------------
        # 2. Hyperbolic classifier
        # -------------------------------
        self.hyperbolic_layer = nn.Linear(feature_dim + 1, 14)

        # -------------------------------
        # 3. Loss
        # -------------------------------
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

        # -------------------------------
        # 4. Metrics
        # -------------------------------
        self.val_auroc = MultilabelAUROC(num_labels=14, average="macro")
        self.val_precision = MultilabelPrecision(num_labels=14, average="macro")
        self.val_recall = MultilabelRecall(num_labels=14, average="macro")
        self.val_accuracy = MultilabelAccuracy(num_labels=14)

    # -------------------------------
    # Lorentz Mapping Function
    # -------------------------------
    def lorentz_map(self, x):
        t = torch.sqrt(1 + torch.sum(x ** 2, dim=-1, keepdim=True))
        return torch.cat([t, x], dim=-1)

    # -------------------------------
    # Forward Pass
    # -------------------------------
    def forward(self, x):
        # Feature extraction
        x = self.feature_extractor(x)
        x = self.pool(x).squeeze(-1).squeeze(-1)

        # Normalize (IMPORTANT for stability)
        x = x / (torch.norm(x, dim=-1, keepdim=True) + 1e-5)

        # Map to hyperbolic space
        x = self.lorentz_map(x)

        # Classification
        return self.hyperbolic_layer(x)

    # -------------------------------
    # Training Step
    # -------------------------------
    def training_step(self, batch, batch_idx):
        images, labels = batch

        logits = self(images)
        loss = self.criterion(logits, labels.float())

        self.log("train_loss", loss, prog_bar=True)
        return loss

    # -------------------------------
    # Validation Step
    # -------------------------------
    def validation_step(self, batch, batch_idx):
        images, labels = batch

        logits = self(images)
        probs = torch.sigmoid(logits)

        self.val_auroc.update(probs, labels.int())
        self.val_precision.update(probs, labels.int())
        self.val_recall.update(probs, labels.int())
        self.val_accuracy.update(probs, labels.int())

    # -------------------------------
    # Validation Epoch End
    # -------------------------------
    def on_validation_epoch_end(self):
        auc = self.val_auroc.compute()
        precision = self.val_precision.compute()
        recall = self.val_recall.compute()
        accuracy = self.val_accuracy.compute()   # ✅ added

        self.log("val_auroc", auc, prog_bar=True)
        self.log("val_precision", precision)
        self.log("val_recall", recall)
        self.log("val_accuracy", accuracy)       # ✅ added

        self.val_auroc.reset()
        self.val_precision.reset()
        self.val_recall.reset()
        self.val_accuracy.reset()                # ✅ added

    # -------------------------------
    # Optimizer
    # -------------------------------
    def configure_optimizers(self):
        return geoopt.optim.RiemannianAdam(self.parameters(), lr=self.hparams.lr)


# ============================================================
# 📌 FULL EXPLANATION (VERY IMPORTANT FOR YOUR REPORT)
# ============================================================

"""
1. Backbone (DenseNet121):
   - Used as feature extractor (pretrained on ImageNet)
   - Outputs rich 1024-dimensional features
   - Helps reduce training time (transfer learning)

2. Global Average Pooling:
   - Converts feature maps → vector
   - Reduces spatial dimensions

3. Normalization:
   - x = x / ||x||
   - Ensures numerical stability before mapping to hyperbolic space

4. Lorentz Mapping:
   - Converts Euclidean vector → hyperbolic representation
   - Adds one extra dimension (time-like component)
   - Formula:
        t = sqrt(1 + ||x||²)
        output = (t, x)

5. Hyperbolic Layer:
   - Linear layer applied after Lorentz mapping
   - Input dimension = 1024 + 1
   - Output = 14 disease classes

6. Loss Function:
   - BCEWithLogitsLoss with pos_weight
   - Handles multi-label classification
   - Addresses class imbalance

7. Optimizer:
   - RiemannianAdam (geoopt)
   - Required for hyperbolic space optimization
   - Maintains manifold constraints

8. Metrics:
   - AUROC (primary) → best for medical tasks
   - Precision & Recall → additional evaluation

9. Training Flow:
   Input → DenseNet → Pool → Normalize → Lorentz → Classifier → Loss

10. Why Hyperbolic:
   - Captures hierarchical relationships between diseases
   - Better representation than Euclidean space
"""