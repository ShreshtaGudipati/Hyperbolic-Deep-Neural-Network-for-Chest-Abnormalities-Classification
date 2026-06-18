import torch
import torch.nn as nn
import torchvision.models as models
import pytorch_lightning as pl
from torchmetrics.classification import MultilabelAUROC


class EuclideanChestNet(pl.LightningModule):
    def __init__(self, lr=5e-5, pos_weights=None):
        super().__init__()
        self.save_hyperparameters(ignore=['pos_weights'])

        backbone = models.densenet121(weights='IMAGENET1K_V1')
        self.feature_extractor = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        feature_dim = backbone.classifier.in_features
        self.classifier = nn.Linear(feature_dim, 14)

        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
        self.val_auroc = MultilabelAUROC(num_labels=14, average="macro")

    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.pool(x).squeeze(-1).squeeze(-1)
        return self.classifier(x)

    def training_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)

        loss = self.criterion(logits, labels.float())

        if torch.isnan(loss):
            print("NaN loss detected, skipping batch")
            return None

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)

        probs = torch.sigmoid(logits)
        self.val_auroc.update(probs, labels.int())

    def on_validation_epoch_end(self):
        if self.val_auroc._update_called:
            auc = self.val_auroc.compute()
            self.log("val_auroc", auc, prog_bar=True)

        self.val_auroc.reset()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)