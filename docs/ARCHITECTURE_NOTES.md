# QuickDraw-CNN — Technical Architecture & Design Notes

**Lead Author:** Yusuf Ayman Abdelraouf Mohamed Tolba

## Key Engineering Decisions
1. **Leak-Free Split-First Pipeline:** Raw `28×28` bitmaps are split into stratified 80/20 train/test partitions *before* normalization (`÷ 255.0`) and reshaping.
2. **Progressive Benchmarking:** Every neural model is evaluated against both a `DummyClassifier` chance floor (10%) and a linear `SGDClassifier` pixel benchmark.
3. **Why CNNs Outperform MLPs Under Spatial Shifts:** Fully connected layers bind weights to fixed `(r, c)` coordinates; `Conv2D` shares `3×3` kernels spatially and `MaxPooling2D` adds local invariance. Adding `layers.RandomTranslation(0.15, 0.15)` during training closes the remaining 4-pixel shift gap.
4. **Regularization & Generalization:** Pairing `Dropout(0.4)`, `L2(1e-4)` weight decay, and `EarlyStopping(restore_best_weights=True)` eliminates validation-loss divergence on high-capacity networks.
5. **Interpretability:** Gradient Saliency Maps (`|∂score / ∂pixel|`) and 3D t-SNE embeddings expose the exact strokes and inter-class boundaries driving the hardest misclassifications.
