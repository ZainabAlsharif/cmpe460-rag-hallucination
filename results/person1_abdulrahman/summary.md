| Model      | Dataset  | Train → Test context | Acc   | Precision | Recall | F1    | Token-F1 | Char-F1 | Span-F1 | n    |
| ---------- | -------- | -------------------- | ----- | --------- | ------ | ----- | -------- | ------- | ------- | ---- |
| ModernBERT | RAGTruth | Full → Full          | 0.809 | 0.707     | 0.772  | 0.738 | 0.529    | 0.517   | 0.104   | 2700 |
| ModernBERT | RAGTruth | Full → 512           | 0.720 | 0.565     | 0.853  | 0.680 | 0.338    | 0.325   | 0.072   | 2700 |
| Longformer | RAGTruth | Full → Full          | 0.721 | 0.575     | 0.767  | 0.657 | 0.367    | 0.359   | 0.059   | 2700 |
| Longformer | RAGTruth | Full → 512           | 0.727 | 0.582     | 0.779  | 0.666 | 0.365    | 0.356   | 0.051   | 2700 |
| ModernBERT | PsiloQA  | Full → Full          | 0.972 | 0.974     | 0.997  | 0.986 | 0.777    | 0.774   | 0.183   | 1098 |
| ModernBERT | PsiloQA  | Full → 512           | 0.972 | 0.974     | 0.997  | 0.986 | 0.777    | 0.774   | 0.184   | 1098 |
| Longformer | PsiloQA  | Full → Full          | 0.968 | 0.971     | 0.997  | 0.984 | 0.757    | 0.758   | 0.167   | 1098 |
| Longformer | PsiloQA  | Full → 512           | 0.968 | 0.971     | 0.997  | 0.984 | 0.757    | 0.758   | 0.165   | 1098 |
| ModernBERT | RAGTruth | 512 → 512            | 0.793 | 0.675     | 0.786  | 0.726 | 0.484    | 0.476   | 0.106   | 2700 |
