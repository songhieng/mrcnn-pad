import numpy as np
from sklearn.metrics import confusion_matrix

def compute_rates(y_true, y_pred):
    """
    y: 0=bona fide, 1=spoof
    Corrected mapping: FAR = APCER, FRR = BPCER, so HTER = (APCER + BPCER)/2 = ACER
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    APCER = fn / (tp + fn) if (tp + fn) > 0 else 0.0   # attacks→real
    BPCER = fp / (tn + fp) if (tn + fp) > 0 else 0.0   # real→attack
    ACER  = 0.5 * (APCER + BPCER)
    FAR   = APCER
    FRR   = BPCER
    HTER  = 0.5 * (FAR + FRR)
    return dict(TN=tn, FP=fp, FN=fn, TP=tp, APCER=APCER, BPCER=BPCER, ACER=ACER, HTER=HTER)
