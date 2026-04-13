import pyiqa
import torch

metrics = ['liqe', 'topiq_nr', 'topiq_iaa']

for m_name in metrics:
    try:
        metric = pyiqa.create_metric(m_name)
        print(f"Metric: {m_name}")
        print(f" - Lower: {metric.lower_better}")
        print(f" - Range: {getattr(metric, 'score_range', 'Unknown')}")
    except Exception as e:
        print(f"Could not load {m_name}: {e}")
