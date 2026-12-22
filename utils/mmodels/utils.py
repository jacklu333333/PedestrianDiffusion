from .common_imports import *


def extract_metrics(log_dir):
    
    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()

    
    tags = ea.Tags()["scalars"]

    
    metrics = {}
    for tag in tags:
        events = ea.Scalars(tag)
        metrics[tag] = [(e.step, e.value) for e in events]

    return metrics
