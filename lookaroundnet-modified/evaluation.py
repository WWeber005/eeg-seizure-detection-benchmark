"""Historical test and SzCORE code reserved for future use."""

from collections import defaultdict

import numpy as np
import pandas as pd
from timescoring import annotations, scoring
import torch


def compute_scores(tp, fp, ref_true, duration):
    # Sensitivity
    sensitivity = tp / ref_true if ref_true > 0 else np.nan

    # Precision
    total_pred = tp + fp
    precision = tp / total_pred if total_pred > 0 else np.nan

    # F1 Score
    if np.isnan(sensitivity) or np.isnan(precision):
        f1 = np.nan
    elif (sensitivity + precision) == 0: 
        f1 = 0
    else:
        f1 = 2 * sensitivity * precision / (sensitivity + precision)

    # False positive rate (per day)
    fp_rate = fp / (duration / 3600 / 24)

    return sensitivity, precision, f1, fp_rate

def print_scores(title, tp, fp, ref_true, duration):
    sensitivity, precision, f1, fp_rate = compute_scores(
        tp=tp,
        fp=fp,
        ref_true=ref_true,
        duration=duration,
    )

    print(
        f"# {title}\n"
        f"- Sensitivity : {sensitivity:.2f}\n"
        f"- Precision   : {precision:.2f}\n"
        f"- F1-score    : {f1:.2f}\n"
        f"- FP/24h      : {fp_rate:.2f}\n"
    )


def report_szcore(preds, targets):
    scores = {
        "exam_id": [],
        "duration": [],
        "tp_sample": [],
        "fp_sample": [],
        "ref_true_sample": [],
        "tp_event": [],
        "fp_event": [],
        "ref_true_event": [],
    }

    #Loop through recordings
    for rec_id, rec_targets_raw in targets.items():
        rec_targets = annotations.Annotation(rec_targets_raw, 1)
        rec_preds = annotations.Annotation(preds[rec_id], 1)

        sample_score = scoring.SampleScoring(rec_targets, rec_preds)
        event_score = scoring.EventScoring(rec_targets, rec_preds)

        scores["exam_id"].append(rec_id)
        scores["duration"].append(len(rec_targets_raw))

        scores["tp_sample"].append(sample_score.tp)
        scores["fp_sample"].append(sample_score.fp)
        scores["ref_true_sample"].append(sample_score.refTrue)

        scores["tp_event"].append(event_score.tp)
        scores["fp_event"].append(event_score.fp)
        scores["ref_true_event"].append(event_score.refTrue)

    scores_df = pd.DataFrame(scores)

    total_duration = scores_df["duration"].sum()

    # Sample-based scores
    print_scores(
        title="Sample scoring",
        tp=scores_df["tp_sample"].sum(),
        fp=scores_df["fp_sample"].sum(),
        ref_true=scores_df["ref_true_sample"].sum(),
        duration=total_duration,
    )

    # Event-based scores
    print_scores(
        title="Event scoring",
        tp=scores_df["tp_event"].sum(),
        fp=scores_df["fp_event"].sum(),
        ref_true=scores_df["ref_true_event"].sum(),
        duration=total_duration,
    )

    return scores_df


def legacy_test(model, test_data_loader, config, device):
    model.eval()

    test_all_sz_probs = defaultdict(lambda: defaultdict(list))
    test_all_targets = defaultdict(dict)

    for inputs, targets, rec_ids, rec_indices in test_data_loader:
        targets = targets.view(targets.size(0), config['block_size'], -1).mean(dim=-1).round()
        inputs, targets = inputs.to(device, torch.float), targets.to(device, torch.long)

        with torch.no_grad():
            outputs = model(inputs).softmax(dim = 1)[:, 1].tolist()

        for output, target, rec_id, rec_idx in zip(outputs, targets, rec_ids, rec_indices):
            target = target.detach().cpu()

            for j in range(config['block_size']):
                test_all_sz_probs[rec_id][rec_idx + j].append(output)
                test_all_targets[rec_id][rec_idx + j] = target[j].item()
    
    # Model predictions
    final_sz_preds = {
        rec_id: [int(np.mean(test_all_sz_probs[rec_id][idx]) >= config['threshold'])
                for idx in sorted(test_all_sz_probs[rec_id])]
        for rec_id in test_all_sz_probs
    }
    
    # True labels
    final_targets = {
        rec_id: [test_all_targets[rec_id][idx]
                for idx in sorted(test_all_targets[rec_id])]
        for rec_id in test_all_targets
    }

    # SzCORE results
    report_szcore(final_sz_preds, final_targets)
