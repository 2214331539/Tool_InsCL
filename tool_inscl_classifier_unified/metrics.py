METRICS = ("R@1", "R@3", "R@5", "NDCG@1", "NDCG@3", "NDCG@5", "MRR")


def compute_continual_metrics(matrix, stages):
    stage_averages = {}
    for checkpoint_stage in stages:
        if checkpoint_stage not in matrix:
            continue
        seen = stages[: stages.index(checkpoint_stage) + 1]
        stage_averages[checkpoint_stage] = {
            metric: sum(matrix[checkpoint_stage][task][metric] for task in seen) / len(seen)
            for metric in METRICS
        }
    final_stage = max(stage_averages, key=lambda stage: stages.index(stage))
    final_seen = stages[: stages.index(final_stage) + 1]
    forgetting = {}
    for metric in ("R@1", "R@3", "R@5", "MRR"):
        values = []
        for task in final_seen[:-1]:
            history = [
                matrix[stage][task][metric]
                for stage in final_seen
                if stages.index(stage) >= stages.index(task) and task in matrix.get(stage, {})
            ]
            values.append(max(history) - matrix[final_stage][task][metric])
        forgetting[metric] = sum(values) / max(len(values), 1)
    return {
        "stage_average_performance": stage_averages,
        "final_stage": final_stage,
        "final_average_performance": stage_averages[final_stage],
        "average_incremental_performance": {
            metric: sum(row[metric] for row in stage_averages.values()) / len(stage_averages)
            for metric in METRICS
        },
        "forgetting": forgetting,
    }
