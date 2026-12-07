from lerobot.policies.act.processor_act import make_act_pre_post_processors


def make_act_tc_pre_post_processors(config, dataset_stats=None):
    """Same normalization as ACT."""
    return make_act_pre_post_processors(config, dataset_stats=dataset_stats)
