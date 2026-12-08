import logging

import numpy as np

logger = logging.getLogger(__name__)


def eval_func(distmat, q_pids, g_pids, q_camids, g_camids, q_timeids=None, g_timeids=None, max_rank=50, *, time_mode=None):
    """Evaluation with market1501 metric
        Key: for each query identity, its gallery images from the same camera view are discarded.
        """
    if time_mode is None:
        time_mode = "cross" if q_timeids is not None and g_timeids is not None else "mix"
    if time_mode not in {"mix", "cross", "same"}:
        raise ValueError(f"Invalid time protocol: {time_mode!r}")
    if time_mode != "mix" and (q_timeids is None or g_timeids is None):
        raise ValueError("Time metadata is required for cross/same-time evaluation")
    num_q, num_g = distmat.shape
    # distmat g
    #    q    1 3 2 4
    #         4 1 2 3
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))
    indices = np.argsort(distmat, axis=1)
    #  0 2 1 3
    #  1 2 3 0
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)
    # compute cmc curve for each query
    all_cmc = []
    all_AP = []
    all_INP = []
    # num_valid_q = 0.  # number of valid query
    gallery_keep_indices = []
    query_keep_indices = []
    for q_idx in range(num_q):
        # get query pid and camid
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        # remove gallery samples that have the same pid and camid with query
        order = indices[q_idx]  # select one row
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        if time_mode != "mix":
            same_time = g_timeids[order] == q_timeids[q_idx]
            remove |= same_time if time_mode == "cross" else ~same_time
        keep = np.invert(remove)

        # compute cmc curve
        # binary vector, positions with value 1 are correct matches
        orig_cmc = matches[q_idx][keep]
        if not np.any(orig_cmc):
            # this condition is true when query identity does not appear in gallery
            continue

        cmc = orig_cmc.cumsum()

        pos_idx = np.where(orig_cmc == 1)
        max_pos_idx = np.max(pos_idx)
        inp = cmc[max_pos_idx] / (max_pos_idx + 1.0)
        all_INP.append(inp)

        cmc[cmc > 1] = 1

        all_cmc.append(np.pad(cmc[:max_rank], (0, max(0, max_rank - len(cmc))), mode="edge"))
        # num_valid_q += 1.

        # compute average precision
        # reference: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Average_precision
        num_rel = orig_cmc.sum()
        tmp_cmc = orig_cmc.cumsum()
        # tmp_cmc = [x / (i + 1.) for i, x in enumerate(tmp_cmc)]
        y = np.arange(1, tmp_cmc.shape[0] + 1) * 1.0
        tmp_cmc = tmp_cmc / y
        tmp_cmc = np.asarray(tmp_cmc) * orig_cmc
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)
        query_keep_indices.append(q_idx)
        gallery_keep_indices.append(keep)

    num_valid_q = len(query_keep_indices)
    assert num_valid_q > 0, 'Error: all query identities do not appear in gallery'
    valid_qids = list(np.unique(q_pids[query_keep_indices]))
    logger.info(f'num_valid_q: {num_valid_q}; valid query pids:({len(valid_qids)})')

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q

    # mAP = np.mean(all_AP)
    # mINP = np.mean(all_INP)

    return all_cmc, all_AP, all_INP, query_keep_indices, gallery_keep_indices
