"""Batched query assignment for IRSAFormer's token panoptic postprocessor."""
import torch


def assemble_panoptic(post, masks, scores, labels):
    """One image. Only the ordered segment table is constructed on the host."""
    queries = (scores > post._mask_threshold).nonzero(as_tuple=True)[0]
    ids, confidences, sources = {}, {}, {}
    if not len(queries):
        return torch.zeros(masks.shape[-2:], dtype=torch.long), ids, confidences, sources

    # Nonzero preserves query order. Argmax breaks ties at the first query,
    # before applying either the pixel threshold or the overlap rejection.
    selected = masks.index_select(0, queries)
    weights = scores.index_select(0, queries)
    winner = (weights[:, None, None] * selected).argmax(0)
    above = selected >= post._mask_pixel_threshold
    del selected
    assigned = winner == torch.arange(len(queries), device=masks.device)[:, None, None]
    # A frame has 480 * 640 pixels. Avoid promoting the reductions to int64.
    original_area = above.sum((1, 2), dtype=torch.int32)
    assigned_area = assigned.sum((1, 2), dtype=torch.int32)
    nonempty = (above & assigned).any((1, 2))
    del assigned

    # One small transfer for all queries. Preserve FP32 scores and integer
    # counts exactly, and do the ratio in Python double precision as upstream.
    rows = torch.stack((queries.double(), labels.index_select(0, queries), weights,
                        original_area, assigned_area, nonempty), dim=1).cpu().tolist()
    stuff = {}
    lookup = [0] * len(queries)
    for k, (query, label, score, original, assigned_count, has_pixels) in enumerate(rows):
        if not has_pixels or assigned_count / original < post._overlap_threshold:
            continue  # A nonempty intersection implies both areas are positive.
        label = int(label)
        if label in stuff:
            lookup[k] = stuff[label]
            continue
        segment = len(ids)
        pan_id = (label + 1) * post.max_instances_per_category + segment
        lookup[k] = pan_id
        if not post._classes_is_thing[label]:
            stuff[label] = pan_id
        ids[pan_id] = segment
        confidences[pan_id] = score
        sources[pan_id] = int(query)

    # Rejected winners keep ID zero. Do not give their pixels to a runner-up.
    valid = above.gather(0, winner[None])[0]
    result = torch.tensor(lookup, device=masks.device, dtype=torch.long)[winner]
    return result.masked_fill_(~valid, 0).cpu(), ids, confidences, sources


def panoptic_inference(post, data, batch, *, out_dict):
    """Keep upstream semantic scores, valid-region cropping and nearest resize."""
    from nicr_mt_scene_analysis.data.preprocessing.resize import (
        get_fullres_key, get_valid_region_slices_and_fullres_shape)
    from nicr_mt_scene_analysis.model.postprocessing.token_based import TokenSemanticPostprocessing

    out = TokenSemanticPostprocessing._postprocess_inference(post, data, batch, out_dict=out_dict)
    masks = out['token_mask_probs']
    # The semantic postprocessor has already taken max over the clipped classes.
    scores = out['token_semantic_segmentation_score']
    labels = out['token_semantic_segmentation_idx']
    if masks.ndim != 4 or masks.shape[:2] != scores.shape or labels.shape != scores.shape:
        raise ValueError('IRSA masks and class predictions must have the same batch and query axes')
    images, ids, confidences, sources = zip(*(
        assemble_panoptic(post, m, s, l) for m, s, l in zip(masks, scores, labels)))
    key = 'token_panoptic_segmentation'
    out[key] = torch.stack(images)
    out['token_panoptic_id_dicts'] = list(ids)
    out['token_panoptic_score_dicts'] = list(confidences)
    out['token_panoptic_query_dicts'] = list(sources)
    region, shape = get_valid_region_slices_and_fullres_shape(batch, 'panoptic')
    out[get_fullres_key(key)] = post._crop_to_valid_region_and_resize_prediction(
        out[key], valid_region_slices=region, shape=shape, mode='nearest')
    return out
