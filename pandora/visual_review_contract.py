"""Identity of the host's image-role and review-stage contract.

Changing this invalidates prior review reuse and acceptance, not historical data.
It never converts model judgment into host verification.
"""

REVIEW_CONTRACT_ID = 'pandora.visual_review.v4'
CONCEPT_REVIEW_CONTRACT_ID = 'pandora.visual_review.v3'
CONCEPT_STAGES = {'concept', 'concept_comparison', 'reference'}


def contract_for_stage(stage):
    return CONCEPT_REVIEW_CONTRACT_ID if stage in CONCEPT_STAGES else REVIEW_CONTRACT_ID


VISIBLE_ANATOMY_GUIDE = (
    'Judge visible pixels, not an inferred wearer. For clothing or armor, gloves, boots, covered limbs, '
    'armor-shaped hands/feet, a body-shaped garment silhouette, and a dark or empty neck opening are '
    'product geometry, not exposed anatomy. Do not infer a person underneath opaque clothing. '
    'A visible face, hair, exposed skin, or a visibly separate mannequin/dress-form surface is evidence '
    'of a wearer/support included in the image. Name the specific visible region if reporting this defect. '
    'If the pixels cannot distinguish fabric/armor from exposed anatomy, use not_visible and describe '
    'that uncertainty instead of asserting a wearer. A body-shaped silhouette alone is not a defect. '
    'When isolation fails, suggest removing or hiding nonproduct anatomy/support while preserving the garment; '
    'do not recommend a visible mannequin or dress form as a solution to this product-isolation criterion. '
)


def current_review(review):
    return isinstance(review, dict) and (review.get('review_contract') == REVIEW_CONTRACT_ID or
        (review.get('review_stage') in CONCEPT_STAGES and review.get('review_contract') == CONCEPT_REVIEW_CONTRACT_ID))


CONCEPT_CRITERIA = (
    {'id': 'concept_subject', 'requirement':
     'The intended subject and its main visible design features are clear enough to guide later modeling.'},
    {'id': 'concept_coherence', 'requirement':
     'The depicted silhouette, visible components and detail form a coherent design idea. '
     'Judge only the picture; this is not evidence of constructed geometry or completed work.'},
)
