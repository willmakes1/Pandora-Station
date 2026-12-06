"""Conservative local wardrobe commands shared by typed and ASR text."""
import re
from .wardrobe import DEFAULT_OUTFIT


def outfit_intent(text):
    """Return False for ordinary text, None for toggle, or an exact outfit ID."""
    text = re.sub(r'[^\w\s-]', ' ', str(text).casefold())
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'^(?:hey )?harley\s+', '', text)
    text = re.sub(r'^(?:please |can you |could you )', '', text)
    text = re.sub(r'\s+please$', '', text)
    if text in {'switch outfits', 'change outfits', 'switch outfit', 'change outfit', 'change your outfit'}:
        return None
    mixed = re.fullmatch(r'(?:wear|switch to|change into) (?:the )?(storybook|modern|designed) top (?:with|and) (?:the )?(storybook|modern|designed) (?:bottom|bottoms|skirt|shorts)', text)
    if mixed:
        return {'top': mixed[1], 'bottom': mixed[2]}
    match = re.fullmatch(r'(?:switch|change)(?: your)?(?: outfit)?(?: to| into)? (?:the )?(storybook|modern|designed|original|current)(?: outfit| clothes)?', text)
    if match:
        return DEFAULT_OUTFIT if match[1] in {'original', 'current'} else match[1]
    return False
