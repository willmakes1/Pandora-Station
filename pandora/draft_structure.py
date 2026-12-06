"""Read structural evidence from saved Markdown without fetching any resources."""
import json

from PyQt6.QtCore import QByteArray
from PyQt6.QtGui import QFont, QTextDocument, QTextListFormat


class _LocalDocument(QTextDocument):
    def loadResource(self, resource_type, url):
        return QByteArray()


def inspect_structure(text):
    document = _LocalDocument()
    document.setMarkdown(text)
    headings, links, ordered_items, bold_labels = [], [], [], []
    seen_links = set()
    truncated = False
    block = document.begin()
    while block.isValid():
        level = block.blockFormat().headingLevel()
        title = block.text().strip()
        listing = block.textList()
        if level:
            if len(headings) < 8:
                headings.append({'level': level, 'text': title[:100]})
            else:
                truncated = True
            truncated |= len(title) > 100
        if listing and listing.format().style() in (QTextListFormat.Style.ListDecimal,
                QTextListFormat.Style.ListLowerAlpha, QTextListFormat.Style.ListUpperAlpha,
                QTextListFormat.Style.ListLowerRoman, QTextListFormat.Style.ListUpperRoman):
            if len(ordered_items) < 12:
                ordered_items.append({'number': listing.format().start() + listing.itemNumber(block),
                                      'text': title[:100]})
            else:
                truncated = True
            truncated |= len(title) > 100
        bold_line = bool(title) and not level and not listing
        pieces = block.begin()
        while not pieces.atEnd():
            fragment = pieces.fragment()
            char_format = fragment.charFormat()
            if fragment.text().strip() and char_format.fontWeight() < QFont.Weight.Bold:
                bold_line = False
            href = char_format.anchorHref()
            if href and href not in seen_links:
                seen_links.add(href)
                if len(links) < 8:
                    links.append(href[:160])
                else:
                    truncated = True
                truncated |= len(href) > 160
            pieces += 1
        if bold_line:
            if len(bold_labels) < 8:
                bold_labels.append(title[:100])
            else:
                truncated = True
            truncated |= len(title) > 100
        block = block.next()
    return {'headings_in_order': headings, 'numbered_items_in_order': ordered_items,
            'standalone_bold_labels_in_order': bold_labels, 'link_destinations': links, 'truncated': truncated,
            'scope': 'Saved Markdown parsed locally. Link destinations have not been visited.'}


def review_payload(data, text, available_chars):
    """Prefer the complete source and instructions when the optional index would not fit."""
    indexed = dict(data, local_document_structure=inspect_structure(text))
    encoded = json.dumps(indexed, ensure_ascii=False, separators=(',', ':'))
    if len(encoded) <= available_chars:
        return encoded
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'))
