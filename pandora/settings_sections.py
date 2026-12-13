"""Shared presentation for settings pages; owns no configuration or defaults."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QScrollArea, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
                            QLineEdit, QLabel, QAbstractButton, QHBoxLayout)


class SettingsSections(QWidget):
    """Basic and Advanced share the app theme and independent scroll positions."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(0)
        self.setProperty('settingsSurface', True)
        self._filter_visibility = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)
        search_row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText('Find a setting…')
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName('Find a setting')
        self.search.setToolTip('Filter sections in Basic and Advanced by label or tooltip. Values are never changed.')
        self.match_count = QLabel()
        self.match_count.setObjectName('muted')
        search_row.addWidget(self.search, 1)
        search_row.addWidget(self.match_count)
        outer.addLayout(search_row)
        self.tabs = QTabWidget()
        self.tabs.setAccessibleName('Settings detail level')
        self.tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        outer.addWidget(self.tabs)
        self.basic_scroll, self.basic = self._page('Basic')
        self.advanced_scroll, self.advanced = self._page('Advanced')
        self.tabs.setTabToolTip(0, 'Everyday controls and commonly used settings.')
        self.tabs.setTabToolTip(1, 'Detailed settings, tuning and instructions. Switching views preserves every value.')
        self.search.textChanged.connect(self._filter)

    def _page(self, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(0)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setAccessibleName(title + ' settings')
        body = QWidget()
        body.setMinimumWidth(0)
        content = QVBoxLayout(body)
        content.setContentsMargins(10, 10, 10, 10)
        content.setSpacing(10)
        content.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(body)
        self.tabs.addTab(scroll, title)
        return scroll, content

    def add_card(self, widget, *, advanced=False):
        widget.setMinimumWidth(0)
        (self.advanced if advanced else self.basic).addWidget(widget)
        return widget

    def reveal(self, widget):
        """Allow a compact summary link to reveal its existing detailed control."""
        self.search.clear()
        for index, scroll in enumerate((self.basic_scroll, self.advanced_scroll)):
            if scroll.widget().isAncestorOf(widget):
                self.tabs.setCurrentIndex(index)
                scroll.ensureWidgetVisible(widget, 16, 24)
                widget.setFocus(Qt.FocusReason.OtherFocusReason)
                return True
        return False

    def _filter(self, text):
        words = text.casefold().split()
        if not words:
            for widget, visible in self._filter_visibility.items():
                try: widget.setVisible(visible)
                except RuntimeError: pass
            self._filter_visibility.clear()
            self.match_count.clear()
            return
        counts = []
        for layout in (self.basic, self.advanced):
            count = 0
            for index in range(layout.count()):
                widget = layout.itemAt(index).widget()
                if widget is None:
                    continue
                if widget not in self._filter_visibility:
                    self._filter_visibility[widget] = not widget.isHidden()
                # Index presentation labels only, never user-entered text or secrets.
                children = [widget, *widget.findChildren(QWidget)]
                labels = []
                for child in children:
                    labels.extend((child.accessibleName(), child.toolTip()))
                    if isinstance(child, (QLabel, QAbstractButton)):
                        labels.append(child.text())
                haystack = ' '.join(labels).casefold()
                matches = self._filter_visibility[widget] and all(word in haystack for word in words)
                widget.setVisible(matches)
                count += int(matches)
            counts.append(count)
        self.match_count.setText(f'{sum(counts)} sections' if words else '')
        if words and not counts[self.tabs.currentIndex()] and any(counts):
            self.tabs.setCurrentIndex(0 if counts[0] else 1)

    def showEvent(self, event):
        super().showEvent(event)
        # Apply common spacing only to settings cards, not previews or editors.
        for layout in (self.basic, self.advanced):
            for index in range(layout.count()):
                widget = layout.itemAt(index).widget()
                if widget is not None and widget.objectName() in {'card', 'subtleCard'} and widget.layout():
                    widget.layout().setContentsMargins(14, 12, 14, 12)
                    widget.layout().setSpacing(8)
